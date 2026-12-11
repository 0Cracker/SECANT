"""RQ1 forecast variants and point diagnostics for the hillclimb harness."""

import math
from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .data import window_ends
from .models import build_model
from .rq3_models import GaussianRecurrentPredictor, forecast_error, forecast_loss
from .rq3_train import fit_forecast, score_forecast
from .train import FitResult, WindowBatches, _synchronize, training_batch_size


@dataclass(frozen=True)
class RQ1Variant:
    objective: str
    base: str = "lstm"
    context: str = "full"
    members: int = 1
    alias: str | None = None


RQ1_VARIANTS = {
    "ctx_lstm_gauss": RQ1Variant("gaussian", base="context_lstm"),
    "ctx_lstm_cal_gauss": RQ1Variant("gaussian", base="context_lstm", context="calendar"),
    "lstm_student": RQ1Variant("student"),
    "ctx_calres_mse_rq1": RQ1Variant("mse", base="context_lstm", context="calendar", alias="ctx_calres_mse"),
    "ctx_lstm_ens": RQ1Variant("mse", base="context_lstm", members=3),
}


class StudentRecurrentPredictor(GaussianRecurrentPredictor):
    def __init__(self, hidden, context_size, layers, dropout):
        super().__init__(hidden, context_size, layers, dropout)
        self.raw_degrees = nn.Parameter(torch.tensor(math.log(math.expm1(5.0 - 2.1))))

    def forward(self, inputs, context=None):
        mean, scale_squared = super().forward(inputs, context)
        return mean, scale_squared.sqrt(), 2.1 + F.softplus(self.raw_degrees)


def student_nll(standardized, degrees):
    normalizer = (torch.lgamma(degrees / 2) - torch.lgamma((degrees + 1) / 2)
                  + (degrees.log() + math.log(math.pi)) / 2)
    return normalizer + ((degrees + 1) / 2) * torch.log1p(standardized.square() / degrees)


def variant_loss(prediction, target, objective):
    if objective == "student":
        mean, scale, degrees = prediction
        return (student_nll((target - mean) / scale, degrees) + scale.log()).mean()
    return forecast_loss(prediction, target, objective)


def variant_score(prediction, target, objective):
    if objective == "student":
        mean, scale, degrees = prediction
        return student_nll((target - mean) / scale, degrees)
    return forecast_error(prediction, target, objective)


def build_rq1_predictor(variant, settings):
    size = {"full": 8, "calendar": 4}[variant.context] if variant.base == "context_lstm" else 0
    args = settings.hidden, size, settings.layers, settings.dropout
    if variant.objective == "student":
        return StudentRecurrentPredictor(*args)
    if variant.objective == "gaussian":
        return GaussianRecurrentPredictor(*args)
    return build_model(variant.base, settings.window, settings.hidden, size,
                       layers=settings.layers, dropout=settings.dropout)


@torch.inference_mode()
def validation(model, windows, ends, batch_size, objective):
    model.eval()
    loss = torch.zeros((), device=windows.device)
    squared = torch.zeros_like(loss)
    for batch in ends.split(batch_size):
        inputs, target, context = windows.batch(batch)
        prediction = model(inputs, context)
        loss += variant_loss(prediction, target, objective) * len(batch)
        mean = prediction if objective == "mse" else prediction[0]
        squared += (mean - target).square().sum()
    return {"val_loss": (loss / len(ends)).item(), "val_point_mse": (squared / len(ends)).item()}


def fit_member(series, variant, settings, initialization_seed, untrained):
    started = perf_counter()
    train = window_ends(series, settings.window, reconstruction=False, fit_split="train")
    val = window_ends(series, settings.window, reconstruction=False, fit_split="val")
    if not len(train) or not len(val):
        raise ValueError(f"need clean train windows and normal val endpoints, got {len(train)} and {len(val)}")
    rng = np.random.default_rng(settings.seed)
    if settings.train_cap is not None and len(train) > settings.train_cap:
        train = rng.choice(train, size=settings.train_cap, replace=False)
    train_batch = training_batch_size(len(train))
    updates = math.ceil(len(train) / train_batch)
    train_windows = WindowBatches(series, variant.base, settings, fitting=True)
    val_windows = WindowBatches(series, variant.base, settings, fitting=False)
    torch.manual_seed(initialization_seed)
    model = build_rq1_predictor(variant, settings).to(train_windows.device)
    if variant.members > 1:
        # The ensemble changes weights at initialization and shares the dropout and batch RNG streams.
        torch.manual_seed(settings.seed)
    val_ends = torch.as_tensor(val, device=val_windows.device)
    train_ends = torch.as_tensor(train, device=train_windows.device)
    objective = variant.objective
    initial_train = validation(model, train_windows, train_ends, settings.batch_size, objective)["val_loss"]
    initial_val = validation(model, val_windows, val_ends, settings.batch_size, objective)["val_loss"]
    if untrained:
        _synchronize(train_windows.device)
        return FitResult(model, [], None, len(train), len(val), perf_counter() - started, "untrained",
                         initial_val, train_batch, updates, initial_train)

    optimizer = torch.optim.Adam(model.parameters(), lr=settings.learning_rate)
    history = []
    best_state, best_epoch, best_loss = None, None, float("inf")
    reason = "epoch_cap"
    for epoch in range(1, settings.epochs + 1):
        model.train()
        shuffled = torch.as_tensor(rng.permutation(train), device=train_windows.device)
        total = torch.zeros((), device=train_windows.device)
        for batch in shuffled.split(train_batch):
            inputs, targets, context = train_windows.batch(batch)
            optimizer.zero_grad(set_to_none=True)
            loss = variant_loss(model(inputs, context), targets, objective)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(batch)
        metrics = validation(model, val_windows, val_ends, settings.batch_size, objective)
        val_loss = metrics["val_loss"]
        if not math.isfinite(val_loss):
            raise RuntimeError("non-finite validation loss")
        history.append({"epoch": epoch, "train_loss": total.item() / len(train),
                        "trained_windows": len(train), **metrics})
        if epoch >= settings.min_best_epoch and val_loss < best_loss:
            best_epoch, best_loss = epoch, val_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        if best_epoch is not None and epoch - best_epoch >= settings.patience:
            reason = "early_stopping"
            break
    if best_state is None:
        raise RuntimeError("training finished before an eligible checkpoint was reached")
    model.load_state_dict(best_state)
    best_train = validation(model, train_windows, train_ends, settings.batch_size, objective)["val_loss"]
    _synchronize(train_windows.device)
    result = FitResult(model, history, best_epoch, len(train), len(val), perf_counter() - started,
                       reason, initial_val, train_batch, updates, initial_train, best_train)
    if objective == "student":
        result.degrees_of_freedom = float((2.1 + F.softplus(model.raw_degrees.detach())).cpu())
    return result


def fit_rq1(series, name, settings, *, untrained=False):
    variant = RQ1_VARIANTS[name]
    if variant.alias:
        return fit_forecast(series, variant.alias, settings, untrained=untrained)
    settings = replace(settings, context=variant.context)
    seeds = [settings.seed + 100 * member for member in range(variant.members)]
    fits = [fit_member(series, variant, settings, seed, untrained) for seed in seeds]
    first = fits[0]
    if variant.members == 1:
        return first
    result = FitResult(nn.ModuleList([item.model for item in fits]), [], None, first.train_windows,
                       first.val_windows, sum(item.seconds for item in fits),
                       "untrained" if untrained else "ensemble")
    result.member_fits = [{"seed": seed, **{key: val for key, val in vars(item).items() if key != "model"}}
                          for seed, item in zip(seeds, fits)]
    return result


def ensemble_forecast(model, inputs, context):
    return torch.stack([member(inputs, context) for member in model]).mean(dim=0)


@torch.inference_mode()
def score_rq1(model, series, name, settings):
    variant = RQ1_VARIANTS[name]
    if variant.alias:
        return score_forecast(model, series, variant.alias, settings)
    raw = np.full(len(series.values), np.nan)
    ends = window_ends(series, settings.window, reconstruction=False)
    ends = ends[series.splits[ends] != "train"]
    if not len(ends):
        return raw
    windows = WindowBatches(series, variant.base, replace(settings, context=variant.context), fitting=False)
    model.eval()
    for batch in torch.as_tensor(ends, device=windows.device).split(settings.batch_size):
        inputs, targets, context = windows.batch(batch)
        prediction = (model(inputs, context) if variant.members == 1 else
                      ensemble_forecast(model, inputs, context))
        raw[batch.cpu().numpy()] = variant_score(prediction, targets, variant.objective).squeeze(-1).cpu().numpy()
    return raw


def rq1_diagnostics(frames, name, strengths):
    results = {}
    for variant in (name, f"{name}_untrained"):
        if variant not in frames:
            continue
        point, _ = frames[variant]
        selected = point[point.key.isin(strengths)]
        cells = selected.groupby(["source", "seed", "key"])[["PR-AUC", "FPR"]].mean()
        by_strength = cells.groupby(level="key")["PR-AUC"].mean().reindex(strengths)
        by_source = cells["FPR"].groupby(level=["source", "seed"]).mean().groupby(level="source").mean()
        results[variant] = {"pr_auc_by_strength": by_strength.dropna().to_dict(),
                            "normal_fpr_by_source": by_source.dropna().to_dict()}
    return results
