"""One-step forecast architectures and objectives for RQ3 and RQ1."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from .models import RecurrentPredictor


@dataclass(frozen=True)
class ForecastVariant:
    objective: str
    calendar: bool = False
    transformer: bool = False
    scale_only_history: bool = False
    pretraining: str | None = None
    steps: int = 1
    ensemble: bool = False


FORECAST_VARIANTS = {
    "ctx_calres": ForecastVariant("gaussian", calendar=True),
    "ctx_calres_mse": ForecastVariant("mse", calendar=True),
    "ctx_transformer": ForecastVariant("gaussian", calendar=True, transformer=True),
    "ctx_calres_mse_dropmed": ForecastVariant("mse", calendar=True, scale_only_history=True),
    "ctx_tf_mse": ForecastVariant("mse", calendar=True, transformer=True),
    "ctx_ssl": ForecastVariant("mse", calendar=True, pretraining="finetune"),
    "ctx_ssl_headonly": ForecastVariant("mse", calendar=True, pretraining="headonly"),
    "ctx_calres_mse_mh": ForecastVariant("mse", calendar=True, steps=4),
    "ctx_calres_mse_ens": ForecastVariant("mse", calendar=True, ensemble=True),
    "lstm_gauss": ForecastVariant("gaussian"),
    "lstm_huber": ForecastVariant("huber"),
}


class GaussianRecurrentPredictor(RecurrentPredictor):
    def __init__(self, hidden, context_size, layers, dropout):
        super().__init__(hidden, recurrent=nn.LSTM, context_size=context_size, layers=layers, dropout=dropout)
        self.variance = nn.Linear(hidden + context_size, 1)

    def forward(self, inputs, context=None):
        sequence, _ = self.rnn(inputs)
        last = sequence[:, -1]
        if context is not None:
            last = torch.cat((last, context), dim=-1)
        return self.head(last), F.softplus(self.variance(last)) + 1e-6


class CalendarTransformer(nn.Module):
    def __init__(self, window, hidden, layers, dropout, *, gaussian=True):
        super().__init__()
        self.project = nn.Linear(5, hidden)
        self.position = nn.Embedding(window, hidden)
        layer = nn.TransformerEncoderLayer(hidden, 4, dim_feedforward=4 * hidden,
                                           dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.mean = nn.Linear(hidden + 4, 1)
        self.variance = nn.Linear(hidden + 4, 1) if gaussian else None
        self.register_buffer("positions", torch.arange(window), persistent=False)
        self.register_buffer("causal_mask", torch.ones(window, window, dtype=torch.bool).triu(1), persistent=False)

    def encode(self, inputs):
        length = inputs.shape[1]
        embedded = self.project(inputs) + self.position(self.positions[:length])
        return self.encoder(embedded, mask=self.causal_mask[:length, :length], is_causal=True)

    def forward(self, inputs, context):
        last = torch.cat((self.encode(inputs)[:, -1], context), dim=-1)
        if self.variance is None:
            return self.mean(last)
        return self.mean(last), F.softplus(self.variance(last)) + 1e-6


class MultiHorizonPredictor(RecurrentPredictor):
    def __init__(self, hidden, context_size, layers, dropout, steps):
        super().__init__(hidden, recurrent=nn.LSTM, context_size=context_size, layers=layers, dropout=dropout)
        self.head = nn.Linear(hidden + context_size, steps)


class MeanForecast(nn.Module):
    def __init__(self, members):
        super().__init__()
        self.members = nn.ModuleList(members)

    def forward(self, inputs, context):
        return torch.stack([member(inputs, context) for member in self.members]).mean(dim=0)


def contrastive_views(inputs, *, generator=None):
    """Perturb only the residual channel. The timestamp belongs to the original window."""
    noisy, scaled = inputs.clone(), inputs.clone()
    draw_device = inputs.device if generator is None else generator.device
    noise = torch.randn(inputs.shape[:2], device=draw_device, generator=generator, dtype=inputs.dtype)
    amplitude = torch.rand((len(inputs), 1), device=draw_device, generator=generator, dtype=inputs.dtype)
    noisy[..., 0] += 0.05 * noise.to(inputs.device)
    scaled[..., 0] *= 0.9 + 0.2 * amplitude.to(inputs.device)
    return noisy, scaled


def contrastive_loss(encoder, inputs, *, generator=None):
    first, second = contrastive_views(inputs, generator=generator)
    encoded, _ = encoder(torch.cat((first, second), dim=0))
    units = F.normalize(encoded[:, -1], dim=-1)
    logits = (units @ units.T) / 0.1
    indices = torch.arange(len(logits), device=logits.device)
    positive = (indices + len(inputs)) % len(logits)
    self_pair = indices[:, None] == indices[None, :]
    return F.cross_entropy(logits.masked_fill(self_pair, -torch.inf), positive)


def build_forecast(name, settings):
    variant = FORECAST_VARIANTS[name]
    context_size = 4 if variant.calendar else 0
    if variant.transformer:
        return CalendarTransformer(settings.window, settings.hidden, settings.layers, settings.dropout,
                                   gaussian=variant.objective == "gaussian")
    if variant.objective == "gaussian":
        return GaussianRecurrentPredictor(settings.hidden, context_size, settings.layers, settings.dropout)
    if variant.steps > 1:
        return MultiHorizonPredictor(settings.hidden, context_size, settings.layers, settings.dropout, variant.steps)
    return RecurrentPredictor(settings.hidden, recurrent=nn.LSTM, context_size=context_size,
                              layers=settings.layers, dropout=settings.dropout)


def forecast_loss(prediction, target, objective):
    if objective == "gaussian":
        mean, variance = prediction
        return F.gaussian_nll_loss(mean, target, variance)
    if objective == "huber":
        return F.huber_loss(prediction, target, delta=1.0)
    return F.mse_loss(prediction, target)


def forecast_error(prediction, target, objective):
    if objective == "gaussian":
        mean, variance = prediction
        return (mean - target).abs() / variance.sqrt()
    if objective == "huber":
        # Keep the original LSTM scoring rule while changing its training loss.
        return (prediction - target).square()
    return (prediction - target).abs()
