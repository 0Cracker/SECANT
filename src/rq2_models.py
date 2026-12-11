"""Reconstruction architectures for the RQ2 hypotheses."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .models import AutoencoderVariant, LSTMAutoencoder, RQ2_AUTOENCODERS as W17_AUTOENCODERS


RQ2_AUTOENCODERS = {
    **W17_AUTOENCODERS,
    "ae_calcenter": AutoencoderVariant(),
    "ae_calscale": AutoencoderVariant(),
    "ae_calres_tc": AutoencoderVariant("timecond", calendar_residuals=True),
    "ae_calres_win": AutoencoderVariant(calendar_residuals=True),
    "ae_calres_tc_win": AutoencoderVariant("timecond", calendar_residuals=True),
    "ae_calres_long": AutoencoderVariant(calendar_residuals=True),
}
WINDOW_ERROR_AUTOENCODERS = frozenset(("ae_calres_win", "ae_calres_tc_win"))
CALENDAR_SEGMENT_STATISTICS = "segstat_calres"


class TimeConditionedAutoencoder(nn.Module):
    def __init__(self, hidden, latent, layers, dropout):
        super().__init__()
        recurrent = dict(batch_first=True, num_layers=layers, dropout=dropout if layers > 1 else 0)
        self.encoder = nn.LSTM(5, latent, **recurrent)
        self.decoder = nn.LSTM(latent + 4, hidden, **recurrent)
        self.head = nn.Linear(hidden, 1)

    def forward(self, inputs, context=None):
        _, (hidden, _) = self.encoder(torch.cat((inputs, context), dim=-1))
        repeated = hidden[-1].unsqueeze(1).expand(-1, inputs.shape[1], -1)
        sequence, _ = self.decoder(torch.cat((repeated, context), dim=-1))
        return self.head(sequence).squeeze(-1)


class MemoryAutoencoder(LSTMAutoencoder):
    def __init__(self, hidden, latent, layers, dropout, slots=50):
        super().__init__(hidden, latent, layers, dropout)
        bound = 1 / math.sqrt(latent)
        self.memory = nn.Parameter(torch.empty(slots, latent).uniform_(-bound, bound))
        self.threshold = 1 / slots

    def attention(self, query):
        cosine = F.normalize(query, dim=-1) @ F.normalize(self.memory, dim=-1).T
        weights = cosine.softmax(dim=-1)
        excess = weights - self.threshold
        shrunk = excess.relu() * weights / (excess.abs() + 1e-12)
        total = shrunk.sum(dim=-1, keepdim=True)
        # A uniform query can leave no active slot. Use its closest item in that case.
        fallback = torch.zeros_like(weights).scatter(1, weights.argmax(dim=1, keepdim=True), 1.0)
        return torch.where(total > 0, shrunk / total.clamp_min(1e-12), fallback)

    def reconstruct(self, inputs):
        _, (hidden, _) = self.encoder(inputs)
        weights = self.attention(hidden[-1])
        latent = weights @ self.memory
        repeated = latent.unsqueeze(1).expand(-1, inputs.shape[1], -1).contiguous()
        sequence, _ = self.decoder(repeated)
        return self.head(sequence).squeeze(-1), weights

    def forward(self, inputs, context=None):
        prediction, _ = self.reconstruct(inputs)
        return prediction


class DenoisingAutoencoder(LSTMAutoencoder):
    def forward(self, inputs, context=None):
        if self.training:
            inputs = inputs + 0.1 * torch.randn_like(inputs)
        return super().forward(inputs, context)


def build_autoencoder(name, hidden, latent, layers, dropout):
    variant = RQ2_AUTOENCODERS[name]
    model = {
        "plain": LSTMAutoencoder, "timecond": TimeConditionedAutoencoder,
        "memory": MemoryAutoencoder, "denoise": DenoisingAutoencoder,
    }[variant.architecture]
    return model(variant.hidden or hidden, latent, layers, dropout)
