"""Compact convolutional network used for the fixed-window analysis."""

from __future__ import annotations

import torch
from torch import nn


class SwallowCNN(nn.Module):
    """Four convolutional blocks followed by masked mean and maximum pooling.

    Inputs have shape (batch, 1, 64, frames). No trained weights are included.
    """

    def __init__(self, channels=(16, 32, 64, 128), n_classes=3, dropout=0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
                nn.BatchNorm2d(c_out),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            ))
            c_in = c_out
        self.blocks = nn.ModuleList(blocks)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * c_in, n_classes)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor | None = None,
        starts: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return logits; optional starts describe separated packed segments."""
        if x.ndim != 4 or x.shape[1] != 1 or x.shape[2] != 64:
            raise ValueError("Expected inputs shaped (batch, 1, 64, frames)")
        if lengths is None:
            lengths = torch.full((x.shape[0],), x.shape[-1], device=x.device, dtype=torch.long)
        else:
            lengths = lengths.to(device=x.device)
        if torch.any(lengths < 16):
            raise ValueError("Each input must contain at least 16 valid frames")
        if starts is not None:
            starts = starts.to(device=x.device)
        for block in self.blocks:
            x = block(x)
            lengths = torch.div(lengths, 2, rounding_mode="floor")
            if starts is not None:
                starts = torch.div(starts, 2, rounding_mode="floor")
            x = x * self._mask(x.shape[-1], lengths, starts).to(x.dtype)
        x = x.float()
        if starts is None:
            mask = self._mask(x.shape[-1], lengths, None).bool()
            n_valid = (lengths.clamp(min=1).float() * x.shape[2])[:, None]
            average = (x * mask).sum(dim=(2, 3)) / n_valid
            maximum = x.masked_fill(~mask, float("-inf")).amax(dim=(2, 3))
        else:
            averages, maxima = [], []
            for start, count in zip(starts.tolist(), lengths.clamp(min=1).tolist()):
                segment = x[0, :, :, start:start + count]
                averages.append(segment.mean(dim=(1, 2)))
                maxima.append(segment.amax(dim=(1, 2)))
            average, maximum = torch.stack(averages), torch.stack(maxima)
        return self.fc(self.dropout(torch.cat([average, maximum], dim=1)))

    @staticmethod
    def _mask(t: int, lengths: torch.Tensor, starts: torch.Tensor | None) -> torch.Tensor:
        positions = torch.arange(t, device=lengths.device)
        if starts is None:
            return (positions[None, :] < lengths[:, None])[:, None, None, :]
        mask = (
            (positions[None, :] >= starts[:, None])
            & (positions[None, :] < (starts + lengths)[:, None])
        ).any(0)
        return mask[None, None, None, :]
