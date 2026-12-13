# SPDX-License-Identifier: MIT
"""Interpretable crop growth-window stress factors."""

import torch
import torch.nn as nn


WINDOW_NAMES = ("establishment", "vegetative", "reproductive", "grain_fill")
FACTOR_NAMES = ("water", "vpd", "heat", "cold", "radiation", "nitrogen")


def _logit(value):
    value = min(max(float(value), 1e-4), 1.0 - 1e-4)
    return torch.logit(torch.tensor(value))


class CropWindowStressExpert(nn.Module):
    """Crop-window stress multiplier with visible agronomic components."""

    def __init__(self):
        super().__init__()
        corn = torch.tensor([
            [0.25, 0.10, 0.15, 0.45, 0.15, 0.20],  # establishment
            [0.30, 0.20, 0.20, 0.05, 0.25, 0.35],  # vegetative
            [0.55, 0.45, 0.55, 0.02, 0.45, 0.20],  # reproductive
            [0.35, 0.25, 0.25, 0.05, 0.50, 0.25],  # grain fill
        ])
        soybean = torch.tensor([
            [0.35, 0.10, 0.20, 0.35, 0.15, 0.25],  # emergence/nodulation
            [0.35, 0.20, 0.20, 0.05, 0.25, 0.20],  # vegetative canopy/rooting
            [0.65, 0.35, 0.35, 0.02, 0.35, 0.55],  # flowering/pod setting
            [0.70, 0.30, 0.25, 0.03, 0.55, 0.60],  # seed fill
        ])
        priors = torch.stack([corn, soybean], dim=0)
        self.raw_sensitivity = nn.Parameter(torch.stack([
            _logit(v) for v in priors.flatten()
        ]).reshape_as(priors))

    def forward(self, forcing, factors, crop, emergence=90., maturity=1700.):
        """Integrate daily uncoupled exposures across four overlapping phases."""
        if maturity <= emergence:
            raise ValueError("maturity must exceed emergence")
        gdd = forcing[..., 6:7]
        progress = ((gdd - emergence) / (maturity - emergence + 1e-6)).clamp(0, 1)
        edges = gdd.new_tensor([0., .20, .50, .70, 1.01])
        gates = (torch.sigmoid((progress - edges[:-1]) / .035)
                 * torch.sigmoid((edges[1:] - progress) / .035)
                 * torch.sigmoid((gdd - emergence) / 25.))
        _, water, nitrogen, vpd, _ = factors.unbind(-1)
        temp, par = forcing[..., 3], forcing[..., 2]
        exposure = torch.stack([
            1 - water, 1 - vpd, torch.sigmoid((temp - 30.) / 2.),
            torch.sigmoid((8. - temp) / 2.), ((20. - par) / 20.).clamp(0, 1),
            1 - nitrogen,
        ], dim=-1)
        pooled = torch.einsum("btw,btf->bwf", gates, exposure)
        pooled = pooled / gates.sum(1).unsqueeze(-1).clamp_min(1e-4)
        sensitivity = self.raw_sensitivity.sigmoid()[(crop == 5).long()]
        contributions = pooled * sensitivity
        score = contributions.sum(-1)
        return {
            "factor": 1. - .22 * torch.tanh(score.mean(-1)),
            "gates": gates, "exposure": exposure, "contributions": contributions,
            "sensitivity": sensitivity, "window_stress": score,
        }

