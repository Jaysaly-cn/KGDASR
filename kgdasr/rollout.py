# SPDX-License-Identifier: MIT
"""Differentiable reference rollout with fixed soil constants and no local calibration."""

import math
from dataclasses import dataclass

import torch
from torch import nn

from .coupling import CouplingHead
from .windows import CropWindowStressExpert


@dataclass(frozen=True)
class RolloutConfig:
    stride: int = 3
    emergence: float = 90.
    maturity: float = 1700.
    gate_range: float = .10
    radiation_efficiency: float = 3.
    harvest_index: float = .56
    yield_scale: float = 1.15

    def __post_init__(self):
        if type(self.stride) is not int or self.stride < 1:
            raise ValueError("stride must be a positive integer")
        if not 0 <= self.emergence < self.maturity or not 0 <= self.gate_range <= 1:
            raise ValueError("invalid thermal thresholds or gate range")
        if not (0 < self.harvest_index < 1 and self.yield_scale > 0
                and self.radiation_efficiency > 0):
            raise ValueError("invalid endpoint or radiation parameters")


def _smooth(x):
    return 1.1 * torch.sigmoid(8 * (x - .5)) - .05


class Rollout(nn.Module):
    """Forcing [B,T,7], context [B,11] -> daily diagnostics and structured yield."""

    def __init__(self, config=RolloutConfig()):
        super().__init__()
        self.config = config
        self.coupling = CouplingHead()
        self.windows = CropWindowStressExpert()
        self.register_buffer("initial", torch.tensor([.05, .05, 120., .30]))
        self.register_buffer("lower", torch.tensor([0., 0., 0., .02]))
        self.register_buffer("upper", torch.tensor([12., 50., 400., .65]))

    def _responses(self, x, u, gates):
        lai, biomass, n, sw = x.unbind(-1)
        _, _, _, temp, vpd, _, gdd = u.unbind(-1)
        dev = (gdd / self.config.maturity).clamp(0, 1)
        heat = torch.sigmoid((temp - 33.) / 2.5)
        ft = 1 - .16 * heat * (.35 + .65 * torch.sigmoid((dev - .45) / .15))
        fw = .6 + .4 * _smooth((sw - .15) / .20).clamp(1e-10, 1).sqrt()
        fn = _smooth(n / (15 + 8 * biomass + 1e-6)).clamp(0, 1)
        fv = 1 / (1 + vpd.clamp_min(0) / 2)
        raw = torch.stack((ft, fw, fn, fv, dev), -1)

        gw, gn, gv, gt = gates.unbind(-1)
        ft, fv = (ft * gt).clamp(0, 1), (fv * gv).clamp(0, 1)
        water, nitrogen, anomaly = self.coupling(
            *(v.unsqueeze(-1) for v in (ft, fw, fn, lai, n, sw))
        )
        w = (water.squeeze(-1) * gw).clamp(0, 1)
        m = (nitrogen.squeeze(-1) * gn).clamp(0, 1)
        limit = -.1 * torch.logsumexp(-10 * torch.stack((w, m)), dim=0)
        stress = _smooth(1.1 * limit * (1 + anomaly.squeeze(-1)) * ft * fv)
        return raw, torch.stack((ft, w, m, fv, dev), -1), stress.clamp(0, 1)

    def _rates(self, x, u, static, gates):
        lai, biomass, n, sw = x.unbind(-1)
        rain, eto, par, temp, _, dgdd, gdd = u.unbind(-1)
        raw, coupled, stress = self._responses(x, u, gates)
        _, water, _, vpd, dev = coupled.unbind(-1)
        emerged = torch.sigmoid((gdd - self.config.emergence) / 20)
        onset = emerged * (1 - emerged) * dgdd / 20
        fapar = 1 - torch.exp(-.65 * lai)
        photo = .01 * self.config.radiation_efficiency * par * fapar * stress * emerged
        allocation = .05 + .35 * torch.sigmoid(12 * (.45 - dev))
        decay = .008 * (1 + 3 * torch.sigmoid(10 * (dev - .7)))
        dlai = 1.5 * allocation * photo + .45 * onset - decay * lai
        db = photo + .30 * onset

        depth = 300 + 900 * torch.sigmoid(8 * (dev - .25))
        infil = rain * (1 - .30 * torch.sigmoid((sw - .35) / .03))
        et = eto * ((1 - fapar) * (.15 + .35 * raw[:, 1]) + fapar * water * vpd)
        dw = (infil - et) / depth - .15 * (sw - .35).relu() - (sw - .47).relu()

        organic = (static[:, 7] * static[:, 3].clamp(.8, 1.8) * 3000).clamp(500, 15000)
        ph = static[:, 8]
        modifier = .2 + .8 * torch.sigmoid((ph - 4.5) * 3) * torch.sigmoid((8.5 - ph) * 3)
        q10 = 2 ** ((temp - 25) / 10)
        release = math.exp(-9) * q10 * modifier * (1 - 2 * abs(sw - .35)).clamp(.1, 1)
        uptake = 1.5 * n / (40 + n) * biomass / (biomass + 1)
        loss = math.exp(-7) * q10 * _smooth((sw - .20) / .20) + .0005
        dn = release * organic - uptake - loss * n
        return torch.stack((dlai, db, dn, dw), dim=-1)

    def _endpoint(self, forcing, states, crop, windows):
        gdd, temp = forcing[..., 6], forcing[..., 3]
        gate = torch.sigmoid((gdd - 850) / 80) * torch.sigmoid((self.config.maturity - gdd) / 120)
        heat = (gate * torch.sigmoid((temp - 30) / 2)).sum(1) / gate.sum(1).clamp_min(1e-6)
        maturity = torch.sigmoid((gdd[:, -1] - 850) / 200)
        mass = states[:, -1, 1] * self.config.harvest_index * maturity * self.config.yield_scale
        pounds = torch.where(crop == 5, 60., 56.)
        return mass * (1 - .2 * heat) * windows["factor"] * (1000 * .404685642 / .45359237) / pounds

    def forward(self, forcing, static):
        if forcing.ndim != 3 or forcing.shape[2] != 7 or min(forcing.shape[:2]) < 1:
            raise ValueError("expected nonempty forcing [batch, days, 7]")
        batch, days, _ = forcing.shape
        if static.shape != (batch, 11):
            raise ValueError("expected static [batch, 11]")
        for tensor in (forcing, static):
            if tensor.dtype != self.initial.dtype or tensor.device != self.initial.device:
                raise ValueError("input dtype and device must match the model")
            if not torch.isfinite(tensor).all():
                raise ValueError("inputs must be finite")
        if not ((static[:, 10] == 1) | (static[:, 10] == 5)).all():
            raise ValueError("crop code must be 1 (corn) or 5 (soybean)")
        crop = static[:, 10].long()
        gates = torch.cat(self.coupling.static_interaction_gates(static, self.config.gate_range), -1)
        x = self.initial.expand(batch, -1)
        path = [x]
        # Advance at solver knots; interpolate projected states onto the daily grid.
        for i in range(0, days - 1, self.config.stride):
            h = min(self.config.stride, days - 1 - i)
            future = (x + h * self._rates(x, forcing[:, i], static, gates)).clamp(self.lower, self.upper)
            path.extend(torch.lerp(x, future, j / h) for j in range(1, h))
            path.append(future)
            x = future
        states = torch.stack(path, 1)
        raw, coupled, stress = self._responses(states, forcing, gates[:, None, :])
        windows = self.windows(forcing, raw, crop, self.config.emergence, self.config.maturity)
        endpoint = self._endpoint(forcing, states, crop, windows)
        sequence = torch.cat((forcing, states, raw), -1)
        context = torch.cat((static, endpoint[:, None], states[..., 0].amax(1, keepdim=True),
                             x, raw.mean(1), forcing[:, -1, 6:7], windows["factor"][:, None],
                             windows["window_stress"]), -1)
        return dict(states=states, raw=raw, coupled=coupled, stress=stress, static_gates=gates,
                    windows=windows, endpoint=endpoint, sequence=sequence, context=context)

