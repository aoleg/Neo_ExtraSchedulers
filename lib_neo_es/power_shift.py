# Power Shift, Radiance Shift, From Points and PCHIP schedulers, ported from
# https://github.com/silveroxides/ComfyUI_PowerShiftScheduler (770d7b8, v1.0.6), which credits
# Clybius's InverseSquared scheduler (ComfyUI-ClybsChromaNodes) as its basis.
#
# MIT License
#
# Copyright (c) 2025 Silver
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import numpy
import torch
from scipy.interpolate import PchipInterpolator

from lib_neo_es.utils import scheduler_metadata


class PowerShift:
    """Holds the Power Shift curve parameters entered in the extension's accordion."""

    DEFAULT_POWER = 2.0
    DEFAULT_MIDPOINT_SHIFT = 1.0
    power = DEFAULT_POWER
    midpoint_shift = DEFAULT_MIDPOINT_SHIFT


class SigmaPoints:
    """Holds the sigma list the From Points and PCHIP schedulers interpolate."""

    DEFAULT_POINTS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875]
    DEFAULT = ", ".join(str(x) for x in DEFAULT_POINTS)
    points = DEFAULT_POINTS

    @classmethod
    def parse(cls, text: str) -> list[float]:
        """A comma separated list of floats; fewer than two values means the default, as upstream."""
        try:
            points = [float(x.strip()) for x in (text or "").split(",") if x.strip()]
        except ValueError:
            print(f"[Extra Schedulers] cannot read sigma points {text!r}, using the default")
            return cls.DEFAULT_POINTS
        return points if len(points) >= 2 else cls.DEFAULT_POINTS


def _power_shift_sigmas(sigma_table, n, power, midpoint_shift):
    """
    ``(1 - x**power)**power`` over ``x = linspace(0, 1, n, endpoint=False)**midpoint_shift``, as
    timesteps into the model's sigma table. Repeated timesteps are dropped, so the schedule can
    come out shorter than ``n``, as with Beta.
    """
    total_timesteps = len(sigma_table) - 1
    x = numpy.linspace(0, 1, n, endpoint=False)
    x = x**midpoint_shift

    ts_normalized = (1 - x**power) ** power
    ts = numpy.rint(ts_normalized * total_timesteps)

    sigs = []
    last_t = -1
    for t in ts:
        t_int = min(int(t), total_timesteps)
        if t_int != last_t:
            sigs.append(float(sigma_table[t_int]))
        last_t = t_int

    sigs.append(0.0)
    return torch.FloatTensor(sigs)


@scheduler_metadata("power_shift", "Power Shift", need_inner_model=True)
def power_shift_scheduler(n, sigma_min, sigma_max, inner_model, device):
    """Power and midpoint shift from the accordion. Forge's sigma min/max are not used."""
    sigmas = _power_shift_sigmas(inner_model.sigmas, n, PowerShift.power, PowerShift.midpoint_shift)
    return sigmas.to(device)


@scheduler_metadata("radiance_shift", "Radiance Shift", need_inner_model=True)
def radiance_shift_scheduler(n, sigma_min, sigma_max, inner_model, device):
    """The fixed power 2.4 / midpoint 0.98 curve over ``n + 1`` points, minus the penultimate sigma."""
    sigmas = _power_shift_sigmas(inner_model.sigmas, n + 1, 2.4, 0.98)
    return torch.cat((sigmas[:-2], sigmas[-1:])).to(device)


def _point_grid(n):
    base = numpy.array(SigmaPoints.points, dtype=numpy.float32)
    x_base = numpy.linspace(0.0, float(len(base) - 1), len(base))
    x_new = numpy.linspace(0.0, float(len(base) - 1), n)
    return base, x_base, x_new


def _with_final_zero(curve_sigs, device):
    sigs = numpy.concatenate([curve_sigs, numpy.array([0.0], dtype=numpy.float32)])
    return torch.from_numpy(sigs).to(device)


@scheduler_metadata("sigma_curve_from_points", "From Points")
def sigma_curve_from_points_scheduler(n, sigma_min, sigma_max, device):
    """
    The sigma list linearly interpolated over its index to ``n`` points, then 0. The list is
    absolute: the model and Forge's sigma min/max are ignored. At as many steps as points it is
    returned verbatim.
    """
    base, x_base, x_new = _point_grid(n)
    curve_sigs = numpy.interp(x_new, x_base, base).astype(numpy.float32)
    return _with_final_zero(curve_sigs, device)


@scheduler_metadata("sigma_curve_pchip", "PCHIP")
def sigma_curve_pchip_scheduler(n, sigma_min, sigma_max, device):
    """As From Points, with a monotone cubic (PCHIP) spline that does not overshoot."""
    base, x_base, x_new = _point_grid(n)
    curve_sigs = PchipInterpolator(x_base, base)(x_new).astype(numpy.float32)
    return _with_final_zero(curve_sigs, device)
