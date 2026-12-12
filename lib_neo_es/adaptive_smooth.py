# Adaptive Smooth: a model's own schedule, stopped early.
#
# A sampler's last step goes to sigma 0, and what it returns there is the model's estimate of the
# picture at the last sigma it was evaluated at, the tail. The lower the tail, the more of the
# finest detail the model has added: pores, freckles, film grain. Raising the tail leaves that
# detail out, but only up to a point, past which the picture is visibly unfinished.
#
# So the schedule follows the curve the model was made for, with the steps spread from sigma 1
# down to the tail instead of down to the curve's own end, then 0. The tail does not move with the
# step count, so neither does the amount of fine detail.
#
# The curve and the useful tails differ per model, so each supported model has a profile: how to
# recognise it, its curve, and three tails for smoothness 0, 0.5 and 1 (the look of its official
# schedule, the calibrated default, and the most smoothing before artefacts). The tails were
# measured on portraits at 1280x1728 and 1024x1024, 2026-12. A model without a profile runs as
# Forge's Simple.

import math
from dataclasses import dataclass
from typing import Callable

import numpy
import torch
from scipy.special import expit, ndtr, ndtri

from lib_neo_es.utils import scheduler_metadata

NAME, LABEL = "adaptive_smooth", "Adaptive Smooth"

# the slider's step; a typed tail snaps to the nearest one
STEP = 0.01
ANCHOR_SMOOTHNESS = (0.0, 0.5, 1.0)


class AdaptiveSmooth:
    """
    Holds the smoothness entered in the extension's accordion, and the latent size (height,
    width) of the sampling pass about to run, which the extension's script records right before
    each pass (first pass, hires pass, img2img). None until it has fired once.
    """

    DEFAULT = 0.5
    smoothness = DEFAULT
    latent_size = None


@dataclass(frozen=True)
class Profile:
    key: str
    label: str
    # the UI presets whose tail the accordion shows; the run itself goes by the loaded model
    presets: tuple
    # the tails at smoothness 0, 0.5 and 1, ascending
    anchors: tuple
    # (sd_model) -> bool
    matches: Callable
    # (n, tail, inner_model, sd_model) -> n descending sigmas (float64), the last one the tail
    sigmas: Callable
    # (sd_model) -> the shift the profile uses in place of Forge's Shift slider, or None
    own_shift: Callable = None


def snap(smoothness) -> float:
    """A smoothness on the slider: within 0 to 1, on a whole step. Anything unreadable is the default."""
    try:
        value = float(smoothness)
    except (TypeError, ValueError):
        return AdaptiveSmooth.DEFAULT
    if math.isnan(value):
        return AdaptiveSmooth.DEFAULT
    steps = round(min(max(value, 0.0), 1.0) / STEP)
    return round(steps * STEP, 2)


def tail_of(profile: Profile, smoothness) -> float:
    """The tail of a smoothness: straight lines between the profile's three anchors."""
    return float(numpy.interp(snap(smoothness), ANCHOR_SMOOTHNESS, profile.anchors))


def smoothness_of(profile: Profile, tail) -> float:
    """The slider position whose tail is nearest; a tail outside the anchors gives the nearest end."""
    return snap(float(numpy.interp(float(tail), profile.anchors, ANCHOR_SMOOTHNESS)))


def table_sigmas(n: int, tail: float, table) -> numpy.ndarray:
    """
    A flow model's own curve, read off its sigma table as Simple reads it (evenly over the
    table, which is even in time, so the model's shift applies), but from the top of the table
    down to the tail instead of down to the bottom. Between two entries the table is interpolated.
    """
    if torch.is_tensor(table):
        table = table.detach().cpu().double().numpy()
    table = numpy.asarray(table, dtype=numpy.float64)
    index = numpy.arange(len(table), dtype=numpy.float64)
    if n <= 1:
        return table[-1:].copy()
    stop = numpy.interp(tail, table, index)
    return numpy.interp(numpy.linspace(index[-1], stop, n), index, table)


# Ideogram's inference code clamps its time by log-SNR (LOGSNR_MAX 18), which leaves the first
# sigma a hair under 1
LOGIT_NORMAL_TOP = 1.0 - 1.0 / (1.0 + math.exp(9.0))


def logit_normal_sigmas(n: int, tail: float, mean: float, std: float) -> numpy.ndarray:
    """
    Ideogram's curve, ``sigma = expit(mean + std * probit(u))``: its own schedule spaces ``u``
    evenly from 1 to 0, this one from 1 to the ``u`` of the tail.
    """
    if n <= 1:
        return numpy.array([LOGIT_NORMAL_TOP])
    u_tail = ndtr((math.log(tail / (1.0 - tail)) - mean) / std)
    u = numpy.linspace(1.0, u_tail, n)
    return numpy.minimum(expit(mean + std * ndtri(u)), LOGIT_NORMAL_TOP)


def _is_qwen21(sd_model) -> bool:
    # Forge Neo's engine class (backend/diffusion_engine/qwen21.py), by name so that a Forge
    # without it still imports this file
    return type(sd_model).__name__ == "QwenImage21"


# Qwen Image 2.1's scheduler_config.json: use_dynamic_shifting with base_shift 0.5 at 256 image
# tokens and max_shift 0.9 at 8192, straight through (no clamp), as diffusers computes it
QWEN21_SHIFTS = (0.5, 0.9)
QWEN21_TOKENS = (256, 8192)


def qwen21_mu(pixels: float) -> float:
    """The official shift (mu) of Qwen Image 2.1 for an image of this many pixels (16x16 per token)."""
    tokens = pixels / 256.0
    (y1, y2), (x1, x2) = QWEN21_SHIFTS, QWEN21_TOKENS
    return y1 + (y2 - y1) * (tokens - x1) / (x2 - x1)


def flux_sigmas(n: int, tail: float, mu: float) -> numpy.ndarray:
    """
    The exponential time shift ``sigma = e^mu / (e^mu + 1/t - 1)`` with ``t`` even from 1 to the
    ``t`` of the tail: Simple's spacing on that curve, stopped at the tail.
    """
    if n <= 1:
        return numpy.array([1.0])
    alpha = math.exp(mu)
    t_tail = 1.0 / (1.0 + alpha * (1.0 / tail - 1.0))
    t = numpy.linspace(1.0, t_tail, n)
    return alpha / (alpha + (1.0 / t - 1.0))


def _pixels(sd_model):
    """Pixels of the pass about to run, from the latent size the script recorded; None if unknown."""
    if AdaptiveSmooth.latent_size is None:
        return None
    ratio = getattr(getattr(getattr(sd_model, "forge_objects", None), "vae", None), "downscale_ratio", 16)
    if not isinstance(ratio, (int, float)):
        ratio = 16
    h, w = AdaptiveSmooth.latent_size
    return float(h * ratio) * float(w * ratio)


def _qwen21_mu_of(sd_model):
    pixels = _pixels(sd_model)
    return None if pixels is None else qwen21_mu(pixels)


def _qwen21_sigmas(n, tail, inner_model, sd_model):
    # The official schedule is Simple on the size-dependent shift. The tails were measured on it,
    # so the shift is worked out here from the size rather than taken from Forge's Shift slider,
    # which since Forge Neo f8d9f94f (2026-12-11) holds whatever the preset says (3.0 there).
    mu = _qwen21_mu_of(sd_model)
    if mu is None:
        return table_sigmas(n, tail, inner_model.sigmas)
    return flux_sigmas(n, tail, mu)


def _is_ideogram46(sd_model) -> bool:
    # set by the forge-neo-ideogram extension's engine for an Ideogram 4.6 checkpoint
    return bool(getattr(sd_model, "is_ideogram46", False))


# the width of Ideogram 4.6's own preset (V4_6_TURBO_12 in its sampler_configs.py)
IDEOGRAM46_STD = 2.25


def _ideogram46_sigmas(n, tail, inner_model, sd_model):
    # the curve's mean grows with the image size; the engine sets the predictor's time shift to
    # exp(mean) before every sampling pass, so the mean is read back from there
    return logit_normal_sigmas(n, tail, math.log(float(inner_model.predictor.shift)), IDEOGRAM46_STD)


PROFILES = (
    # Simple at 32 steps ends at 0.075. Hair and fabric are unfinished from 0.32 up.
    Profile("qwen21", "Qwen Image 2.1", ("qwen21",), (0.075, 0.21, 0.30), _is_qwen21, _qwen21_sigmas, _qwen21_mu_of),
    # Its own 12 steps end at 0.21, but nothing changes up to 0.40. A weave shows from 0.65 up.
    Profile("ideogram46", "Ideogram 4.6", ("ideogram4",), (0.40, 0.57, 0.65), _is_ideogram46, _ideogram46_sigmas),
)


def profile_of_model(sd_model):
    """The profile of a loaded model, or None."""
    if sd_model is None:
        return None
    return next((profile for profile in PROFILES if profile.matches(sd_model)), None)


def profile_of_preset(preset):
    """The profile the accordion shows for a UI preset, or None."""
    return next((profile for profile in PROFILES if preset in profile.presets), None)


def describe(sd_model, smoothness=None) -> str:
    """What the schedule does on this model, for the infotext."""
    profile = profile_of_model(sd_model)
    if profile is None:
        return "Simple (no profile)"
    smoothness = AdaptiveSmooth.smoothness if smoothness is None else smoothness
    shift = profile.own_shift(sd_model) if profile.own_shift is not None else None
    if shift is None:
        return f"{tail_of(profile, smoothness):.3f} ({profile.label})"
    return f"{tail_of(profile, smoothness):.3f} ({profile.label} at shift {shift:.2f})"


def _simple(n, sigma_min, sigma_max, inner_model, device):
    from modules import sd_schedulers

    return sd_schedulers.simple_scheduler(n, sigma_min, sigma_max, inner_model, device)


@scheduler_metadata(NAME, LABEL, need_inner_model=True)
def adaptive_smooth_scheduler(n, sigma_min, sigma_max, inner_model, device):
    """
    The loaded model's own curve from sigma 1 to the tail its profile gives for the accordion's
    smoothness, then 0; Simple for a model without a profile. Forge's sigma min/max are not used.
    "Discard penultimate sigma" removes the tail itself, so it must be off.
    """
    # Forge hands over its link to the predictor (the sigma table, the shift), with the engine on it
    sd_model = getattr(inner_model, "inner_model", None)
    profile = profile_of_model(sd_model)
    if profile is None:
        return _simple(n, sigma_min, sigma_max, inner_model, device)

    tail = tail_of(profile, AdaptiveSmooth.smoothness)
    sigmas = numpy.append(profile.sigmas(n, tail, inner_model, sd_model), 0.0)
    return torch.from_numpy(sigmas).float().to(device)
