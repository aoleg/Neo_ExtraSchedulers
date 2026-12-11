import math

import numpy
import torch

from lib_neo_es.adaptive_smooth import adaptive_smooth_scheduler
from lib_neo_es.power_shift import (
    power_shift_scheduler,
    radiance_shift_scheduler,
    sigma_curve_from_points_scheduler,
    sigma_curve_pchip_scheduler,
)
from lib_neo_es.utils import scheduler_metadata


class CustomSigmas:
    """Holds the expression / sigma list entered in the extension's accordion."""

    DEFAULT = "m + (M-m)*(1-x)**3"
    expression = DEFAULT


@scheduler_metadata("cosine", "Cosine")
def cosine_scheduler(n, sigma_min, sigma_max, device):
    sigmas = torch.zeros(n, device=device)
    if n == 1:
        sigmas[0] = sigma_max**0.5
    else:
        for x in range(n):
            p = x / (n - 1)
            C = sigma_min + 0.5 * (sigma_max - sigma_min) * (1 - math.cos(math.pi * (1 - p**0.5)))
            sigmas[x] = C
    return torch.cat([sigmas, sigmas.new_zeros([1])])


@scheduler_metadata("cosexp", "CosineExponential blend")
def cosexpblend_scheduler(n, sigma_min, sigma_max, device):
    sigmas = []
    if n == 1:
        sigmas.append(sigma_max**0.5)
    else:
        K = (sigma_min / sigma_max) ** (1 / (n - 1))
        E = sigma_max
        for x in range(n):
            p = x / (n - 1)
            C = sigma_min + 0.5 * (sigma_max - sigma_min) * (1 - math.cos(math.pi * (1 - p**0.5)))
            sigmas.append(C + p * (E - C))
            E *= K
    sigmas += [0.0]
    return torch.FloatTensor(sigmas).to(device)


##  phi scheduler modified from original by @extraltodeus
@scheduler_metadata("phi", "Phi")
def phi_scheduler(n, sigma_min, sigma_max, device):
    sigmas = torch.zeros(n, device=device)
    if n == 1:
        sigmas[0] = sigma_max**0.5
    else:
        phi = (1 + 5**0.5) / 2
        for x in range(n):
            sigmas[x] = sigma_min + (sigma_max - sigma_min) * ((1 - x / (n - 1)) ** (phi * phi))
    return torch.cat([sigmas, sigmas.new_zeros([1])])


@scheduler_metadata("laplace", "Laplace")
def get_sigmas_laplace(n, sigma_min, sigma_max, device="cpu"):
    """Constructs the noise schedule proposed by Tiankai et al. (2024)."""
    mu = 0.0
    beta = 0.5
    epsilon = 1e-5  # avoid log(0)
    x = torch.linspace(0, 1, n, device=device)

    def clamp(x):
        return torch.clamp(x, min=sigma_min, max=sigma_max)

    lmb = mu - beta * torch.sign(0.5 - x) * torch.log(1 - 2 * torch.abs(0.5 - x) + epsilon)
    sigmas = clamp(torch.exp(lmb))
    return torch.cat([sigmas, sigmas.new_zeros([1])])


@scheduler_metadata("karras_dyn", "Karras Dynamic")
def get_sigmas_karras_dynamic(n, sigma_min, sigma_max, device="cpu"):
    """Constructs the noise schedule of Karras et al. (2022)."""
    rho = 7.0
    ramp = torch.linspace(0, 1, n, device=device)
    min_inv_rho = sigma_min ** (1 / rho)
    max_inv_rho = sigma_max ** (1 / rho)
    sigmas = torch.zeros_like(ramp)
    for i in range(n):
        sigmas[i] = (max_inv_rho + ramp[i] * (min_inv_rho - max_inv_rho)) ** (math.cos(i * math.tau / n) * 2 + rho)
    return torch.cat([sigmas, sigmas.new_zeros([1])])


@scheduler_metadata("custom", "custom")
def custom_scheduler(n, sigma_min, sigma_max, device):
    custom_sigmas = CustomSigmas.expression

    if "import" in custom_sigmas:
        sigmas = torch.linspace(sigma_max, sigma_min, n, device=device)
    elif "eval" in custom_sigmas:
        sigmas = torch.linspace(sigma_max, sigma_min, n, device=device)
    elif "scripts" in custom_sigmas:
        sigmas = torch.linspace(sigma_max, sigma_min, n, device=device)

    elif custom_sigmas[0] == "[" and custom_sigmas[-1] == "]":
        sigmasList = [float(x) for x in custom_sigmas.strip("[]").split(",")]

        if sigmasList[0] == 1.0 and sigmasList[-1] == 0.0:
            for x in range(len(sigmasList)):
                sigmasList[x] *= sigma_max - sigma_min
                sigmasList[x] += sigma_min

        xs = numpy.linspace(0, 1, len(sigmasList))
        ys = numpy.log(sigmasList[::-1])

        new_xs = numpy.linspace(0, 1, n)
        new_ys = numpy.interp(new_xs, xs, ys)

        interpolated_ys = numpy.exp(new_ys)[::-1].copy()
        sigmas = torch.tensor(interpolated_ys, device=device)
    else:
        sigmas = torch.linspace(sigma_max, sigma_min, n, device=device)

        phi = (1 + 5**0.5) / 2
        pi = math.pi

        s = 0
        while s < n:
            x = (s) / (n - 1)
            M = sigma_max
            m = sigma_min

            sigmas[s] = eval(custom_sigmas)
            s += 1
    return torch.cat([sigmas, sigmas.new_zeros([1])])


# Qwen/Qwen-Image-2.1-Turbo, model_index.json "sample_sigmas". The repo's scheduler config has
# shift 1.0 and no dynamic shifting, so diffusers uses these values as-is; Forge Neo's
# PredictionFlux maps sigma to the model timestep unchanged, so returning them literally
# reproduces the official schedule. Resolution-independent, so hires fix reuses it as-is.
QWEN21_TURBO_SIGMAS = [1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568]


def _loglinear_interp(t_steps, num_steps):
    """Log-linear interpolation of a decreasing list of positive sigmas (as in Align Your Steps)."""
    xs = numpy.linspace(0, 1, len(t_steps))
    ys = numpy.log(numpy.asarray(t_steps, dtype=numpy.float64)[::-1])

    new_xs = numpy.linspace(0, 1, num_steps)
    new_ys = numpy.interp(new_xs, xs, ys)

    return numpy.exp(new_ys)[::-1].copy()


@scheduler_metadata("qwen21_turbo", "Qwen Image 2.1 Turbo")
def qwen21_turbo_scheduler(n, sigma_min, sigma_max, device):
    """
    The eight-step schedule shipped with Qwen Image 2.1 Turbo (CFG 1).

    ``sigma_min`` / ``sigma_max`` are ignored: the list is absolute. At 8 steps it is returned
    verbatim; any other count is log-linearly interpolated from it, which is a guess the model
    was not distilled for. "Discard penultimate sigma" requests one extra step, so it must be
    off for the literal schedule.
    """
    sigmas = QWEN21_TURBO_SIGMAS
    if n != len(sigmas):
        sigmas = _loglinear_interp(sigmas, n)
    sigmas = torch.tensor(list(sigmas) + [0.0], dtype=torch.float32, device=device)
    return sigmas


class Krea2Reference:
    """
    The image token count the Krea 2 Reference scheduler shifts for.

    ``get_sigmas`` hands a scheduler only ``n`` and the sigma bounds (width and height go to
    the built-in "Flux2" alone, by label), so the extension's script records the latent size
    of the pass about to run in ``process_before_every_sampling``, which fires right before
    the first pass, the hires pass and img2img. Until it has fired once, 1024x1024.
    """

    # krea-ai/krea-2 sampling.py: minres=256, maxres=1280, y1=0.5, y2=1.15, and
    # x = (res // (ae.compression * patch))**2 with compression 8 and patch 2.
    MIN_TOKENS, MAX_TOKENS = (256 // 16) ** 2, (1280 // 16) ** 2  # 256, 6400
    MIN_MU, MAX_MU = 0.5, 1.15

    DEFAULT_TOKENS = (1024 // 16) ** 2  # 4096
    tokens = DEFAULT_TOKENS

    @classmethod
    def mu(cls, tokens=None) -> float:
        """Linear in the token count, unclamped, as in the reference. 0.906 at 1024x1024."""
        tokens = cls.tokens if tokens is None else tokens
        slope = (cls.MAX_MU - cls.MIN_MU) / (cls.MAX_TOKENS - cls.MIN_TOKENS)
        return slope * tokens + (cls.MIN_MU - slope * cls.MIN_TOKENS)

    @staticmethod
    def tokens_of_latent(shape) -> int:
        """Image tokens of a latent: the DiT pads each spatial dim up to the patch size 2."""
        h, w = shape[-2], shape[-1]
        return math.ceil(h / 2) * math.ceil(w / 2)


def krea2_reference_sigmas(n: int, tokens: int) -> torch.Tensor:
    """
    The schedule of krea-ai/krea-2 sampling.py, ``timesteps()``::

        ts = linspace(1, 0, steps + 1)
        ts = exp(mu) / (exp(mu) + (1 / ts - 1))

    which is ``flux_time_shift(mu, 1.0, t)`` over the same grid, with ``mu`` from the image
    size. The final 0 is written directly rather than computed, since ``1 / 0`` is inf.
    """
    mu = Krea2Reference.mu(tokens)
    t = torch.linspace(1.0, 0.0, n + 1, dtype=torch.float64)
    sigmas = torch.zeros_like(t)
    inner = t[:-1]
    sigmas[:-1] = math.exp(mu) / (math.exp(mu) + (1.0 / inner - 1.0))
    return sigmas.float()


@scheduler_metadata("krea2_reference", "Krea 2 Reference")
def krea2_reference_scheduler(n, sigma_min, sigma_max, device):
    """
    The resolution-adaptive schedule of the official Krea 2 sampler.

    ``sigma_min`` / ``sigma_max`` are ignored: the curve runs from 1 to 0 in the model's own
    sigma units, which Forge Neo passes to the transformer unchanged. The step count is the
    grid; the resolution sets the shift ``mu``. Nothing depends on the model's fixed shift.
    """
    return krea2_reference_sigmas(n, Krea2Reference.tokens).to(device)


__scheduler_funcs__ = [
    cosine_scheduler,
    cosexpblend_scheduler,
    phi_scheduler,
    get_sigmas_laplace,
    get_sigmas_karras_dynamic,
    custom_scheduler,
    qwen21_turbo_scheduler,
    krea2_reference_scheduler,
    power_shift_scheduler,
    radiance_shift_scheduler,
    sigma_curve_from_points_scheduler,
    sigma_curve_pchip_scheduler,
    adaptive_smooth_scheduler,
]
