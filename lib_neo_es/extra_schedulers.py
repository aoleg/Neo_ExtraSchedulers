import math

import numpy
import torch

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


__scheduler_funcs__ = [
    cosine_scheduler,
    cosexpblend_scheduler,
    phi_scheduler,
    get_sigmas_laplace,
    get_sigmas_karras_dynamic,
    custom_scheduler,
    qwen21_turbo_scheduler,
]
