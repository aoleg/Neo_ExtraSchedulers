import torch
from k_diffusion.sampling import default_noise_sampler, offset_first_sigma_for_snr
from tqdm.auto import trange

from lib_neo_es.utils import (
    churn_generator,
    dy_sampling_step_cfgpp,
    enable_cfgpp,
    sampler_metadata,
    smea_sampling_step_cfgpp,
)

CHURN_PARAMS = ("s_churn", "s_tmin", "s_tmax", "s_noise")


@sampler_metadata("Euler CFG++", aliases=["k_euler_cfgpp"], extra_params=CHURN_PARAMS)
@torch.no_grad()
def sample_euler_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0):
    """Implements Algorithm 2 (Euler steps) from Karras et al. (2022)."""
    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    generator = churn_generator(x, s_churn)

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = min(s_churn / (len(sigmas) - 1), 2**0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.0
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x = x + eps * (sigma_hat**2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        # Euler method
        x = cfgpp.step(x, sigma_hat, sigmas[i + 1], denoised)
    return x


@sampler_metadata("Euler Dy CFG++", aliases=["k_euler_dy_cfgpp"], extra_params=CHURN_PARAMS)
@torch.no_grad()
def sample_euler_dy_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0):
    """CFG++ version of Euler Dy by KoishiStar."""
    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    generator = churn_generator(x, s_churn)

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = min(s_churn / (len(sigmas) - 1), 2**0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.0
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x = x + eps * (sigma_hat**2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        # Euler method
        x = cfgpp.step(x, sigma_hat, sigmas[i + 1], denoised)

        if sigmas[i + 1] > 0:
            if i // 2 == 1:
                x = dy_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args)

    return x


@sampler_metadata("Euler SMEA Dy CFG++", aliases=["k_euler_smea_dy_cfgpp"], extra_params=CHURN_PARAMS)
@torch.no_grad()
def sample_euler_smea_dy_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, s_churn=0.0, s_tmin=0.0, s_tmax=float("inf"), s_noise=1.0):
    """CFG++ version of Euler SMEA Dy by KoishiStar."""
    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    generator = churn_generator(x, s_churn)

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = min(s_churn / (len(sigmas) - 1), 2**0.5 - 1) if s_tmin <= sigmas[i] <= s_tmax else 0.0
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x = x + eps * (sigma_hat**2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        # Euler method
        x = cfgpp.step(x, sigma_hat, sigmas[i + 1], denoised)

        if sigmas[i + 1] > 0:
            if i + 1 // 2 == 1:  # ??  this is i == 1; why not if i // 2 == 1 same as Euler Dy
                x = dy_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args)
            if i + 1 // 2 == 0:  # ??  this is i == 0
                x = smea_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args)
    return x


#   ------------------------------------------------------------------ reForge flavour --
#
#   reForge's `sample_euler_dy_cfg_pp` / `sample_euler_smea_dy_cfg_pp`
#   (`ldm_patched/k_diffusion/sampling.py`) compute gamma with **max**, not min:
#
#       gamma = max(s_churn / (len(sigmas) - 1), 2**0.5 - 1)
#       if s_dy_pow >= 0:
#           gamma = gamma * (1.0 - (i / (len(sigmas) - 2)) ** s_dy_pow)
#
#   and ship `s_churn = 0.0`, `s_dy_pow = -1.0`. The decay branch therefore never runs and
#   gamma sits at 0.4142 on *every* step: the latent is re-noised to `sigma * 1.414` each
#   time and denoised again. It is almost certainly a min/max slip inherited from Koishi-
#   Star's original, but it is not a small one - it is the defining character of these
#   samplers, and it is why they anneal away artifacts other samplers keep. RAUNet's
#   scaling-block rewrite is the clearest example: it blotches under every sampler that
#   does not churn, and is clean under these.
#
#   So they are worth having as *alternatives* rather than as a correction to the samplers
#   above, which keep the mathematically sensible `min` and give a different, sharper,
#   more detailed image. Same reason both exist upstream in spirit: they are two effects,
#   not a right and a wrong one.
#
#   Everything else is shared with the non-reForge versions - notably `cfgpp.step`, which
#   carries the signal coefficient so these also work on flow-matching models where
#   reForge's `x = denoised + d * sigmas[i + 1]` would be wrong. On epsilon models (SD1.x,
#   SDXL) alpha is exactly 1 and the two are the same expression.


def _reforge_gamma(sigmas, i, s_churn, s_tmin, s_tmax, s_dy_pow):
    """reForge's gamma. Bug-for-bug, including the `max` and the un-clamped `i / (n - 2)`."""

    if not (s_tmin <= sigmas[i] <= s_tmax):
        return 0.0
    gamma = max(s_churn / (len(sigmas) - 1), 2**0.5 - 1)
    if s_dy_pow >= 0:
        gamma = gamma * (1.0 - (i / (len(sigmas) - 2)) ** s_dy_pow)
    return gamma


@sampler_metadata("Euler Dy CFG++ (reForge)", aliases=["k_euler_dy_cfgpp_reforge"], extra_params=CHURN_PARAMS)
@torch.no_grad()
def sample_euler_dy_cfgpp_reforge(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    s_churn=0.0,
    s_tmin=0.0,
    s_tmax=float("inf"),
    s_noise=1.0,
    s_dy_pow=-1.0,
    s_extra_steps=True,
):
    """Euler Dy CFG++ with reForge's always-on churn. See the block comment above."""

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    generator = churn_generator(x, s_churn, always=True)

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _reforge_gamma(sigmas, i, s_churn, s_tmin, s_tmax, s_dy_pow)
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x = x + eps * (sigma_hat**2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        x = cfgpp.step(x, sigma_hat, sigmas[i + 1], denoised)

        if sigmas[i + 1] > 0 and s_extra_steps and i // 2 == 1:
            x = dy_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args)

    return x


@sampler_metadata("Euler SMEA Dy CFG++ (reForge)", aliases=["k_euler_smea_dy_cfgpp_reforge"], extra_params=CHURN_PARAMS)
@torch.no_grad()
def sample_euler_smea_dy_cfgpp_reforge(
    model,
    x,
    sigmas,
    extra_args=None,
    callback=None,
    disable=None,
    s_churn=0.0,
    s_tmin=0.0,
    s_tmax=float("inf"),
    s_noise=1.0,
    s_dy_pow=-1.0,
    s_extra_steps=True,
):
    """Euler SMEA Dy CFG++ with reForge's always-on churn. See the block comment above."""

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    s_in = x.new_ones([x.shape[0]])

    generator = churn_generator(x, s_churn, always=True)

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _reforge_gamma(sigmas, i, s_churn, s_tmin, s_tmax, s_dy_pow)
        sigma_hat = sigmas[i] * (gamma + 1)
        if gamma > 0:
            eps = torch.randn(x.shape, generator=generator).to(x) * s_noise
            x = x + eps * (sigma_hat**2 - sigmas[i] ** 2) ** 0.5
        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        x = cfgpp.step(x, sigma_hat, sigmas[i + 1], denoised)

        if sigmas[i + 1] > 0 and s_extra_steps:
            #   `i + 1 // 2` is `i + (1 // 2)` == `i`, so these fire at i == 1 and i == 0.
            #   reForge has the same expression; kept bug-for-bug, as in the non-reForge
            #   version above.
            if i + 1 // 2 == 1:
                x = dy_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args)
            if i + 1 // 2 == 0:
                x = smea_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args)

    return x


@sampler_metadata("Euler a CFG++", aliases=["k_euler_a_cfgpp"], options={"uses_ensd": True}, extra_params=("eta", "s_noise"))
@torch.no_grad()
def sample_euler_ancestral_cfgpp(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None):
    """Ancestral sampling with Euler method steps."""
    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    # the ancestral step divides by alpha, which is 0 at sigma == 1 on a flow model
    if cfgpp.predictor is not None:
        sigmas = offset_first_sigma_for_snr(sigmas, cfgpp.predictor)
    s_in = x.new_ones([x.shape[0]])

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        d = cfgpp.noise(x, sigmas[i])

        sigma_down, sigma_up, alpha_next = cfgpp.ancestral_step(sigmas[i], sigmas[i + 1], eta)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})

        # Euler method
        x = alpha_next * denoised + sigma_down * d
        if sigmas[i + 1] > 0:
            x = x + alpha_next * noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up
    return x
