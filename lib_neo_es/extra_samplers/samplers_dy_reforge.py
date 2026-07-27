"""
reForge's "DY" sampler family. **These are SDXL / SD1.x samplers.**

They run on flow-matching models (Flux, SD3, Qwen-Image, Krea 2) and the churn is correct
there — `apply_churn` handles the coordinate change — but they do not converge to a
coherent image on those at any practical step count. Re-noising away 41% of the signal
every step needs a lot of steps to recover from, and flow models are typically run at few,
more so with a Turbo LoRA. Where they earn their place is SDXL, and particularly SDXL under
aggressive UNet-scaling extensions: RAUNet's scaling-block rewrite blotches under every
sampler that does not churn and is clean under all eight, in both Simple and Advanced modes.

reForge (`ldm_patched/k_diffusion/sampling.py`) ships seven samplers with `dy` in the
name, every one of them documented as "with dynamic thresholding". There is no
thresholding anywhere in any of them. What they actually do is this, at the top of the
sampling loop:

    gamma = 2**0.5 - 1                              # 0.4142, unconditional
    if s_dy_pow >= 0:                               # shipped default is -1.0
        gamma = gamma * (1.0 - (i / (len(sigmas) - 2)) ** s_dy_pow)
    sigma_hat = sigmas[i] * (gamma + 1)
    if gamma > 0:
        eps = torch.randn_like(x) * s_noise
        x = x - eps * (sigma_hat**2 - sigmas[i] ** 2) ** 0.5

`s_dy_pow` defaults to -1.0 in reForge's `modules/shared_options.py` for all seven, so
the decay branch never runs and gamma sits at 0.4142 on *every* step: the latent is
re-noised to `sigma * 1.414` and denoised again, start to finish. It is the same effect
the two `Euler * Dy CFG++ (reForge)` samplers in `samplers_cfgpp.py` get from their
`max`-instead-of-`min` gamma, just written as a constant instead of arrived at by
accident - softer, less fine detail, and it anneals away artifacts that other samplers
keep.

That churn is the entire character of the family; the solver underneath each one is
stock. So these ports are the stock Forge Neo solver bodies with reForge's churn
preamble grafted on - `apply_churn`, which is where the flow-matching correction lives.

Deliberate deviations from reForge, all of them documented at their use site or in
`apply_churn`:

- `s_extra_steps` is dropped. All seven read it from options; only `euler_dy` and
  `euler_smea_dy` (already ported, in `samplers_cfgpp.py`) ever use it. In these it is
  read and never referenced.
- The churn noise comes from `churn_generator`, as in the existing reForge ports, not
  from a bare `torch.randn_like`.
- The SDE variants use `default_noise_sampler` rather than a `BrownianTreeNoiseSampler`.
  See `_NOISE_SAMPLER_NOTE` below.
- Churn runs in epsilon-equivalent coordinates so it is correct on flow-matching models;
  bit-identical to reForge on epsilon models. See `apply_churn`.
"""

import torch
from k_diffusion.sampling import default_noise_sampler
from tqdm.auto import trange

from lib_neo_es.utils import (
    EpsCoords,
    apply_churn,
    churn_generator,
    enable_cfgpp,
    get_predictor,
    half_log_snr_fn,
    sampler_metadata,
)

#   reForge builds its own `BrownianTreeNoiseSampler` inside each SDE sampler, seeded from
#   `extra_args.get("seed", None)`. That key is not in `sampler_extra_args` - not in Neo
#   (`modules/sd_samplers_kdiffusion.py:184`) and not in reForge either
#   (`modules/sd_samplers_kdiffusion.py:243`) - and reForge's `AlterSampler` registers every
#   sampler with empty options, so `brownian_noise` never fires and no noise sampler is
#   injected from outside. The seed is therefore always `None`, and `BatchedBrownianTree`
#   answers that with `torch.randint(0, 2**63 - 1, ())`: reForge's SDE DY samplers do not
#   reproduce from a seed.
#
#   Setting `brownian_noise: True` here would fix the seeding but not the range - Neo builds
#   the tree over `[sigmas.min(), sigmas.max()]`, and churn queries it above `sigmas.max()`,
#   outside its interval. So these use `default_noise_sampler` instead, imported from
#   `k_diffusion.sampling` so it picks up Forge's `TorchHijack` (`knowledge_samplers.md` §6)
#   and is both seed-reproducible and batch-size invariant.
#
#   One visible consequence: reForge calls the noise sampler with an inflated second
#   argument, `noise_sampler(sigmas[i], sigmas[i + 1] * (gamma + 1))`, which for a Brownian
#   tree selects a wider interval than the step it is noising. `default_noise_sampler`
#   ignores both arguments, so the quirk is preserved in the call and has no effect. The
#   calls are left as reForge writes them.

_DY_GAMMA = 2**0.5 - 1


def _dy_gamma(i, n_sigmas, s_dy_pow, gamma=_DY_GAMMA):
    """
    reForge's DY gamma, bug-for-bug.

    `s_dy_pow < 0` (the shipped default) means the decay never applies and this is a
    constant. Pass `gamma` in to carry the previous step's value: `dpmpp_2m_sde_dy` and
    `dpmpp_3m_sde_dy` initialise gamma *outside* their loop and reassign it, so the decay
    compounds there and does not in the others. Unreachable at the default, kept anyway.

    `i / (n_sigmas - 2)` divides by zero at a single sampling step, also only when the
    decay is enabled. Also reForge's.
    """
    if s_dy_pow >= 0:
        gamma = gamma * (1.0 - (i / (n_sigmas - 2)) ** s_dy_pow)
    return gamma


@sampler_metadata("DPM++ 2M DY (reForge)", aliases=["k_dpmpp_2m_dy_reforge"], options={"scheduler": "karras"}, extra_params=("s_noise",))
@torch.no_grad()
def sample_dpmpp_2m_dy_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1.0, s_dy_pow=-1.0):
    """DPM-Solver++(2M) with reForge's always-on churn. The one member of the family with
    no CFG++ in it, so it does not want a low CFG scale.

    The solver body is epsilon-form, as Neo's own `sample_dpmpp_2m` is, so it runs through
    `EpsCoords` — a no-op on epsilon models and the flow-matching correction otherwise.
    """

    extra_args = {} if extra_args is None else extra_args
    coords = EpsCoords(get_predictor(model), sigmas)
    sigmas, se = coords.sigmas, coords.sigmas_eps
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()  # noqa: E731
    t_fn = lambda sigma: sigma.log().neg()  # noqa: E731

    generator = churn_generator(x, 0.0, always=True)

    old_denoised = None
    h_last = None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _dy_gamma(i, len(sigmas), s_dy_pow)
        x, sigma_hat = apply_churn(x, sigmas[i], gamma, s_noise, generator, coords, add=False)

        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        xe = coords.to_eps(x, sigma_hat)

        # h_last is tracked rather than recomputed from sigmas[i - 1]: the previous step
        # ran at its own sigma_hat, not at its sigma.
        t, t_next = t_fn(coords.sigma_to_eps(sigma_hat)), t_fn(se[i + 1])
        h = t_next - t
        if old_denoised is None or se[i + 1] == 0:
            xe = (sigma_fn(t_next) / sigma_fn(t)) * xe - (-h).expm1() * denoised
        else:
            r = h_last / h
            denoised_d = (1 + 1 / (2 * r)) * denoised - (1 / (2 * r)) * old_denoised
            xe = (sigma_fn(t_next) / sigma_fn(t)) * xe - (-h).expm1() * denoised_d
        old_denoised = denoised
        h_last = h

        x = coords.from_eps(xe, sigmas[i + 1])

    return x


@sampler_metadata("DPM++ 2M DY CFG++ (reForge)", aliases=["k_dpmpp_2m_dy_cfg_pp_reforge"], options={"scheduler": "karras"}, extra_params=("s_noise",))
@torch.no_grad()
def sample_dpmpp_2m_dy_cfg_pp_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1.0, s_dy_pow=-1.0):
    """DPM-Solver++(2M) CFG++ with reForge's always-on churn.

    The solver is Neo's built-in `DPM++ 2M CFG++` verbatim. Unlike the Euler CFG++
    samplers this one is not written in terms of `to_d`, so there is no `cfgpp.step` to
    route it through and no alpha to carry term by term; it runs in epsilon coordinates
    instead, exactly as the `samplers_cfgpp_reforge.py` pair does.
    """

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    coords = EpsCoords(cfgpp.predictor, sigmas)
    sigmas, se = coords.sigmas, coords.sigmas_eps
    s_in = x.new_ones([x.shape[0]])
    t_fn = lambda sigma: sigma.log().neg()  # noqa: E731

    generator = churn_generator(x, 0.0, always=True)

    old_uncond_denoised = None
    h_last = None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _dy_gamma(i, len(sigmas), s_dy_pow)
        x, sigma_hat = apply_churn(x, sigmas[i], gamma, s_noise, generator, coords, add=False)

        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        xe = coords.to_eps(x, sigma_hat)

        t, t_next = t_fn(coords.sigma_to_eps(sigma_hat)), t_fn(se[i + 1])
        h = t_next - t
        if old_uncond_denoised is None or se[i + 1] == 0:
            denoised_mix = -torch.exp(-h) * cfgpp.uncond_denoised
        else:
            r = h_last / h
            denoised_mix = -torch.exp(-h) * cfgpp.uncond_denoised - torch.expm1(-h) * (1 / (2 * r)) * (denoised - old_uncond_denoised)
        xe = denoised + denoised_mix + torch.exp(-h) * xe

        old_uncond_denoised = cfgpp.uncond_denoised
        h_last = h

        x = coords.from_eps(xe, sigmas[i + 1])

    return x


@sampler_metadata("Euler a DY CFG++ (reForge)", aliases=["k_euler_a_dy_cfg_pp_reforge"], options={"uses_ensd": True}, extra_params=("eta", "s_noise"))
@torch.no_grad()
def sample_euler_ancestral_dy_cfg_pp_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None, s_dy_pow=-1.0):
    """Ancestral Euler CFG++ with reForge's always-on churn.

    Three sources of stochasticity stacked: the churn, the ancestral noise, and whatever
    the schedule already carries. The ancestral step is taken from `sigma_hat`, not from
    `sigmas[i]`, so the churn widens every step as well as re-noising it.

    `cfgpp.step` / `cfgpp.ancestral_step` carry the signal coefficient directly here, so
    unlike the two above this body needs no coordinate change - only the churn does.
    """

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    # the ancestral step divides by alpha, which is 0 at sigma == 1 on a flow model
    coords = EpsCoords(cfgpp.predictor, sigmas)
    sigmas = coords.sigmas
    s_in = x.new_ones([x.shape[0]])

    generator = churn_generator(x, 0.0, always=True)

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _dy_gamma(i, len(sigmas), s_dy_pow)
        x, sigma_hat = apply_churn(x, sigmas[i], gamma, s_noise, generator, coords, add=False)

        denoised = model(x, sigma_hat * s_in, **extra_args)
        d = cfgpp.noise(x, sigma_hat)

        sigma_down, sigma_up, alpha_next = cfgpp.ancestral_step(sigma_hat, sigmas[i + 1], eta)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        # Euler method
        x = alpha_next * denoised + sigma_down * d
        if sigmas[i + 1] > 0:
            x = x + alpha_next * noise_sampler(sigma_hat, sigmas[i + 1] * (gamma + 1)) * s_noise * sigma_up

    return x


@sampler_metadata("DPM++ 2M SDE DY (reForge)", aliases=["k_dpmpp_2m_sde_dy_reforge"], options={"scheduler": "exponential"}, extra_params=("eta", "s_noise"))
@torch.no_grad()
def sample_dpmpp_2m_sde_dy_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None, solver_type="midpoint", s_dy_pow=-1.0):
    """DPM-Solver++(2M) SDE with reForge's always-on churn.

    Present in reForge's `sampling.py` but absent from its `samplers_data_alter` list, so
    it has never been selectable there. Included for completeness of the family.

    Neo's own `sample_dpmpp_2m_sde` body carries `alpha_t` explicitly, so this one needs no
    coordinate change either - only the churn does.
    """

    if len(sigmas) <= 1:
        return x
    if solver_type not in {"heun", "midpoint"}:
        raise ValueError("solver_type must be 'heun' or 'midpoint'")

    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    s_in = x.new_ones([x.shape[0]])

    predictor = get_predictor(model)
    lambda_fn = half_log_snr_fn(predictor)
    coords = EpsCoords(predictor, sigmas)
    sigmas = coords.sigmas

    generator = churn_generator(x, 0.0, always=True)

    gamma = _DY_GAMMA  # carried across steps, as reForge does here (see `_dy_gamma`)
    old_denoised = None
    h, h_last = None, None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _dy_gamma(i, len(sigmas), s_dy_pow, gamma)
        x, sigma_hat = apply_churn(x, sigmas[i], gamma, s_noise, generator, coords, add=False)

        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        if sigmas[i + 1] == 0:
            # Denoising step
            x = denoised
        else:
            # DPM-Solver++(2M) SDE, from sigma_hat rather than sigmas[i]
            lambda_s, lambda_t = lambda_fn(sigma_hat), lambda_fn(sigmas[i + 1])
            h = lambda_t - lambda_s
            h_eta = h * (eta + 1)

            alpha_t = sigmas[i + 1] * lambda_t.exp()

            x = sigmas[i + 1] / sigma_hat * (-h * eta).exp() * x + alpha_t * (-h_eta).expm1().neg() * denoised

            if old_denoised is not None:
                r = h_last / h
                if solver_type == "heun":
                    x = x + alpha_t * ((-h_eta).expm1().neg() / (-h_eta) + 1) * (1 / r) * (denoised - old_denoised)
                elif solver_type == "midpoint":
                    x = x + 0.5 * alpha_t * (-h_eta).expm1().neg() * (1 / r) * (denoised - old_denoised)

            if eta > 0 and s_noise > 0:
                x = x + noise_sampler(sigma_hat, sigmas[i + 1] * (gamma + 1)) * sigmas[i + 1] * (-2 * h * eta).expm1().neg().sqrt() * s_noise

        old_denoised = denoised
        h_last = h

    return x


@sampler_metadata(
    "DPM++ 3M SDE DY (reForge)",
    aliases=["k_dpmpp_3m_sde_dy_reforge"],
    options={"scheduler": "exponential", "discard_next_to_last_sigma": True},
    extra_params=("eta", "s_noise"),
)
@torch.no_grad()
def sample_dpmpp_3m_sde_dy_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None, s_dy_pow=-1.0):
    """DPM-Solver++(3M) SDE with reForge's always-on churn.

    reForge's version has `# TODO not working properly` over its noise line, and its
    argument mismatch is preserved below: the noise is drawn against `sigmas[i]` (not
    `sigma_hat`) and an inflated `sigmas[i + 1]`, while being scaled by a `sigmas[i + 1]`
    that is not inflated.
    """

    if len(sigmas) <= 1:
        return x

    extra_args = {} if extra_args is None else extra_args
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler
    s_in = x.new_ones([x.shape[0]])

    predictor = get_predictor(model)
    lambda_fn = half_log_snr_fn(predictor)
    coords = EpsCoords(predictor, sigmas)
    sigmas = coords.sigmas

    generator = churn_generator(x, 0.0, always=True)

    gamma = _DY_GAMMA  # carried across steps, as reForge does here (see `_dy_gamma`)
    denoised_1, denoised_2 = None, None
    h, h_1, h_2 = None, None, None

    for i in trange(len(sigmas) - 1, disable=disable):
        gamma = _dy_gamma(i, len(sigmas), s_dy_pow, gamma)
        x, sigma_hat = apply_churn(x, sigmas[i], gamma, s_noise, generator, coords, add=False)

        denoised = model(x, sigma_hat * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigma_hat, "denoised": denoised})

        if sigmas[i + 1] == 0:
            # Denoising step
            x = denoised
        else:
            lambda_s, lambda_t = lambda_fn(sigma_hat), lambda_fn(sigmas[i + 1])
            h = lambda_t - lambda_s
            h_eta = h * (eta + 1)

            alpha_t = sigmas[i + 1] * lambda_t.exp()

            x = sigmas[i + 1] / sigma_hat * (-h * eta).exp() * x + alpha_t * (-h_eta).expm1().neg() * denoised

            if h_2 is not None:
                # DPM-Solver++(3M) SDE
                r0 = h_1 / h
                r1 = h_2 / h
                d1_0 = (denoised - denoised_1) / r0
                d1_1 = (denoised_1 - denoised_2) / r1
                d1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                phi_3 = phi_2 / h_eta - 0.5
                x = x + (alpha_t * phi_2) * d1 - (alpha_t * phi_3) * d2
            elif h_1 is not None:
                # DPM-Solver++(2M) SDE
                r = h_1 / h
                d = (denoised - denoised_1) / r
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                x = x + (alpha_t * phi_2) * d

            if eta > 0 and s_noise > 0:
                x = x + noise_sampler(sigmas[i], sigmas[i + 1] * (gamma + 1)) * sigmas[i + 1] * (-2 * h * eta).expm1().neg().sqrt() * s_noise

        denoised_1, denoised_2 = denoised, denoised_1
        h_1, h_2 = h, h_1

    return x


@sampler_metadata(
    "DPM++ 3M DY (reForge)",
    aliases=["k_dpmpp_3m_dy_reforge"],
    options={"scheduler": "exponential", "discard_next_to_last_sigma": True},
    extra_params=("s_noise",),
)
@torch.no_grad()
def sample_dpmpp_3m_dy_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, s_noise=1.0, noise_sampler=None, s_dy_pow=-1.0):
    """`DPM++ 3M SDE DY` at `eta = 0`, which is how reForge defines it.

    Worth having separately: with the SDE term switched off, the churn is the only
    stochasticity left, which is a noticeably different image from either the plain 3M
    multistep or the SDE DY above.
    """

    return sample_dpmpp_3m_sde_dy_reforge(
        model,
        x,
        sigmas,
        extra_args=extra_args,
        callback=callback,
        disable=disable,
        eta=0.0,
        s_noise=s_noise,
        noise_sampler=noise_sampler,
        s_dy_pow=s_dy_pow,
    )
