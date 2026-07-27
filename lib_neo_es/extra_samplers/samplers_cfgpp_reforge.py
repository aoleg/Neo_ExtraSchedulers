"""
reForge's broken CFG++ samplers.

A separate axis from the DY family in `samplers_dy_reforge.py`: nothing here churns. These
four are worth having because their CFG++ arithmetic is wrong in ways that are specific to
reForge and produce images no correct sampler will give you. Each defect is preserved and
named at its use site; the point of the port is the defect.

All four insert CFG++ by substituting

    x  ->  x + (denoised - uncond_denoised)

into an otherwise stock DPM-Solver++ body - that is, by folding the whole guidance delta
into the latent before propagating it - rather than by taking the derivative from the
uncond prediction the way `sample_euler_cfg_pp` and Neo's built-ins do. It is not a form
that appears in the CFG++ paper or in Comfy.

Because the substitution is not written in terms of `to_d`, there is no `cfgpp.step` to
route it through and no way to carry the signal coefficient term by term. Instead the whole
solver body runs in epsilon coordinates (`EpsCoords`), which is exactly equivalent on
epsilon models - bit-identical, the conversions short-circuit - and makes these correct on
flow-matching models, where reForge's originals are not.

The sub-step sigmas need care: a solver that invents a sigma mid-step (`sigma_fn(s)`) does
so in epsilon coordinates, and the model has to be called with the flow-coordinate sigma
and a latent scaled to match. `EpsCoords.sigma_from_eps` and `from_eps` handle that pair.

Noise samplers are called with flow-coordinate sigmas throughout, not epsilon ones. Those
arguments only select an interval on the Brownian tree - the magnitude is applied
explicitly by the caller - and the tree is built over the flow-coordinate schedule.
"""

import torch
from k_diffusion.sampling import default_noise_sampler, get_ancestral_step, to_d
from tqdm.auto import trange

from lib_neo_es.utils import EpsCoords, enable_cfgpp, get_predictor, sampler_metadata

#   reForge reads eta / s_noise / r from `modules/shared_options.py`, which does not exist
#   on Neo. Its shipped values are baked in as argument defaults instead:
#   eta 1.0, s_noise 1.0, r 0.5 (`shared_options.py:627-646`).


@sampler_metadata(
    "DPM++ 2S a CFG++ (reForge)",
    aliases=["k_dpmpp_2s_a_cfg_pp_reforge"],
    options={"uses_ensd": True, "second_order": True},
    extra_params=("eta", "s_noise"),
)
@torch.no_grad()
def sample_dpmpp_2s_ancestral_cfg_pp_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None):
    """Ancestral DPM-Solver++(2S) with reForge's shifted-basis CFG++.

    reForge defines this name twice - `sampling.py:616` and `:1712` - so the first
    definition, the one that takes eta and s_noise as arguments, is dead. This is the
    second, which is what actually runs there.
    """

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler

    coords = EpsCoords(get_predictor(model), sigmas)
    sigmas, se = coords.sigmas, coords.sigmas_eps
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()  # noqa: E731
    t_fn = lambda sigma: sigma.log().neg()  # noqa: E731

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        sigma_down, sigma_up = get_ancestral_step(se[i], se[i + 1], eta=eta)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})

        xe = coords.to_eps(x, sigmas[i])

        if sigma_down == 0:
            # Euler method. `d * sigma_down` is `d * 0`; reForge writes it out anyway.
            d = to_d(xe, se[i], cfgpp.uncond_denoised)
            xe = denoised + d * sigma_down
        else:
            # DPM-Solver++(2S), with `x` replaced by `x + (denoised - uncond)` throughout.
            t, t_next = t_fn(se[i]), t_fn(sigma_down)
            # reForge hardcodes 1/2 here, directly under a commented-out `torch.sinh` line
            # reading "works only on non-cfgpp, weird" - the ratio `Dyn` below uses.
            r = 1 / 2
            h = t_next - t
            s = t + r * h
            x_2 = (sigma_fn(s) / sigma_fn(t)) * (xe + (denoised - cfgpp.uncond_denoised)) - (-h * r).expm1() * denoised
            denoised_2 = _model_at_eps_sigma(model, coords, x_2, sigma_fn(s), s_in, extra_args)
            # Deliberately *not* hoisted: `denoised_2`'s model call has just overwritten
            # `cfgpp.uncond_denoised`, so this second occurrence of the same expression
            # uses the sub-step's uncond while the first used the step's. reForge writes
            # the expression out twice and gets that by accident; factoring it into a
            # variable would silently make the two consistent and change every image.
            xe = (sigma_fn(t_next) / sigma_fn(t)) * (xe + (denoised - cfgpp.uncond_denoised)) - (-h).expm1() * denoised_2

        # Noise addition, in epsilon coordinates like the rest of the step
        if se[i + 1] > 0:
            xe = xe + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up

        x = coords.from_eps(xe, sigmas[i + 1])

    return x


@sampler_metadata(
    "DPM++ 2S a CFG++ Dyn (reForge)",
    aliases=["k_dpmpp_2s_a_cfg_pp_dyn_reforge"],
    options={"uses_ensd": True, "second_order": True},
    extra_params=("eta", "s_noise"),
)
@torch.no_grad()
def sample_dpmpp_2s_ancestral_cfg_pp_dyn_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None):
    """`DPM++ 2S a CFG++ (reForge)` with reForge's hyperbolic-sine midpoint ratio.

    The only difference from the sampler above is `r`; see `_midpoint_ratio_dyn`.
    """

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler

    coords = EpsCoords(get_predictor(model), sigmas)
    sigmas, se = coords.sigmas, coords.sigmas_eps
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()  # noqa: E731
    t_fn = lambda sigma: sigma.log().neg()  # noqa: E731

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)
        sigma_down, sigma_up = get_ancestral_step(se[i], se[i + 1], eta=eta)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})

        xe = coords.to_eps(x, sigmas[i])

        if sigma_down == 0:
            d = to_d(xe, se[i], cfgpp.uncond_denoised)
            xe = denoised + d * sigma_down
        else:
            t, t_next = t_fn(se[i]), t_fn(sigma_down)
            r = _midpoint_ratio_dyn(t, t_next, sigma_up, eta)
            h = t_next - t
            s = t + r * h
            x_2 = (sigma_fn(s) / sigma_fn(t)) * (xe + (denoised - cfgpp.uncond_denoised)) - (-h * r).expm1() * denoised
            denoised_2 = _model_at_eps_sigma(model, coords, x_2, sigma_fn(s), s_in, extra_args)
            # not hoisted - see the note in the sampler above
            xe = (sigma_fn(t_next) / sigma_fn(t)) * (xe + (denoised - cfgpp.uncond_denoised)) - (-h).expm1() * denoised_2

        if se[i + 1] > 0:
            xe = xe + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * sigma_up

        x = coords.from_eps(xe, sigmas[i + 1])

    return x


@sampler_metadata(
    "DPM++ SDE CFG++ (reForge)",
    aliases=["k_dpmpp_sde_cfg_pp_reforge"],
    options={"scheduler": "karras", "second_order": True, "brownian_noise": True},
    extra_params=("eta", "s_noise", "r"),
)
@torch.no_grad()
def sample_dpmpp_sde_cfg_pp_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, r=0.5, noise_sampler=None):
    """DPM-Solver++ SDE with reForge's CFG++, which is the most damaged of the four.

    Two defects, both preserved:

    - `denoised_d = (1 - fac) * uncond + fac * uncond` is `uncond`. The two branches of the
      midpoint blend are the same term, so `fac` - and with it `r`, the entire second-order
      correction - cancels out of the final update. `r` still moves the sub-step, so it is
      not inert, but it no longer weights anything.
    - the final `to_d` is taken from the latent as it stood *before* the sub-step, at
      `sigmas[i]` rather than at the sub-step sigma, so the derivative and the point it is
      applied to disagree.

    What is left is closer to a first-order CFG++ step with an extra model evaluation
    folded in than to DPM-Solver++ SDE.
    """

    if len(sigmas) <= 1:
        return x

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler

    coords = EpsCoords(get_predictor(model), sigmas)
    sigmas, se = coords.sigmas, coords.sigmas_eps
    s_in = x.new_ones([x.shape[0]])
    sigma_fn = lambda t: t.neg().exp()  # noqa: E731
    t_fn = lambda sigma: sigma.log().neg()  # noqa: E731

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})

        xe = coords.to_eps(x, sigmas[i])

        if se[i + 1] == 0:
            # Euler method
            d = to_d(xe, se[i], cfgpp.uncond_denoised)
            xe = denoised + d * se[i + 1]
        else:
            # DPM-Solver++
            t, t_next = t_fn(se[i]), t_fn(se[i + 1])
            h = t_next - t
            s = t + h * r
            fac = 1 / (2 * r)

            # Step 1
            sd, su = get_ancestral_step(sigma_fn(t), sigma_fn(s), eta)
            s_ = t_fn(sd)
            x_2 = (sigma_fn(s_) / sigma_fn(t)) * xe - (t - s_).expm1() * denoised
            sigma_s = coords.sigma_from_eps(sigma_fn(s))
            x_2 = x_2 + noise_sampler(sigmas[i], sigma_s) * s_noise * su
            denoised_2 = _model_at_eps_sigma(model, coords, x_2, sigma_fn(s), s_in, extra_args)

            # Step 2
            sd, su = get_ancestral_step(sigma_fn(t), sigma_fn(t_next), eta)
            # `fac` cancels: both terms are the uncond prediction. reForge's line, kept.
            denoised_d = (1 - fac) * cfgpp.uncond_denoised + fac * cfgpp.uncond_denoised
            # `xe` here is the step's *input* latent at se[i], not the sub-step result
            xe = denoised_2 + to_d(xe, se[i], denoised_d) * sd
            xe = xe + noise_sampler(sigmas[i], sigmas[i + 1]) * s_noise * su

        x = coords.from_eps(xe, sigmas[i + 1])

    return x


@sampler_metadata(
    "DPM++ 3M SDE CFG++ (reForge)",
    aliases=["k_dpmpp_3m_sde_cfg_pp_reforge"],
    options={"scheduler": "exponential", "discard_next_to_last_sigma": True, "brownian_noise": True},
    extra_params=("eta", "s_noise"),
)
@torch.no_grad()
def sample_dpmpp_3m_sde_cfg_pp_reforge(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None):
    """DPM-Solver++(3M) SDE with reForge's shifted-basis CFG++ applied to one term only.

    The guidance delta is folded into the leading `exp(-h_eta) * x` term, while the `d1` /
    `d2` history correction below it is built from plain `denoised` and knows nothing about
    it. The multistep extrapolation is therefore mixing two different bases - the history
    is correcting a trajectory that is not the one being integrated.
    """

    if len(sigmas) <= 1:
        return x

    extra_args = {} if extra_args is None else extra_args
    extra_args, cfgpp = enable_cfgpp(model, extra_args)
    noise_sampler = default_noise_sampler(x) if noise_sampler is None else noise_sampler

    coords = EpsCoords(get_predictor(model), sigmas)
    sigmas, se = coords.sigmas, coords.sigmas_eps
    s_in = x.new_ones([x.shape[0]])

    denoised_1, denoised_2 = None, None
    h, h_1, h_2 = None, None, None

    for i in trange(len(sigmas) - 1, disable=disable):
        denoised = model(x, sigmas[i] * s_in, **extra_args)

        if callback is not None:
            callback({"x": x, "i": i, "sigma": sigmas[i], "sigma_hat": sigmas[i], "denoised": denoised})

        if se[i + 1] == 0:
            # Denoising step
            x = denoised
        else:
            xe = coords.to_eps(x, sigmas[i])

            t, s = -se[i].log(), -se[i + 1].log()
            h = s - t
            h_eta = h * (eta + 1)

            xe = torch.exp(-h_eta) * (xe + (denoised - cfgpp.uncond_denoised)) + (-h_eta).expm1().neg() * denoised

            if h_2 is not None:
                r0 = h_1 / h
                r1 = h_2 / h
                d1_0 = (denoised - denoised_1) / r0
                d1_1 = (denoised_1 - denoised_2) / r1
                d1 = d1_0 + (d1_0 - d1_1) * r0 / (r0 + r1)
                d2 = (d1_0 - d1_1) / (r0 + r1)
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                phi_3 = phi_2 / h_eta - 0.5
                xe = xe + phi_2 * d1 - phi_3 * d2
            elif h_1 is not None:
                r = h_1 / h
                d = (denoised - denoised_1) / r
                phi_2 = h_eta.neg().expm1() / h_eta + 1
                xe = xe + phi_2 * d

            if eta:
                xe = xe + noise_sampler(sigmas[i], sigmas[i + 1]) * se[i + 1] * (-2 * h * eta).expm1().neg().sqrt() * s_noise

            x = coords.from_eps(xe, sigmas[i + 1])

        denoised_1, denoised_2 = denoised, denoised_1
        h_1, h_2 = h, h_1

    return x


def _midpoint_ratio_dyn(t, t_next, sigma_up, eta):
    """
    reForge's `Dyn` midpoint ratio: `sinh(1 + (2 - eta) * (t_next - t) / (t - t_up))`.

    There is no derivation behind it. `sinh` is unbounded and its value here does not
    approach the `1 / 2` a midpoint method wants - at the default `eta = 1` it sits near
    `sinh(1) == 1.175`, which places the sub-step *past* `sigma_down` rather than between
    the endpoints, so the second model evaluation happens at a sigma the step never
    reaches. That overshoot is the character of the sampler.

    The `as_tensor` is a fix, not a transcription. `get_ancestral_step` short-circuits to a
    plain `0.` float at `eta == 0`, and reForge calls `.log()` on it unguarded - so its
    version raises `AttributeError` for the whole run at a setting the UI exposes. Taking
    the log of a real 0 instead gives `t_up == +inf`, the quotient `-0.0`, and `r` exactly
    `sinh(1)`, which is the continuous limit of what the expression does approaching
    `eta = 0` anyway. No image at `eta > 0` is affected.
    """
    t_up = torch.as_tensor(sigma_up, dtype=t.dtype, device=t.device).log().neg()
    return torch.sinh(1 + (2 - eta) * (t_next - t) / (t - t_up))


def _model_at_eps_sigma(model, coords, x_eps, sigma_eps, s_in, extra_args):
    """
    Evaluate the model at a sub-step sigma the solver invented in epsilon coordinates.

    On epsilon models this is just `model(x_eps, sigma_eps * s_in)`. On flow models both
    arguments have to come back across: the sigma through the inverse of
    `sigma -> sigma / alpha`, and the latent by the alpha at *that* sigma.
    """
    sigma = coords.sigma_from_eps(sigma_eps)
    return model(coords.from_eps(x_eps, sigma), sigma * s_in, **extra_args)
