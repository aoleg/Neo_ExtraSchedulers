"""
reForge's broken CFG++ samplers.

A separate axis from the DY family in `samplers_dy_reforge.py`: nothing here churns. These
two are worth having because their CFG++ arithmetic is wrong in ways that are specific to
reForge and produce images no correct sampler will give you. Each defect is preserved and
named at its use site; the point of the port is the defect.

`DPM++ 3M SDE CFG++` inserts CFG++ by substituting

    x  ->  x + (denoised - uncond_denoised)

into an otherwise stock DPM-Solver++ body - folding the whole guidance delta into the
latent before propagating it, rather than taking the derivative from the uncond prediction
the way `sample_euler_cfg_pp` and Neo's built-ins do. It is not a form that appears in the
CFG++ paper or in Comfy.

Because the substitution is not written in terms of `to_d`, there is no `cfgpp.step` to
route it through and no way to carry the signal coefficient term by term. Instead the whole
solver body runs in epsilon coordinates (`EpsCoords`), which is exactly equivalent on
epsilon models - bit-identical, the conversions short-circuit - and makes these correct on
flow-matching models, where reForge's originals are not.

reForge's two `sample_dpmpp_2s_ancestral_cfg_pp*` samplers were ported here too and have
been removed. They produced a flat grey frame with a faint imprint of the prompt on real
checkpoints, and they were not worth chasing: expanding their sub-step,

    x_2 = (s_s/s_i) * (x + denoised - uncond) - (-h*r).expm1() * denoised
        = (s_s/s_i) * x + denoised - (s_s/s_i) * uncond

the shifted basis and the `expm1` term recombine into *exactly* a correct CFG++ Euler step,
and the final line is correct CFG++ plus two small terms. So unlike the two below, there
was no interesting deviation in them to preserve - only a near-duplicate of a correct
DPM++ 2S ancestral CFG++ that happened to be broken. `git log` has them if that changes.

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


def _model_at_eps_sigma(model, coords, x_eps, sigma_eps, s_in, extra_args):
    """
    Evaluate the model at a sub-step sigma the solver invented in epsilon coordinates.

    On epsilon models this is just `model(x_eps, sigma_eps * s_in)`. On flow models both
    arguments have to come back across: the sigma through the inverse of
    `sigma -> sigma / alpha`, and the latent by the alpha at *that* sigma.
    """
    sigma = coords.sigma_from_eps(sigma_eps)
    return model(coords.from_eps(x_eps, sigma), sigma * s_in, **extra_args)
