from functools import partial

import torch

from backend.patcher.base import set_model_options_post_cfg_function
from k_diffusion.sampling import half_log_snr_to_sigma, offset_first_sigma_for_snr, sigma_to_half_log_snr, to_d


def signal_coefficient(predictor, sigma):
    """
    ``alpha_t``, the coefficient on the signal term at ``sigma``.

    Exactly 1 for epsilon / v-prediction models. For a flow-matching (``const``)
    predictor it is ``1 - sigma``. ``predictor`` must already be ``None`` for anything
    that is not ``const``.
    """
    if predictor is None:
        return 1.0
    # sigma == 0 is fully denoised, alpha == 1. Computing it would be 0 * exp(inf) = nan,
    # which is why the built-in short-circuits the final step instead.
    if float(sigma) <= 0.0:
        return 1.0
    return sigma * sigma_to_half_log_snr(sigma, predictor).exp()


class CFGPPCapture:
    """
    Captures the unconditional prediction of the most recent model call, and applies the
    CFG++ Euler update.

    Old Forge exposed the uncond as ``model.last_noise_uncond``; Forge Neo does not have
    that attribute, so the value is picked up through a ``sampler_post_cfg_function``
    instead - the same mechanism the built-in ``*_cfg_pp`` samplers use.

    ``alpha`` is the signal coefficient. For epsilon / v-prediction models it is exactly 1
    and the update reduces to the classic ``denoised + d * sigma_next``. For flow-matching
    predictors (``prediction_type == "const"``: Flux, SD3, Qwen-Image, Krea 2) it is
    ``1 - sigma`` and has to be carried explicitly, exactly as Neo's built-in
    ``sample_euler_ancestral_cfg_pp`` does. Without it a CFG++ sampler still runs on those
    models but the step is simply wrong.
    """

    def __init__(self, predictor=None):
        self.uncond_denoised = None
        self.predictor = predictor if getattr(predictor, "prediction_type", None) == "const" else None

    def __call__(self, args):
        self.uncond_denoised = args["uncond_denoised"]
        return args["denoised"]

    def alpha(self, sigma):
        return signal_coefficient(self.predictor, sigma)

    def noise(self, x, sigma):
        """The old ``last_noise_uncond``: the uncond prediction expressed as a derivative."""
        return to_d(x, sigma, self.alpha(sigma) * self.uncond_denoised)

    def step(self, x, sigma, sigma_next, denoised):
        """One CFG++ Euler step from ``sigma`` down to ``sigma_next``."""
        d = self.noise(x, sigma)
        return self.alpha(sigma_next) * denoised + sigma_next * d

    def ancestral_step(self, sigma, sigma_next, eta):
        """``get_ancestral_step`` in alpha-normalised space, as the built-in does it."""
        from k_diffusion.sampling import get_ancestral_step

        alpha_s, alpha_t = self.alpha(sigma), self.alpha(sigma_next)
        sigma_down, sigma_up = get_ancestral_step(sigma / alpha_s, sigma_next / alpha_t, eta=eta)
        return alpha_t * sigma_down, sigma_up, alpha_t


def get_predictor(model):
    """
    The model's noise predictor, or ``None`` outside a real webUI.

    Neo's own samplers reach for ``model.inner_model.predictor`` unguarded; the offline
    harness (``knowledge_samplers.md`` §9) drives the sampler functions with a fake
    denoiser that may not have one, and a missing predictor means "epsilon" everywhere.
    """
    return getattr(getattr(model, "inner_model", None), "predictor", None)


def half_log_snr_fn(predictor):
    """``sigma -> log(alpha_t / sigma_t)``, falling back to the epsilon form."""
    if predictor is None:
        return lambda sigma: sigma.log().neg()
    return partial(sigma_to_half_log_snr, model_sampling=predictor)


def snr_offset_sigmas(sigmas, predictor):
    """``offset_first_sigma_for_snr``, tolerating a predictor-less model. No-op on epsilon."""
    if predictor is None:
        return sigmas
    return offset_first_sigma_for_snr(sigmas, predictor)


def apply_churn(x, sigma, gamma, s_noise, generator, coords, *, add=True):
    """
    Re-noise ``x`` from ``sigma`` up to ``sigma * (gamma + 1)``; returns ``(x, sigma_hat)``.

    The classic formula — ``sigma_hat = sigma * (gamma + 1)`` and
    ``x ± eps * sqrt(sigma_hat**2 - sigma**2)`` — is the **epsilon-model** one. It assumes
    ``x = x0 + sigma * n``, where raising the noise level is a pure addition and the signal
    term is left alone.

    A flow-matching latent is ``x = (1 - sigma) * x0 + sigma * n``, and the formula is wrong
    there twice over. Sigma is the interpolation coordinate, confined to ``[0, 1)``, so
    multiplying it by 1.414 leaves the domain outright for every ``sigma > 0.707`` — most of
    a flow schedule. And even below that, raising sigma has to rescale the signal term too;
    adding noise alone produces a latent whose noise level says ``sigma_hat`` while its
    signal coefficient still says ``sigma``. That is not a point on any schedule the model
    was trained on, so it gets a garbage prediction, and the error compounds every step.

    Clamping ``sigma_hat`` into range does not rescue it — it pins the early schedule at
    "pure noise" and makes things worse. The fix is to churn in epsilon-equivalent
    coordinates and come back: inflate ``sigma / alpha``, add the noise there, map back
    through ``sigma_from_eps``. ``sigma_eps`` is unbounded above, so ``sigma_hat`` lands
    inside ``[0, 1)`` by construction with nothing to clamp, and on epsilon models every
    conversion is a no-op and this is bit-identical to the classic formula.

    ``add`` is the sign on the noise: the Koishi-Star originals and stock ``sample_euler``
    add it, reForge's DY family subtracts. Statistically identical, but the generator is
    deterministic, so it picks a different image.
    """
    if gamma <= 0:
        return x, sigma

    sigma_eps = coords.sigma_to_eps(sigma)
    sigma_eps_hat = sigma_eps * (gamma + 1)
    sigma_hat = coords.sigma_from_eps(sigma_eps_hat)

    noise = torch.randn(x.shape, generator=generator).to(x) * s_noise
    delta = noise * (sigma_eps_hat**2 - sigma_eps**2).clamp_min(0) ** 0.5
    x_eps = coords.to_eps(x, sigma) + (delta if add else -delta)
    return coords.from_eps(x_eps, sigma_hat), sigma_hat


class EpsCoords:
    """
    Maps a flow-matching latent into epsilon-model coordinates, and back.

    A solver written for an epsilon model assumes ``x = x0 + sigma * noise``. A
    flow-matching model gives ``x = alpha * x0 + sigma * noise`` with ``alpha = 1 - sigma``,
    but dividing through by alpha recovers the epsilon form exactly::

        x_eps     = x / alpha
        sigma_eps = sigma / alpha

    and the ``denoised`` / ``uncond_denoised`` predictions are ``x0`` estimates, unchanged
    by the transform. So an epsilon-form solver body can be run verbatim on
    ``(x_eps, sigmas_eps)`` and is then correct on both model families - which is what this
    is for. The samplers it serves are written in terms that have no ``to_d`` to route
    through ``CFGPPCapture.step``, so carrying alpha term by term is not available to them.

    Substituting this into Neo's ``sample_dpmpp_3m_sde`` reproduces its ``alpha_t``
    coefficients identically, term for term, which is the check that the transform is the
    same one the built-ins apply by hand.

    On epsilon models every conversion short-circuits and returns its argument untouched,
    so those results are bit-identical to the untransformed body.
    """

    def __init__(self, predictor, sigmas):
        self.predictor = predictor if getattr(predictor, "prediction_type", None) == "const" else None
        self.is_identity = self.predictor is None
        # sigma == 1 is alpha == 0, i.e. sigma_eps == inf. Every flow schedule starts there.
        self.sigmas = snr_offset_sigmas(sigmas, self.predictor)
        self.sigmas_eps = self.sigmas if self.is_identity else self.sigmas / self._alphas(self.sigmas)

    def _alphas(self, sigmas):
        alphas = torch.ones_like(sigmas)
        nonzero = sigmas > 0
        alphas[nonzero] = sigmas[nonzero] * sigma_to_half_log_snr(sigmas[nonzero], self.predictor).exp()
        return alphas

    def alpha(self, sigma):
        return signal_coefficient(self.predictor, sigma)

    def sigma_to_eps(self, sigma):
        return sigma if self.is_identity else sigma / self.alpha(sigma)

    def to_eps(self, x, sigma):
        return x if self.is_identity else x / self.alpha(sigma)

    def from_eps(self, x, sigma):
        return x if self.is_identity else x * self.alpha(sigma)

    def sigma_from_eps(self, sigma_eps):
        """``sigma_eps -> sigma``, for sub-step sigmas the solver invents mid-step."""
        if self.is_identity:
            return sigma_eps
        return half_log_snr_to_sigma(sigma_eps.log().neg(), self.predictor)


def enable_cfgpp(model, extra_args):
    """Install the capture hook into ``extra_args`` (in place, as the stock samplers do)."""
    predictor = get_predictor(model)
    capture = CFGPPCapture(predictor)
    model_options = extra_args.get("model_options", {}).copy()
    extra_args["model_options"] = set_model_options_post_cfg_function(model_options, capture, disable_cfg1_optimization=True)
    return extra_args, capture


def first_element(x):
    """
    First scalar of a latent, whatever its rank.

    Forge Neo hands 5D latents (B, C, T, H, W) to the sampler for Krea / Qwen-Image
    style models (T == 1 for a still image), so the old `x[0, 0, 0, 0]` indexing
    returns a whole row there instead of a scalar and `.item()` raises.
    """
    return x.reshape(-1)[0].item()


def churn_generator(x, s_churn, *, always=False):
    """Deterministic CPU generator for sigma churn, seeded off the initial latent.

    ``always`` is for the reForge-flavoured samplers, whose gamma has a floor of
    ``sqrt(2) - 1`` and so churns even at ``s_churn = 0`` - they need a generator
    regardless of the setting.
    """

    if s_churn <= 0.0 and not always:
        return None
    seed = (int(first_element(x)) * 1234567890) % 65536
    return torch.Generator(device="cpu").manual_seed(seed)


def spatial_resize(t, size=None, scale_factor=None, mode="nearest-exact"):
    """
    Resize the trailing two (spatial) dims and leave every leading dim alone.

    `F.interpolate` picks its spatial rank from the input rank, so it cannot be handed
    a 5D latent with a 2-tuple size, and a mask may be 4D or 5D depending on the model.
    Folding everything but H/W into the batch axis sidesteps both; nearest sampling is
    per-pixel, so the regrouping does not change any value.

    Pass `scale_factor` rather than a precomputed size when scaling up: for `nearest-exact`
    the two are different mappings whenever size != floor(input * factor) exactly.
    """
    h, w = t.shape[-2:]
    if size is not None:
        size = (int(size[0]), int(size[1]))
        if (h, w) == size:
            return t
    lead = t.shape[:-2]
    out = torch.nn.functional.interpolate(input=t.reshape(-1, 1, h, w), size=size, scale_factor=scale_factor, mode=mode)
    return out.reshape(*lead, *out.shape[-2:])


class _Rescaler:
    def __init__(self, model, x, mode, **extra_args):
        self.model = model
        self.x = x
        self.mode = mode
        self.extra_args = extra_args
        self.init_latent, self.mask, self.nmask = model.init_latent, model.mask, model.nmask

    def __enter__(self):
        # Neo builds mask/nmask already batched - (1, C, H, W) or (1, C, 1, H, W), see
        # processing.py:1871-1878 - so the classic `.unsqueeze(0)` / `.squeeze(0)` pair
        # from A1111 would add a rank interpolate cannot handle.
        size = self.x.shape[-2:]
        if self.init_latent is not None:
            self.model.init_latent = spatial_resize(self.init_latent, size=size, mode=self.mode)
        if self.mask is not None:
            self.model.mask = spatial_resize(self.mask, size=size, mode=self.mode)
        if self.nmask is not None:
            self.model.nmask = spatial_resize(self.nmask, size=size, mode=self.mode)

        return self

    def __exit__(self, type, value, traceback):
        del self.model.init_latent, self.model.mask, self.model.nmask
        self.model.init_latent, self.model.mask, self.model.nmask = self.init_latent, self.mask, self.nmask


@torch.no_grad()
def dy_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args):
    original_shape = x.shape
    h_dim, w_dim = x.ndim - 2, x.ndim - 1
    extra_row = x.shape[h_dim] % 2 == 1
    extra_col = x.shape[w_dim] % 2 == 1

    if extra_row:
        extra_row_content = x[..., -1:, :]
        x = x[..., :-1, :]
    if extra_col:
        extra_col_content = x[..., -1:]
        x = x[..., :-1]

    m, n = x.shape[h_dim] // 2, x.shape[w_dim] // 2

    # (*lead, m, n, 2, 2); `lead` is (B, C) on a 4D latent and (B, C, T) on a 5D one
    a_list = x.unfold(h_dim, 2, 2).unfold(w_dim, 2, 2).contiguous()
    lead = a_list.shape[:-4]
    c = a_list[..., 1, 1]

    with _Rescaler(model, c, "nearest-exact", **extra_args) as rescaler:
        denoised = model(c, sigma_hat * c.new_ones([c.shape[0]]), **rescaler.extra_args)
    c = cfgpp.step(c, sigma_hat, sigma_hat, denoised)

    a_list[..., 1, 1] = c
    ndim = len(lead)
    # (*lead, m, n, 2, 2) -> (*lead, m, 2, n, 2) -> (*lead, 2m, 2n)
    x = a_list.permute(*range(ndim), ndim, ndim + 2, ndim + 1, ndim + 3).reshape(*lead, 2 * m, 2 * n)

    if extra_row or extra_col:
        x_expanded = torch.zeros(original_shape, dtype=x.dtype, device=x.device)
        x_expanded[..., : 2 * m, : 2 * n] = x
        if extra_row:
            x_expanded[..., -1:, : 2 * n + 1] = extra_row_content
        if extra_col:
            x_expanded[..., : 2 * m, -1:] = extra_col_content
        if extra_row and extra_col:
            x_expanded[..., -1:, -1:] = extra_col_content[..., -1:, :]
        x = x_expanded

    return x


@torch.no_grad()
def smea_sampling_step_cfgpp(x, model, sigma_hat, cfgpp, **extra_args):
    m, n = x.shape[-2], x.shape[-1]
    x = spatial_resize(x, scale_factor=(1.25, 1.25), mode="nearest-exact")
    with _Rescaler(model, x, "nearest-exact", **extra_args) as rescaler:
        denoised = model(x, sigma_hat * x.new_ones([x.shape[0]]), **rescaler.extra_args)
    x = cfgpp.step(x, sigma_hat, sigma_hat, denoised)
    x = spatial_resize(x, size=(m, n), mode="nearest-exact")
    return x


def sampler_metadata(name: str, aliases=(), options=None, extra_params=()):
    """Attach the data needed to build a ``SamplerData`` entry to a sampler function."""

    def decorator(func):
        func.sampler_name = name
        func.sampler_aliases = list(aliases)
        func.sampler_options = dict(options or {})
        func.sampler_extra_params = list(extra_params)
        return func

    return decorator


def scheduler_metadata(name: str, label: str, need_inner_model: bool = False):
    """Attach the data needed to build a ``Scheduler`` entry to a scheduler function."""

    def decorator(func):
        func.scheduler_name = name
        func.scheduler_label = label
        func.need_inner_model = need_inner_model
        return func

    return decorator
