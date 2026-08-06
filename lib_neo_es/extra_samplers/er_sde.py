# Extended Reverse-Time SDE solver, arXiv:2309.06169 (Cui et al.), reference
# implementation https://github.com/QinpengCui/ER-SDE-Solver.
#
# The solver body already ships with Forge Neo as `sample_er_sde`, registered as the
# "ER SDE" entry in the Sampling Method dropdown. What Neo does not expose is its
# `noise_scaler` argument, which is the whole point of the paper: every reverse-time SDE
# that shares the model's marginals is picked out by one free "noise scale function"
# h(lambda), and the built-in entry hardcodes the paper's tuned h. ComfyUI's
# `SamplerER_SDE` node exposes the choice; these two samplers are the members of the
# family that node can select and Neo's entry cannot reach.
#
# Imported from `k_diffusion.sampling`, never `modules_forge.packages.k_diffusion.sampling`
# - only the former carries Forge's `TorchHijack`, and `sample_er_sde` resolves
# `default_noise_sampler` from its own module globals. This sampler draws noise on every
# single step, so the unpatched copy would cost batch-size invariance outright
# (`knowledge_samplers.md` §6).

from k_diffusion.sampling import sample_er_sde

from lib_neo_es.utils import sampler_metadata


class ERSDEOptions:
    """``max_stage``, as entered in the extension's accordion.

    Neo has no per-sampler widgets, so this is the ``Script`` class-attribute pattern
    (``knowledge.md`` §4); ``scripts/extra_schedulers.py`` writes it in ``process``.

    Stage 1 is a plain exponential Euler step. Stages 2 and 3 add first- and
    second-order finite differences of the ``denoised`` history in lambda, i.e. the
    multistep correction terms - so this is a solver-order control, not a strength knob,
    and the useful range really is 1-3.
    """

    DEFAULT = 3
    max_stage: int = DEFAULT


def _noise_scale_fn(eta):
    """``h(lam) = lam ** (eta + 1)``, the noise scale function of the reverse-time family.

    It enters `sample_er_sde` in exactly two places: the step ratio
    ``r = h(lam_t) / h(lam_s)``, and the injected noise ``sqrt(lam_t**2 - lam_s**2 * r**2)``.

    At ``eta = 1`` this is the classical reverse-time SDE of Song et al., ``r = (lam_t /
    lam_s)**2``. At ``eta = 0`` it degenerates to the identity, ``r = lam_t / lam_s``, the
    noise term becomes ``sqrt(lam_t**2 - lam_t**2) == 0``, and what is left is the
    deterministic probability-flow ODE - which is why ``ER SDE (ODE)`` below is this same
    function with the exponent pinned.
    """

    exponent = float(eta) + 1.0
    return lambda lam: lam**exponent


@sampler_metadata("ER SDE (Reverse-time)", aliases=["k_er_sde_reverse_time"], options={"uses_ensd": True}, extra_params=("eta", "s_noise"))
def sample_er_sde_reverse_time(model, x, sigmas, extra_args=None, callback=None, disable=None, eta=1.0, s_noise=1.0, noise_sampler=None):
    """ER-SDE run as the classical reverse-time SDE rather than the paper's tuned scaler.

    ``eta`` is the exponent of the noise scale function, not an interpolation weight, and
    it is the one knob that moves the solver between the ODE and increasingly stochastic
    members of the family. Forge's Eta slider (*Settings > Sampler Parameters*) covers
    ``[0, 1]`` and defaults to 1.0, which is both the canonical setting and ComfyUI's.

    Against the built-in "ER SDE" entry, this injects markedly more noise per step: on a
    mid-schedule flow step (sigma 0.90 -> 0.78) the coefficient is ~1.7x the tuned
    scaler's. That is what the sampler is for, and it is also why ``s_noise`` bites here
    when it is unremarkable elsewhere - useful range is roughly 0.95-1.05, lower reading
    cleaner and higher grainier.

    ``eta == 0`` is folded onto the ODE path rather than left to cancel numerically, so it
    draws no noise at all and consumes no RNG - matching ComfyUI, and making the two
    samplers here bit-identical at that setting.
    """

    if eta <= 0.0:
        s_noise = 0.0

    return sample_er_sde(
        model,
        x,
        sigmas,
        extra_args=extra_args,
        callback=callback,
        disable=disable,
        s_noise=s_noise,
        noise_sampler=noise_sampler,
        noise_scaler=_noise_scale_fn(eta),
        max_stage=ERSDEOptions.max_stage,
    )


@sampler_metadata("ER SDE (ODE)", aliases=["k_er_sde_ode"])
def sample_er_sde_ode(model, x, sigmas, extra_args=None, callback=None, disable=None, noise_sampler=None):
    """The deterministic member of the same family: ``h(lam) = lam``, no noise injected.

    Worth its own dropdown entry rather than a note telling people to set Eta to zero.
    The Eta slider is global and shared with every ancestral sampler, so "the ODE one" is
    otherwise a setting you have to remember to put back.

    Not the same thing as the built-in "ER SDE" at ``s_noise = 0``: that would drop the
    noise term while leaving the tuned scaler in ``r``, which is a different (and not
    marginal-preserving) trajectory. Here the scaler itself is the ODE's.
    """

    return sample_er_sde(
        model,
        x,
        sigmas,
        extra_args=extra_args,
        callback=callback,
        disable=disable,
        s_noise=0.0,
        noise_sampler=noise_sampler,
        noise_scaler=_noise_scale_fn(0.0),
        max_stage=ERSDEOptions.max_stage,
    )
