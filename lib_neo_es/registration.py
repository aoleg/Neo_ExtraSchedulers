from modules import sd_samplers, sd_samplers_kdiffusion, sd_schedulers
from modules.sd_samplers_common import SamplerData
from modules.sd_samplers_kdiffusion import KDiffusionSampler
from modules.shared import opts

from lib_neo_es.extra_samplers import __sampler_funcs__
from lib_neo_es.extra_schedulers import __scheduler_funcs__

PREFIX = "[Extra Schedulers]"


class ExtraSampler(KDiffusionSampler):
    """
    ``KDiffusionSampler`` looks up ``extra_params`` by function *name*, which never
    matches a sampler passed in as a callable; take them from the decorator instead.
    """

    def __init__(self, sd_model, sampler_func, options=None):
        super().__init__(sampler_func, sd_model, options)
        self.extra_params = list(getattr(sampler_func, "sampler_extra_params", []))


def _build_constructor(sampler_func, options):
    def constructor(model):
        return ExtraSampler(model, sampler_func, options)

    return constructor


def add_extra_samplers():
    added = 0
    skipped = []

    for func in __sampler_funcs__:
        # Forge Neo ships its own "Euler a CFG++" / "Euler CFG++" (modules_forge/forge_alter_samplers.py);
        # those handle flow-matching models as well, so leave them alone.
        if func.sampler_name in {s.name for s in sd_samplers.all_samplers}:
            skipped.append(func.sampler_name)
            continue

        sd_samplers.add_sampler(
            SamplerData(
                func.sampler_name,
                _build_constructor(func, func.sampler_options),
                func.sampler_aliases,
                func.sampler_options,
            )
        )
        added += 1

    if added:
        print(f"{PREFIX} added {added} new samplers")
    if skipped:
        print(f"{PREFIX} already provided by webUI, not replaced: {', '.join(skipped)}")


def add_extra_schedulers():
    hidden = set(getattr(opts, "hide_schedulers", None) or [])
    known = {s.name for s in sd_schedulers.all_schedulers}
    added = 0

    for func in __scheduler_funcs__:
        if func.scheduler_name in known:
            continue

        scheduler = sd_schedulers.Scheduler(
            func.scheduler_name,
            func.scheduler_label,
            func,
            need_inner_model=func.need_inner_model,
        )

        sd_schedulers.all_schedulers.append(scheduler)
        if scheduler.label not in hidden:
            sd_schedulers.schedulers.append(scheduler)
        added += 1

    if added:
        sd_schedulers.schedulers_map = {
            **{x.name: x for x in sd_schedulers.schedulers},
            **{x.label: x for x in sd_schedulers.schedulers},
        }
        # kept in sync with the table built at import time in sd_samplers_kdiffusion
        sd_samplers_kdiffusion.k_diffusion_scheduler = {x.name: x.function for x in sd_schedulers.schedulers}

        print(f"{PREFIX} added {added} new schedulers")
