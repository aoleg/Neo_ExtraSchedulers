import gradio as gr

from modules import scripts
from modules.processing import StableDiffusionProcessing

from lib_neo_es.extra_samplers.er_sde import ERSDEOptions, sample_er_sde_ode, sample_er_sde_reverse_time
from lib_neo_es.extra_schedulers import CustomSigmas, Krea2Reference, krea2_reference_scheduler
from lib_neo_es.power_shift import (
    PowerShift,
    SigmaPoints,
    power_shift_scheduler,
    sigma_curve_from_points_scheduler,
    sigma_curve_pchip_scheduler,
)
from lib_neo_es.registration import add_extra_samplers, add_extra_schedulers

add_extra_schedulers()
add_extra_samplers()

# taken off the functions rather than written out, so a rename cannot silently orphan the widget
ER_SDE_SAMPLERS = {sample_er_sde_reverse_time.sampler_name, sample_er_sde_ode.sampler_name}
# p.scheduler holds whichever of the two the UI or infotext handed over
KREA2_SCHEDULERS = {krea2_reference_scheduler.scheduler_name, krea2_reference_scheduler.scheduler_label}
POWER_SHIFT_SCHEDULERS = {power_shift_scheduler.scheduler_name, power_shift_scheduler.scheduler_label}
SIGMA_POINT_SCHEDULERS = {
    name
    for func in (sigma_curve_from_points_scheduler, sigma_curve_pchip_scheduler)
    for name in (func.scheduler_name, func.scheduler_label)
}


HELP = """\
Select **custom** as the *Schedule Type* to use the expression below. It is either

* a list of sigmas, `[1.0, 0.6, 0.25, 0.1, 0.0]`, log-linear interpolated to the number of
  sampling steps. A list starting with `1.0` and ending with `0.0` is scaled between
  sigma_min and sigma_max; any other list is used as is.
* or an expression evaluated once per sampling step, where
  * **m**: minimum sigma (*Settings*, usually ~0.03)
  * **M**: maximum sigma (*Settings*, usually ~14.6)
  * **n**: total steps &nbsp;&nbsp; **s**: this step &nbsp;&nbsp; **x**: `s / (n - 1)`
  * **phi**: `(1 + sqrt(5)) / 2` &nbsp;&nbsp; **pi**: `math.pi`
"""

ER_SDE_HELP = """\
Solver order for the two **ER SDE** samplers: 1 is exponential Euler, 2 and 3 add the
multistep correction terms. 3 is the default and is usually what you want.

*Eta* (**Settings** &rarr; *Sampler Parameters*) sets how stochastic **ER SDE
(Reverse-time)** is — 1.0 is the classical reverse-time SDE, 0 is the ODE. *Sigma noise*
is sensitive on this sampler; 0.95–1.05 is the useful range.
"""

POWER_SHIFT_HELP = """\
Curve of the **Power Shift** scheduler: `(1 - x**power)**power` over
`x = (step / steps)**midpoint shift`, as timesteps into the model's sigma table, so a flow
model's shift still applies. **Radiance Shift** is the fixed curve 2.4 / 0.98.
"""

SIGMA_POINTS_HELP = """\
Sigmas for **From Points** (linear) and **PCHIP** (monotone spline), interpolated to the
number of sampling steps; at as many steps as points the list is used as is. The values are
absolute and ignore the model, so they suit flow models (sigma 1 to 0).
"""


class ExtraScheduler(scripts.Script):
    sorting_priority = 99

    def title(self):
        return "Extra Schedulers"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        with gr.Accordion(label=self.title(), open=False):
            custom_sigmas = gr.Textbox(
                value=CustomSigmas.expression,
                label="custom function / list [n0, n1, n2, ...]",
                lines=1,
                max_lines=2,
            )
            gr.Markdown(HELP)

            er_sde_max_stage = gr.Slider(
                value=ERSDEOptions.DEFAULT,
                label="ER SDE max stage",
                minimum=1,
                maximum=3,
                step=1,
            )
            gr.Markdown(ER_SDE_HELP)

            with gr.Row():
                power_shift_power = gr.Slider(
                    value=PowerShift.DEFAULT_POWER,
                    label="Power Shift power",
                    minimum=0.0,
                    maximum=5.0,
                    step=0.001,
                )
                power_shift_midpoint = gr.Slider(
                    value=PowerShift.DEFAULT_MIDPOINT_SHIFT,
                    label="Power Shift midpoint shift",
                    minimum=0.0,
                    maximum=5.0,
                    step=0.001,
                )
            gr.Markdown(POWER_SHIFT_HELP)

            sigma_points = gr.Textbox(
                value=SigmaPoints.DEFAULT,
                label="From Points / PCHIP sigmas",
                lines=1,
                max_lines=2,
            )
            gr.Markdown(SIGMA_POINTS_HELP)

        self.infotext_fields = [
            (custom_sigmas, "es_custom"),
            (er_sde_max_stage, "es_er_sde_max_stage"),
            (power_shift_power, "es_power_shift_power"),
            (power_shift_midpoint, "es_power_shift_midpoint"),
            (sigma_points, "es_sigma_points"),
        ]

        return [custom_sigmas, er_sde_max_stage, power_shift_power, power_shift_midpoint, sigma_points]

    def process(
        self,
        p: StableDiffusionProcessing,
        custom_sigmas: str,
        er_sde_max_stage: int,
        power_shift_power: float,
        power_shift_midpoint: float,
        sigma_points: str,
        **kwargs,
    ):
        schedulers = (p.scheduler, getattr(p, "hr_scheduler", None))

        if "custom" in schedulers:
            CustomSigmas.expression = custom_sigmas or CustomSigmas.DEFAULT
            p.extra_generation_params.update(dict(es_custom=CustomSigmas.expression))

        if any(name in POWER_SHIFT_SCHEDULERS for name in schedulers):
            PowerShift.power = float(power_shift_power)
            PowerShift.midpoint_shift = float(power_shift_midpoint)
            if PowerShift.power != PowerShift.DEFAULT_POWER:
                p.extra_generation_params.update(dict(es_power_shift_power=PowerShift.power))
            if PowerShift.midpoint_shift != PowerShift.DEFAULT_MIDPOINT_SHIFT:
                p.extra_generation_params.update(dict(es_power_shift_midpoint=PowerShift.midpoint_shift))

        if any(name in SIGMA_POINT_SCHEDULERS for name in schedulers):
            SigmaPoints.points = SigmaPoints.parse(sigma_points)
            p.extra_generation_params.update(dict(es_sigma_points=", ".join(str(x) for x in SigmaPoints.points)))

        samplers = (p.sampler_name, getattr(p, "hr_sampler_name", None))

        if any(name in ER_SDE_SAMPLERS for name in samplers):
            ERSDEOptions.max_stage = int(er_sde_max_stage or ERSDEOptions.DEFAULT)
            if ERSDEOptions.max_stage != ERSDEOptions.DEFAULT:
                p.extra_generation_params.update(dict(es_er_sde_max_stage=ERSDEOptions.max_stage))

    def process_before_every_sampling(self, p: StableDiffusionProcessing, *args, **kwargs):
        """
        Record the latent size of the pass about to run for the Krea 2 Reference scheduler.

        Fires once per sampling pass, with ``x`` the latent that pass starts from: the noise of
        the first pass, the upscaled latent of the hires pass, the encoded image for img2img.
        ``get_sigmas`` runs a few lines later, so the scheduler sees the size of its own pass.
        """
        x = kwargs.get("x", None)
        if x is None:
            return

        Krea2Reference.tokens = Krea2Reference.tokens_of_latent(x.shape)

        is_hr = bool(getattr(p, "is_hr_pass", False))
        scheduler = (getattr(p, "hr_scheduler", None) if is_hr else p.scheduler) or ""
        if scheduler in KREA2_SCHEDULERS:
            key = "Krea2 hires mu" if is_hr else "Krea2 mu"
            p.extra_generation_params[key] = round(Krea2Reference.mu(), 4)
