import gradio as gr

from modules import scripts
from modules.processing import StableDiffusionProcessing

from lib_neo_es.extra_samplers.er_sde import ERSDEOptions, sample_er_sde_ode, sample_er_sde_reverse_time
from lib_neo_es.extra_schedulers import CustomSigmas, Krea2Reference, krea2_reference_scheduler
from lib_neo_es.registration import add_extra_samplers, add_extra_schedulers

add_extra_schedulers()
add_extra_samplers()

# taken off the functions rather than written out, so a rename cannot silently orphan the widget
ER_SDE_SAMPLERS = {sample_er_sde_reverse_time.sampler_name, sample_er_sde_ode.sampler_name}
# p.scheduler holds whichever of the two the UI or infotext handed over
KREA2_SCHEDULERS = {krea2_reference_scheduler.scheduler_name, krea2_reference_scheduler.scheduler_label}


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

        self.infotext_fields = [
            (custom_sigmas, "es_custom"),
            (er_sde_max_stage, "es_er_sde_max_stage"),
        ]

        return [custom_sigmas, er_sde_max_stage]

    def process(self, p: StableDiffusionProcessing, custom_sigmas: str, er_sde_max_stage: int, **kwargs):
        schedulers = (p.scheduler, getattr(p, "hr_scheduler", None))

        if "custom" in schedulers:
            CustomSigmas.expression = custom_sigmas or CustomSigmas.DEFAULT
            p.extra_generation_params.update(dict(es_custom=CustomSigmas.expression))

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
