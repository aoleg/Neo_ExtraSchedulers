import gradio as gr

from modules import scripts
from modules.processing import StableDiffusionProcessing

from lib_neo_es.extra_schedulers import CustomSigmas
from lib_neo_es.registration import add_extra_samplers, add_extra_schedulers

add_extra_schedulers()
add_extra_samplers()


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

        self.infotext_fields = [
            (custom_sigmas, "es_custom"),
        ]

        return [custom_sigmas]

    def process(self, p: StableDiffusionProcessing, custom_sigmas: str, **kwargs):
        schedulers = (p.scheduler, getattr(p, "hr_scheduler", None))

        if "custom" in schedulers:
            CustomSigmas.expression = custom_sigmas or CustomSigmas.DEFAULT
            p.extra_generation_params.update(dict(es_custom=CustomSigmas.expression))
