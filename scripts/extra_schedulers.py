import gradio as gr
from gradio.context import Context

from modules import script_callbacks, scripts, shared
from modules.processing import StableDiffusionProcessing

from lib_neo_es import adaptive_smooth
from lib_neo_es.adaptive_smooth import AdaptiveSmooth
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
ADAPTIVE_SMOOTH_SCHEDULERS = {adaptive_smooth.NAME, adaptive_smooth.LABEL}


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

ADAPTIVE_SMOOTH_HELP = """\
**Adaptive Smooth** runs the model's own schedule but stops it early, at the *tail*: the last
noise level the model is asked about. The steps below the tail are the ones that add pores,
freckles and grain. Smoothness 0 is the look of the official schedule, 0.5 the calibrated
default, 1 the most smoothing before the picture looks unfinished. The tail is the same setting
in the model's own sigmas, for the selected UI preset; a typed tail moves the slider to the
nearest step. Profiles: **Qwen Image 2.1** and **Ideogram 4.6**. Any other model runs as
**Simple**.
"""

TAIL_WITHOUT_PROFILE = "Tail (no profile: runs as Simple)"

SIGMA_POINTS_HELP = """\
Sigmas for **From Points** (linear) and **PCHIP** (monotone spline), interpolated to the
number of sampling steps; at as many steps as points the list is used as is. The values are
absolute and ignore the model, so they suit flow models (sigma 1 to 0).
"""


def _preset() -> str:
    return getattr(shared.opts, "forge_preset", None)


def _profile(preset):
    """
    The Adaptive Smooth profile for a UI preset. Forge Neo since its presets rewrite names a
    preset apart from its architecture ("Qwen-Image-2.1" is "qwen21", a user's copy too);
    before it the preset was the architecture.
    """
    try:
        from modules_forge import main_entry

        found = getattr(main_entry, "ALL_PRESETS", {}).get(preset)
    except Exception:
        found = None
    return adaptive_smooth.profile_of_preset(found.arch if found is not None else preset)


def _shown(tail: float) -> str:
    return f"{tail:.3f}"


def _typed(text):
    """The number in the tail box, or None when it is not one. A decimal comma is read as a point."""
    try:
        value = float(str(text).strip().replace(",", "."))
    except ValueError:
        return None
    return value if value == value and abs(value) != float("inf") else None


def _tail_state(preset, smoothness) -> dict:
    """The tail box for a UI preset and a slider position: the value, and which model it is for."""
    profile = _profile(preset)
    if profile is None:
        return dict(value="", label=TAIL_WITHOUT_PROFILE, interactive=False)
    return dict(value=_shown(adaptive_smooth.tail_of(profile, smoothness)), label=f"Tail ({profile.label})", interactive=True)


def _tail_box(preset, smoothness):
    return gr.update(**_tail_state(preset, smoothness))


def _smoothness_moved(smoothness):
    return _tail_box(_preset(), smoothness)


def _tail_typed(text, smoothness):
    """
    The slider moves to the step nearest the typed tail, and the box shows that step's tail. A
    tail out of range goes to the nearest end; anything that is not a number leaves the slider.
    """
    smoothness = adaptive_smooth.snap(smoothness)
    profile = _profile(_preset())
    tail = _typed(text)
    if profile is not None and tail is not None:
        # the box shows three decimals: leaving it untouched must not move the slider
        if _shown(adaptive_smooth.tail_of(profile, smoothness)) != _shown(tail):
            smoothness = adaptive_smooth.smoothness_of(profile, tail)
    return smoothness, _tail_box(_preset(), smoothness)


# is_img2img -> (smoothness slider, tail box) of that tab
_smooth_ui = {}


def _follow_ui_preset(component, **kwargs):
    """
    The tail boxes follow Forge Neo's UI Preset dropdown: on a change, and on page load. The
    dropdown is built after both tabs, so this is the first moment the three can be wired.
    """
    if kwargs.get("elem_id") != "forge_ui_preset" or not _smooth_ui:
        return
    # Gradio also builds a copy of the dropdown, outside any Blocks, for each session that
    # changes one of its properties; events can only be bound during the UI build
    if Context.root_block is None:
        return

    sliders = [_smooth_ui[tab][0] for tab in sorted(_smooth_ui)]
    boxes = [_smooth_ui[tab][1] for tab in sorted(_smooth_ui)]

    def refresh(preset, *smoothness):
        updates = [_tail_box(preset, value) for value in smoothness]
        return updates[0] if len(updates) == 1 else updates

    wiring = dict(fn=refresh, inputs=[component, *sliders], outputs=boxes, queue=False, show_progress=False)
    component.change(**wiring)
    Context.root_block.load(**wiring)


script_callbacks.on_after_component(_follow_ui_preset)


class ExtraScheduler(scripts.Script):
    sorting_priority = 99

    def title(self):
        return "Extra Schedulers"

    def show(self, is_img2img):
        return scripts.AlwaysVisible

    def ui(self, *args, **kwargs):
        is_img2img = bool(args[0]) if args else False

        with gr.Accordion(label=self.title(), open=False):
            with gr.Row():
                smoothness = gr.Slider(
                    value=AdaptiveSmooth.DEFAULT,
                    label="Adaptive Smooth smoothness",
                    minimum=0.0,
                    maximum=1.0,
                    step=adaptive_smooth.STEP,
                    scale=4,
                    elem_id=self.elem_id("es_smoothness"),
                )
                # a text box: Gradio's number box cannot tell when it loses the focus
                smooth_tail = gr.Textbox(
                    lines=1,
                    max_lines=1,
                    scale=1,
                    min_width=160,
                    elem_id=self.elem_id("es_smooth_tail"),
                    **_tail_state(_preset(), AdaptiveSmooth.DEFAULT),
                )
                # a view of the slider for the selected preset, not a setting of its own
                smooth_tail.do_not_save_to_config = True
            gr.Markdown(ADAPTIVE_SMOOTH_HELP)

            smoothness.change(_smoothness_moved, inputs=[smoothness], outputs=[smooth_tail], queue=False, show_progress=False)
            # Enter or leaving the box, not every keystroke; neither fires when the slider sets the box
            for event in (smooth_tail.submit, smooth_tail.blur):
                event(_tail_typed, inputs=[smooth_tail, smoothness], outputs=[smoothness, smooth_tail], queue=False, show_progress=False)
            _smooth_ui[is_img2img] = (smoothness, smooth_tail)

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
            (smoothness, "es_smoothness"),
        ]

        # new controls go last: API callers pass these by position
        return [custom_sigmas, er_sde_max_stage, power_shift_power, power_shift_midpoint, sigma_points, smoothness]

    def process(
        self,
        p: StableDiffusionProcessing,
        custom_sigmas: str,
        er_sde_max_stage: int,
        power_shift_power: float,
        power_shift_midpoint: float,
        sigma_points: str,
        smoothness: float = AdaptiveSmooth.DEFAULT,
        **kwargs,
    ):
        schedulers = (p.scheduler, getattr(p, "hr_scheduler", None))

        if any(name in ADAPTIVE_SMOOTH_SCHEDULERS for name in schedulers):
            AdaptiveSmooth.smoothness = adaptive_smooth.snap(smoothness)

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
        Record the latent size of the pass about to run for the Krea 2 Reference scheduler and
        Adaptive Smooth (whose Qwen Image 2.1 profile works out its shift from it), and what
        Adaptive Smooth does on the loaded model.

        Fires once per sampling pass, with ``x`` the latent that pass starts from: the noise of
        the first pass, the upscaled latent of the hires pass, the encoded image for img2img.
        ``get_sigmas`` runs a few lines later, so the scheduler sees the size of its own pass.
        """
        is_hr = bool(getattr(p, "is_hr_pass", False))
        scheduler = (getattr(p, "hr_scheduler", None) if is_hr else p.scheduler) or ""

        x = kwargs.get("x", None)
        if x is not None:
            Krea2Reference.tokens = Krea2Reference.tokens_of_latent(x.shape)
            AdaptiveSmooth.latent_size = (int(x.shape[-2]), int(x.shape[-1]))

        if scheduler in ADAPTIVE_SMOOTH_SCHEDULERS:
            # the model is loaded by now, so the infotext names the tail and profile that run
            p.extra_generation_params["es_smoothness"] = AdaptiveSmooth.smoothness
            p.extra_generation_params["es_smooth_tail"] = adaptive_smooth.describe(p.sd_model)

        if scheduler in KREA2_SCHEDULERS:
            key = "Krea2 hires mu" if is_hr else "Krea2 mu"
            p.extra_generation_params[key] = round(Krea2Reference.mu(), 4)
