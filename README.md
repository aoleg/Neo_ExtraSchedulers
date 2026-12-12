## Extra Schedulers extension for Stable Diffusion webUI ##
### built for [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) ###
#### (webUI must have split sampler/scheduler selection) ####

>[!IMPORTANT]
>not for old Forge. For some related stuff in old Forge, see my old [OverrideScheduler extension](https://github.com/DenOfEquity/SchedRide).

### What do? ###
Adds thirteen new schedulers to the dropdown list:
* cosine: follows a, you guessed it, cosine curve. Initial drop is relatively slow.
* cosine-exponential blend: starts cosine, ends up exponential (long tail).
* phi: (based on original by [Extraltodeus](https://github.com/Extraltodeus/sigmas_tools_and_the_golden_scheduler))
* Laplace: (credit Tiankai et al. (2024), via Comfy)
* Karras Dynamic: (via yoinked-h)
* Qwen Image 2.1 Turbo: the eight-step schedule shipped with the distilled model, verbatim. See below.
* Krea 2 Reference: the official Krea 2 sampler's schedule, with its shift derived from the image size. See below.
* Power Shift and Radiance Shift: a power curve over the model's own timesteps, adjustable in the accordion (Radiance Shift is a fixed preset). See below.
* From Points and PCHIP: a list of absolute sigmas interpolated to the step count, linearly or with a monotone spline. For flow models. See below.
* Adaptive Smooth: the loaded model's own schedule, stopped early for less skin texture and grain, with a smoothness slider in the accordion. For Qwen Image 2.1 and Ideogram 4.6. See below.
* custom: either a list of sigmas [1.0, 0.6, 0.25, 0.1, 0.0] or an expression that will be evaluated for each sampling step. A list will be log-linear interpolated to the number of sampling steps. A list starting with 1.0 and ending with 0.0 will be scaled between sigma_max and sigma_min. Otherwise list will be interpreted as is.
  * *m*: minimum sigma (adjustable in **Settings**, usually ~0.03)
  * *M*: maximum sigma (adjustable in **Settings**, usually ~14.6)
  * *n*: total steps
  * *s*: this step
  * *x*: step / (total steps - 1)
  * *phi*: (1 + sqrt(5)) / 2

The expression is entered in the **Extra Schedulers** accordion, below the usual generation settings.

Adds four new samplers:
* Euler Dy CFG++ (based on Euler Dy by Koishi-Star)
* Euler SMEA Dy CFG++ (...)
* Refined Exponential Solver (credit: Katherine Crowson, Birch-san, Clybius)
* DPM++ 4M SDE (credit: Clybius)

...and ten ported from [reForge](https://github.com/Panchovix/stable-diffusion-webui-reForge)
- see below. Eight of them churn:
* Euler Dy CFG++ (reForge)
* Euler SMEA Dy CFG++ (reForge)
* DPM++ 2M DY (reForge)
* DPM++ 2M DY CFG++ (reForge)
* Euler a DY CFG++ (reForge)
* DPM++ 2M SDE DY (reForge)
* DPM++ 3M SDE DY (reForge)
* DPM++ 3M DY (reForge)

...and two have broken CFG++ arithmetic instead:
* DPM++ SDE CFG++ (reForge)
* DPM++ 3M SDE CFG++ (reForge)

...and two members of the ER-SDE family that Forge Neo's own **ER SDE** entry cannot reach:
* ER SDE (Reverse-time)
* ER SDE (ODE)

### Qwen Image 2.1 Turbo ###

The distilled [Qwen Image 2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo) ships its own
eight-step schedule as `sample_sigmas` in `model_index.json`:

`1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0`

Its scheduler config has shift 1.0 and no dynamic shifting, so diffusers uses these numbers as
they are. Forge Neo's Qwen 2.1 engine instead applies a resolution-dependent shift to every
schedule that is derived from the model's sigma table (Normal, Simple, Uniform, Beta, Turbo,
FlowMatchEulerDiscrete, and so "Automatic"), which is the schedule for the base model, not the
Turbo. This scheduler bypasses that: it returns the list above, and Forge Neo passes a flow
model's sigma to the transformer unchanged, so the model sees exactly the official timesteps.

* **8 steps, CFG 1.0** is the schedule it was distilled for. The step count is yours to set.
* Any other step count is log-linearly interpolated from the list, the way *Align Your Steps*
  does it. That is a guess the model was not trained for, so treat it as experimental.
* Turn **Discard penultimate sigma** off (*Settings ▸ Sampler Parameters*). It requests one
  extra step and drops one, so the result is no longer the literal schedule.
* *Schedule min/max sigma* and *rho* are ignored; the list is absolute.
* Hires fix and img2img slice the list by denoising strength like any other schedule. The list
  itself is resolution-independent, as the official config is.
* The `custom` scheduler cannot reproduce it: the nine entries get re-interpolated onto 8 steps,
  and at 9 steps the trailing 0.0 is rescaled to sigma_min and costs an extra model call.
* Of the built-ins, *Linear Quadratic* lands closest, but it stalls near sigma 0.98 for four
  steps and is up to 0.08 high mid-schedule.

**Resolution matters.** The list was distilled at about one megapixel, and that is where it
earns its keep: in seed-matched tests at 1024x1024 it rendered the Spasskaya clock face and the
small background faces cleanly where *Linear Quadratic* smeared them. At 1280x1728 the order
flipped and *Linear Quadratic* gave the more coherent scene. Its four extra steps near sigma 0.98
act like the larger schedule shift the base model would apply at that size, which the fixed list
cannot do. So: this scheduler at native size, *Linear Quadratic* when pushing the resolution, or
try this scheduler at 10 to 12 steps there, since the interpolated list spends the extra steps at
the top of the schedule.

It runs on any flow-matching model (Krea 2, Flux, Z-Image), but there it is only a Turbo-shaped
curve, not a schedule those models were tuned for. On SDXL and SD1.5 it is meaningless.

### Krea 2 Reference ###

The schedule of the official [krea-ai/krea-2](https://github.com/krea-ai/krea-2) sampler
(`sampling.py`, `timesteps()`): an even grid of `steps + 1` points from 1 to 0, pushed through
the Flux time shift `exp(mu) / (exp(mu) + (1/t - 1))`, where `mu` is linear in the number of
image tokens, `(width/16) * (height/16)`:

| image | tokens | mu |
|---|---|---|
| 256x256 | 256 | 0.50 |
| 768x768 | 2304 | 0.72 |
| 1024x1024 | 4096 | 0.91 |
| 1280x1280 | 6400 | 1.15 |
| 2048x2048 | 16384 | 2.21 |

The line is not clamped above 1280x1280, exactly as upstream. Krea states the Raw model was
trained up to about 1k, so very large single-pass renders are outside what it was tuned for.

**Why Forge Neo cannot do this on its own.** Forge Neo sets Krea 2 up with a fixed `shift` of
1.15, in `mu` units, and the Krea engine does not enable the Shift slider, so every schedule that
reads the model's sigma table (Normal, Simple, Uniform, Beta, Turbo, "Automatic") is the
1280x1280 curve at every resolution. *FlowMatchEulerDiscrete* is further off: it takes the same
1.15 as a linear multiplier instead of a log shift, and ends on a sigma of 0.001. Forge Neo
passes a flow model's sigma to the transformer unchanged, so a scheduler that returns its own
sigmas, as this one does, bypasses the fixed shift completely. Measured at 1024x1024:

| schedule | sigma at mid-run | last sigma before 0 (28 / 52 steps) | max deviation from reference |
|---|---|---|---|
| Krea 2 Reference (mu 0.906) | 0.712 | 0.084 / 0.046 | 0 |
| Simple (mu 1.15) | 0.760 | 0.105 / 0.059 | 0.061 |
| FlowMatchEulerDiscrete | 0.52 | 0.001 / 0.001 | 0.20 to 0.21 |

* **Raw (base) is what this is for.** Krea's own README pins `mu = 1.15` for the Turbo
  checkpoint, so for Turbo the reference schedule *is* Forge Neo's *Simple*: at 1280x1280 the
  two are identical, and at every other size Simple is the pinned Turbo curve while this
  scheduler follows the resolution. On Turbo, treat it as an experiment, not a reference.
* **Step count** only sets the grid. Upstream `mu` does not depend on the number of steps (the
  built-in *Flux2* scheduler's does; this one is not that). 28 is the upstream default, 52 the
  README's Raw example.
* **Hires fix and img2img** recompute `mu` from the latent of the pass about to run, so the
  hires pass gets the shift for its own size, then slice by denoising strength as usual.
* Each image records the value used as **Krea2 mu** (and **Krea2 hires mu**) in its infotext.
  If it reads 0.9062 at a size other than 1024x1024, the size hook did not fire; please report.
* Turn **Discard penultimate sigma** off (*Settings ▸ Sampler Parameters*). It requests one
  extra step and drops one, which breaks the match with the reference.
* *Schedule min/max sigma* and *rho* are ignored; the curve is absolute, 1 to 0.
* Euler is the sampler upstream uses. Any other sampler runs on the same sigmas.

It runs on any flow-matching model, but the `mu` line is Krea 2's. On SDXL and SD1.5 it is
meaningless.

### Power Shift ###

Ported from [ComfyUI_PowerShiftScheduler](https://github.com/silveroxides/ComfyUI_PowerShiftScheduler) by silveroxides (MIT), which builds on Clybius's InverseSquared scheduler. The names match ComfyUI's (`power_shift`, `radiance_shift`, `sigma_curve_from_points`, `sigma_curve_pchip`), and each scheduler gives the same sigmas as the ComfyUI original.

* **Power Shift** takes `x = (step / steps) ** midpoint_shift` and uses `(1 - x ** power) ** power` as a position in the model's sigma table, as **Beta** does. A flow model's shift therefore still applies. **power** (default 2.0) and **midpoint shift** (default 1.0) are in the **Extra Schedulers** accordion and go to the infotext when they differ from the defaults.
* **Radiance Shift** is the same curve with power 2.4 and midpoint shift 0.98. It computes one extra step and drops the penultimate sigma itself, as ComfyUI's scheduler does, so with *Discard penultimate sigma* on a second one is dropped.
* At high step counts neighbouring steps can land on the same timestep. Like Beta, both then return fewer steps than asked for.
* **From Points** interpolates the list in the accordion linearly over its index to the step count. **PCHIP** uses a monotone cubic spline, which does not overshoot. At as many steps as there are points the list is used as is. The default is an 8-step turbo curve, `1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875`, then 0. A list with fewer than two values falls back to it. The list used goes to the infotext.
* From Points and PCHIP are absolute: the model and *Schedule min/max sigma* are ignored, so they are for flow models, where sigma runs from 1 to 0. Unlike **custom**, the list is not log-interpolated and not rescaled.

### Adaptive Smooth ###

Some flow models add more fine detail in their last steps than a smooth picture should have: pores, freckles, a film-grain-like speckle on skin. A sampler's last step returns the model's estimate of the picture at the last noise level it was asked about, the *tail*, so the tail decides how much of that detail there is. **Adaptive Smooth** runs the model's own schedule, but spreads the steps from sigma 1 down to a fixed tail instead of down to the schedule's own end, then goes to 0.

* It recognises the loaded model and uses that model's curve and tails. A model without a profile runs as **Simple**.
* **Adaptive Smooth smoothness** in the **Extra Schedulers** accordion goes from 0 to 1 in steps of 0.01: 0 is the look of the model's official schedule, 0.5 (the default) the calibrated setting, 1 the most smoothing before the picture starts to look unfinished.
* The **Tail** box next to it shows the same setting as the tail, in the model's own sigmas, for the selected UI preset. A tail typed there (Enter, or leaving the box) moves the slider to the nearest step; a tail out of range goes to the nearest end. On a UI preset without a profile the box is greyed out.
* The tail does not move with the step count, so more steps do not add more grain, as they do with Simple on Qwen Image 2.1.
* The infotext gets `es_smoothness`, and `es_smooth_tail` with what ran: the tail and the profile, or `Simple (no profile)`.

| Model | Curve | Tail at smoothness 0 / 0.5 / 1 | Recognised by |
| --- | --- | --- | --- |
| Qwen Image 2.1 | Simple on the official size-dependent shift, which the schedule works out itself | 0.075 / 0.21 / 0.30 | Forge Neo's Qwen Image 2.1 engine |
| Ideogram 4.6 dev | its own logit-normal schedule, **Ideogram 4.6** | 0.40 / 0.57 / 0.65 | the [forge-neo-ideogram](https://github.com/aoleg/forge-neo-ideogram) extension, 0.2.1 or later |

* The tails were measured on a few portrait prompts and seeds at 1280x1728 and 1024x1024. At 0.5 the fine skin texture is about a fifth lower than with the official schedule at its usual step count (32 for Qwen Image 2.1, 12 for Ideogram 4.6 dev). The composition stays that of the official schedule at the same step count on Qwen Image 2.1, and drifts a little on Ideogram 4.6 dev.
* Qwen Image 2.1: hair and fabric look unfinished from a tail of about 0.32 up, which is where the slider ends. Smoothness 0 at 32 steps is, to within rounding, Simple itself.
* Ideogram 4.6 dev: a tail anywhere below 0.40 looks like its official schedule, so smoothness 0 starts there. A faint regular weave appears from about 0.65.
* The tail is a fixed sigma, not a share of the schedule: with *Always discard next-to-last sigma* on, Forge removes the tail itself and the setting is lost. Keep it off.
* Qwen Image 2.1: the schedule takes its shift from the image size, as Qwen Image 2.1's own scheduler does (0.69 at 1024x1024, 0.95 at 1536x1536), and ignores the **Shift** slider. Since Forge Neo's presets rewrite the slider is used as given, and its Qwen-Image-2.1 preset sets 3.0, which leaves a dot grid in grass and fabric with any schedule. The shift used is in `es_smooth_tail`; Forge's own **Shift** entry in the infotext still shows the slider.
* The Qwen Image 2.1 profile was measured on the base model. The Turbo model is the same engine and gets the same profile, untested.
* With Ideogram 4 (not 4.6), or with a forge-neo-ideogram older than 0.2.1, the schedule runs as Simple.

### The ER SDE pair ###

Forge Neo already ships the solver from *Elucidating the Solution Space of Extended
Reverse-Time SDE for Diffusion Models* ([arXiv:2309.06169](https://arxiv.org/abs/2309.06169),
Cui et al.) as the **ER SDE** entry in the sampler dropdown. What it does not expose is the
argument the paper is actually about.

The result of that paper is that *every* reverse-time SDE sharing the model's marginals is
picked out by a single free function — a noise scale function `h(λ)` — so one solver body
covers a whole family. `h` enters in two places: the step ratio `r = h(λ_t) / h(λ_s)`, and
the noise injected each step, `sqrt(λ_t² − λ_s²·r²)`. Neo's entry hardcodes the paper's
empirically tuned `h`. These two samplers are the other members that ComfyUI's
`SamplerER_SDE` node can select and Neo's entry cannot:

| | `h(λ)` | |
|---|---|---|
| `ER SDE` (built in) | `λ·(e^(λ^0.3) + 10)` | the paper's tuned scaler |
| `ER SDE (Reverse-time)` | `λ^(eta+1)` | the classical reverse-time SDE at `eta = 1` |
| `ER SDE (ODE)` | `λ` | the noise term cancels; deterministic probability flow |

**Reverse-time** injects markedly more noise per step than the built-in — about **1.7×** on
a mid-schedule flow step (sigma 0.90 → 0.78). That is the point of it: more per-step
re-noising reads as grain and skin/material texture rather than the smoothed look the tuned
scaler gives, which is why it has a following on Krea 2 and Flux at low step counts.

Three controls, and only one of them is new:

* **Eta** (*Settings ▸ Sampler Parameters*, needs `--adv-samplers`) is the exponent, not a
  blend weight. 1.0 is the canonical setting and the default; 0 turns the sampler into the
  ODE. It goes to infotext automatically when it is not 1.0.
* **Sigma noise** (same place) scales the injected term directly. It is unusually sensitive
  here — **0.95 ~ 1.05** is the whole useful range, lower reading cleaner and higher
  grainier. Forge's slider stops at 1.1, which is convenient.
* **ER SDE max stage** in the **Extra Schedulers** accordion is the solver order: 1 is
  exponential Euler, 2 and 3 add the multistep correction terms. 3 is the default and is
  usually right. It is written to infotext when it is not 3.

`ER SDE (ODE)` is a separate entry rather than a note telling you to set Eta to zero,
because Eta is global and shared with every ancestral sampler. It is *not* the same as the
built-in at `s_noise = 0`: that drops the noise while keeping the tuned scaler in `r`, which
is a different trajectory and not a marginal-preserving one.

>[!NOTE]
>Reproducing a ComfyUI workflow needs more than the sampler. Krea 2 on Forge Neo is pinned
>at `mu = 1.15` (`krea.py` does not enable the Shift slider), so the same nominal Beta
>schedule at the same step count is not necessarily the same sigma curve as Comfy's.
>An `s_noise` value calibrated over there should be expected to need re-tuning here.

### The (reForge) variants ###

These are ports of samplers that are, one way or another, **wrong**. They are here because
being wrong is what makes them interesting: each one does something no correct sampler
will do for you, and the defects are preserved deliberately rather than fixed.

#### The churning eight

>[!IMPORTANT]
>**These eight are for SDXL / SD1.x.** They do not produce coherent images on
>flow-matching models (Flux, SD3, Qwen-Image, Krea 2) at any usable step count, and that
>is not a bug you can report - see below.

All eight re-noise the latent to `sigma * 1.414` at the start of every step and denoise it
again. That churn is the whole point of them: **softer, less fine detail, and artifacts get
annealed away** instead of being sharpened into the image. If you are chasing a reForge
result, these are the ones that reproduce it.

It is also why they tolerate aggressive UNet-scaling extensions, which is where they earn
their place. RAUNet's scaling-block rewrite blotches under every sampler that does not
churn, and is clean under these - the whole family has been checked against the RAUNet port
in both Simple and Advanced modes, and all eight are clean in both. **SDXL + RAUNet is the
combination these are worth reaching for.**

On flow-matching models they run, and the churn is mathematically correct there (see
*Differences from reForge*), but the results are not usable. Throwing away 41% of the
signal on every step and rebuilding it needs plenty of steps to recover from, and flow
models are typically run at few steps - more so with a Turbo LoRA. The two `CFG++
(reForge)` samplers below are the ones to use on those models; `DPM++ SDE CFG++ (reForge)`
in particular converges in about half the steps of Euler a on Krea 2 raw + Turbo LoRA,
where too *many* steps burn the image out.

reForge arrives at that churn two different ways, both of them by accident.

**The Euler pair** computes the churn coefficient with `max`, not `min`:

```python
gamma = max(s_churn / (len(sigmas) - 1), 2**0.5 - 1)
```

With its shipped defaults (`s_churn = 0`, `s_dy_pow = -1`) that pins gamma at 0.4142 on
every step instead of 0. Almost certainly a min/max slip inherited from the original, but
not a small one - it changes the image substantially rather than subtly, which is why it is
offered as an extra pair rather than as a correction:

| | churn at default settings | character |
|---|---|---|
| `Euler Dy CFG++` | none (`min`, gamma 0) | sharper, more fine detail |
| `Euler Dy CFG++ (reForge)` | gamma 0.4142 every step | softer, less detail, anneals artifacts away |

`s_churn` still applies on top for these two: it only raises gamma above the 0.4142 floor.

**The six DY samplers** get there more directly - they simply hardcode it:

```python
gamma = 2**0.5 - 1
if s_dy_pow >= 0:          # reForge ships s_dy_pow = -1.0, so this never runs
    gamma = gamma * (1.0 - (i / (len(sigmas) - 2)) ** s_dy_pow)
```

reForge calls this "dynamic thresholding" in every docstring. There is no thresholding in
any of them; `DY` is churn and nothing else. The solver underneath each one is stock, so
`DPM++ 3M SDE DY` is just `DPM++ 3M SDE` with the latent re-noised on every step.

Of the six, `DPM++ 2M DY (reForge)` is the only one with no CFG++ in it, so it is the only
one that does not want a low CFG scale. `DPM++ 3M DY (reForge)` is `DPM++ 3M SDE DY` at
`eta = 0`, where the churn is the only stochasticity left - a different image again.
`DPM++ 2M SDE DY (reForge)` exists in reForge's source but was never added to its sampler
list, so it has not been selectable there.

#### The broken two

These do not churn. They are interesting because of how they wire CFG++ in:

| | what is wrong with it |
|---|---|
| `DPM++ SDE CFG++` | `denoised_d = (1 - fac) * uncond + fac * uncond` is just `uncond`, so the entire second-order correction cancels out; and the final derivative is taken from the latent as it stood before the sub-step. Closer to a first-order step with a wasted model call than to DPM-Solver++ SDE. |
| `DPM++ 3M SDE CFG++` | CFG++ enters by substituting `x -> x + (denoised - uncond_denoised)` - folding the whole guidance delta into the latent rather than taking the derivative from the unconditional prediction - and only into the leading term. The multistep history correction below it is built from plain `denoised` and is extrapolating a trajectory that is not the one being integrated. |

Both want a low CFG scale. Unlike the churning eight, both work on flow-matching models as
well as SDXL, and both **converge in noticeably fewer steps than usual** there - so far
enough that overshooting burns the image out. On Krea 2 raw + Turbo LoRA at 0.5, where
Euler a / Beta needs 12 steps:

| | steps | note |
|---|---|---|
| `DPM++ SDE CFG++ (reForge)` | 6 | good quality; more steps burn out |
| `DPM++ 3M SDE CFG++ (reForge)` | 5 | narrow - 4 is undercooked, 6 is overburnt; may prefer a weaker Turbo LoRA or none |

Start low and work up rather than the other way around.

reForge's two `DPM++ 2S a CFG++` samplers were ported as well and then dropped: on real
checkpoints they render a flat grey frame with a faint imprint of the prompt. They were not
worth chasing, because their sub-step algebra collapses back to *exactly* a correct CFG++
Euler step and the rest differs from correct CFG++ only by small terms - so there was no
distinctive broken behaviour in them to keep, just a near-duplicate of a correct sampler
that happened not to work.

#### Differences from reForge

- The CFG++ samplers work on flow-matching models (Flux, SD3, Qwen-Image, Krea 2) as well
  as epsilon-prediction ones. The Euler ones carry the signal coefficient directly; the
  broken two are not written in a form that allows that, so they run in epsilon coordinates
  instead - which is exactly equivalent on epsilon models, checked against a literal
  transcription of reForge's code and bit-identical to it there.
- Churn runs in epsilon-equivalent coordinates. reForge's `sigma_hat = sigma * (gamma + 1)`
  with `x -= eps * sqrt(sigma_hat^2 - sigma^2)` assumes an epsilon latent, `x0 + sigma * n`,
  where raising the noise level is a pure addition. A flow-matching latent is
  `(1 - sigma) * x0 + sigma * n`: sigma is confined to `[0, 1)`, so multiplying it by 1.414
  leaves the domain for every `sigma > 0.707`, and raising it has to rescale the signal term
  as well. Churning `sigma / alpha` instead and mapping back fixes both at once - nothing to
  clamp, and the result is bit-identical to reForge on epsilon models. reForge never ran
  these on a flow model.

  This makes the churn *correct* on flow models, not *useful* on them: the eight still do
  not converge to a coherent image there at practical step counts. The fix is worth having
  because it means the samplers fail for a real reason rather than by handing the model an
  off-schedule latent, and because the same helper covers `s_churn` on the Euler samplers.
- The SDE DY variants use a plain seeded noise sampler rather than a Brownian tree. reForge
  builds its tree with `seed=None` - the seed key it looks for is not in the arguments any
  Forge-family webUI passes - so **reForge's SDE DY samplers do not reproduce from a seed**.
  These do, and they also give the same result at any batch size.
- reForge's `s_extra_steps` option is dropped from the six DY samplers. All of them read it;
  none of them use it.

The internal `s_dy_pow` (default `-1.0`, which disables reForge's gamma decay) is a function
argument rather than a UI setting, matching reForge's shipped value.

**Euler a CFG++** and **Euler CFG++** used to be part of this extension too. Forge Neo now ships both
itself, and its versions also work with flow-matching models, so the extension defers to them - it
prints a note at startup instead of registering duplicates.

>[!NOTE]
>The CFG++ samplers want a low CFG scale, roughly 1.0 ~ 2.0.

The CFG++ samplers carry the signal coefficient explicitly, so they work on flow-matching
models (Flux, SD3, Qwen-Image, Krea 2) as well as on epsilon-prediction ones. The Dy / SMEA Dy
sub-steps also handle the 5D `(B, C, T, H, W)` latents those models use.

### Why do? ###
Different results, sometimes better. I tend to use cosine-exponential blend most of the time.

### How do? ###
*(schedulers)* It's just a calculation of different number sequences travelling from sigma_max to sigma_min over the set number of sampling steps, guiding the denoising process. Infinite possibilities, but few sweet spots.

### Redo? ###
Yes, custom scheduler is saved to image infotext and *params.txt*.

### How install? ###
Go to the **Extensions** tab, then **Install from URL**, use the URL for this repository.

Then, go back to the **Installed** tab and hit **Apply and restart UI**.

### more? ###
Check the 'neg' branch instead.
