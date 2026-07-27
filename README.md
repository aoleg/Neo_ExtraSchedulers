## Extra Schedulers extension for Stable Diffusion webUI ##
### built for [Forge Neo](https://github.com/Haoming02/sd-webui-forge-classic/tree/neo) ###
#### (webUI must have split sampler/scheduler selection) ####

>[!IMPORTANT]
>not for old Forge. For some related stuff in old Forge, see my old [OverrideScheduler extension](https://github.com/DenOfEquity/SchedRide).

### What do? ###
Adds six new schedulers to the dropdown list:
* cosine: follows a, you guessed it, cosine curve. Initial drop is relatively slow.
* cosine-exponential blend: starts cosine, ends up exponential (long tail).
* phi: (based on original by [Extraltodeus](https://github.com/Extraltodeus/sigmas_tools_and_the_golden_scheduler))
* Laplace: (credit Tiankai et al. (2024), via Comfy)
* Karras Dynamic: (via yoinked-h)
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
