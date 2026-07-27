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

Adds six new samplers:
* Euler Dy CFG++ (based on Euler Dy by Koishi-Star)
* Euler SMEA Dy CFG++ (...)
* Euler Dy CFG++ (reForge) - see below
* Euler SMEA Dy CFG++ (reForge) - see below
* Refined Exponential Solver (credit: Katherine Crowson, Birch-san, Clybius)
* DPM++ 4M SDE (credit: Clybius)

#### The (reForge) variants

reForge computes the churn coefficient for these two samplers with `max`, not `min`:

```python
gamma = max(s_churn / (len(sigmas) - 1), 2**0.5 - 1)
```

With its shipped defaults (`s_churn = 0`, `s_dy_pow = -1`) that pins gamma at **0.4142 on
every step** instead of 0, so the latent is re-noised to `sigma * 1.414` each step and
denoised again. Almost certainly a min/max slip inherited from the original, but not a
small one: it is the defining character of those samplers, and it changes the image
substantially rather than subtly.

Because it is a genuinely different effect, it is offered as an extra pair of samplers
rather than as a correction to the two above:

| | churn at default settings | character |
|---|---|---|
| `Euler Dy CFG++` | none (`min`, gamma 0) | sharper, more fine detail |
| `Euler Dy CFG++ (reForge)` | gamma 0.4142 every step | softer, less detail, anneals artifacts away |

The re-noising is why the reForge variants tolerate aggressive UNet-scaling extensions -
RAUNet's scaling-block rewrite blotches under every sampler that does not churn, and is
clean under these. If you are chasing a reForge result, this is the pair that reproduces it.

Both variants keep this extension's `cfgpp.step`, which carries the signal coefficient, so
unlike reForge's originals they are also correct on flow-matching models. On epsilon
models (SD1.x, SDXL) the two expressions are identical.

`s_churn` still applies on top: it only raises gamma above the 0.4142 floor. The internal
`s_dy_pow` (default `-1.0`, which disables reForge's gamma decay) and `s_extra_steps`
(default `True`) are function arguments rather than UI settings, matching reForge's
shipped values.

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
