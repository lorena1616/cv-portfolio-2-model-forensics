# Task 3 - Diagnosis and verification

[Overview](../README.md) | [Task 2: experiments](../task-2/README.md)

## Diagnosis

The model uses scene context as well as the bird. This becomes a problem for
the Gull and Albatross: both are incorrectly called landbirds in the customer
images, but become waterbirds when the same bird pixels are placed on water.
Tern, Pelican and Warbler retain their class on every tested background.
The evidence therefore supports a background shortcut in some examples,
not a rule that the background always determines the prediction.

Colour changes suggest that the useful scene information goes beyond a
simple blue-colour cue. They do not isolate texture from shape, brightness
or other spatial properties. The model also gives near-certain probabilities
to the two wrong original predictions.

## Evidence

| Experiment | Finding | What it tells us |
| --- | --- | --- |
| Original predictions | 3/5 correct; both errors are waterbirds on land | Suggests a link between errors and scene context |
| Grad-CAM | Bird attribution is 2.2-2.9 times its area share | The model uses the bird; the maps alone do not explain the errors |
| Occlusion | Bird sensitivity is 1.9-3.5 times its area share | Supports the attribution finding, without relying on gradients |
| Bird removed | Outputs follow scene type in 5/5 | Scene information remains useful, but the Pelican reflection is a confound |
| Bird only | Gull and Albatross remain landbirds | These bird pixels on the chosen fill do not produce a waterbird decision |
| Blank controls | Both gray fills receive about 99.89% landbird confidence | A landbird output need not mean land was recognised |
| Background swaps | Gull and Albatross flip; background eta-squared is 20.8% | Changing the scene changes their decisions |
| Gradual blend | Gull and Albatross switch at 60% and 70% water | Their scores respond to progressive background changes |
| Colour controls | Water scenes retain higher waterbird scores after colour changes | Scene structure contributes beyond a simple colour cue |
| Random backgrounds | No class flips across 60 synthetic backgrounds per bird | Tested colours alone do not reproduce the water-scene effect |
| Evaluation shift | Simulated waterbird accuracy ranges from 50% to 100% as group weights change | Evaluation composition can hide weak groups |
| Preprocessing | Original predicted classes agree under three variants | The original errors are stable under these transforms |

Detailed results are in [Task 2](../task-2/README.md). The script also writes
an evidence summary to [summary.txt](summary.txt).

## Hypothesis verdicts

**H1: Background shortcut - supported, with limits.** Keeping the bird fixed
and changing the background flips the two customer errors. This is the
strongest evidence for a background effect. The other three birds resist
these changes, so the model also has useful bird features.

**H2: Misleading internal evaluation - plausible, not directly verified.**
Reweighting the measured composite group rates to 95% typical backgrounds
gives 97.5% waterbird accuracy, compared with 75% at 50% typical backgrounds.
This illustrates how a correlated evaluation set could conceal failures.
It does not establish how the original internal test set was constructed
or reproduce its exact 99% / 98% scores.

**H3: Bird appearance or domain shift alone - insufficient as the sole
explanation.** The same bird receives different predictions on different
backgrounds, so bird appearance alone cannot explain the swaps. Appearance
may still influence how much context matters. The gray-fill control also
means bird-only landbird predictions are not, on their own, proof that the
model learned the bird's class incorrectly.

## Why high internal accuracy could coexist with these failures

The checkpoint metadata identifies ERM training on Waterbirds. The dataset
has a strong training correlation between bird type and background, as
described by Sagawa et al. (2020). If an evaluation set has a similar
correlation, a model can perform well on the common combinations while
failing on waterbirds on land. Our simulation demonstrates this mechanism
using the measured composite rates. The brief supplies no group-level
internal results with which to verify it directly.

The customer examples have two waterbirds on land out of four waterbirds.
Applying their class-specific background proportions to the composite rates
gives an 80% overall estimate, whereas the original images achieve 60%.
That difference is a reminder that composites and original scenes are not
interchangeable test samples.

## Limits of the analysis

- Only five original scenes were available. All landbird results come from
  one Cape May Warbler, and there are only two water backgrounds.
- The 25 swaps, 330 blended inputs and 3,125 occlusions reuse those scenes.
  They are interventions, not additional independent subjects. ANOVA
  p-values are descriptive diagnostics; population confidence intervals
  for the composite accuracy rates are not justified.
- Background occupies about 86-91% of each image. Its larger total
  attribution share alone does not demonstrate a shortcut. Both attribution
  methods give greater weight per unit area to the bird.
- The Pelican reflection remains in its bird-removed scene and derived
  backgrounds. Inpainting, hard mask edges and blending may also introduce
  cues. Stable Tern and Pelican predictions do not rule out artifact effects
  on other birds.
- Plain gray and the bird-only fill colour give 99.8898% and 99.8888%
  landbird confidence, respectively. These inputs contain no scene or bird
  and have no bird-class ground truth; their outputs measure class preference.
- The random-background permutation tests concern the sampled synthetic
  background distribution for these fixed birds. They do not establish
  which cues matter across natural scenes.
- The internal evaluation data were unavailable. The full intervention
  analysis was not repeated for each preprocessing variant.

## Recommendation

Evaluate bird type and background jointly, and report worst-group accuracy
alongside aggregate scores. A later training intervention could balance the
groups or use background augmentation or Group DRO. This investigation did
not modify or retrain the supplied model.
