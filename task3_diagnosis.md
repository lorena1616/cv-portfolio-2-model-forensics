# Task 3 - Diagnosis and Verification

## Summary of evidence
| Method | Key result | Supports |
|---|---|---|
| Customer images | Prediction matches background type 5/5, bird type 3/5; both errors are waterbirds on land | H1 |
| Grad-CAM | Peak on the bird (ratio 2.2-2.9), but 62-81% of the energy on the background; same pattern for correct and wrong images | inconclusive |
| Occlusion sensitivity | Bird used more than chance (ratio 1.9-3.5), but 62-82% of the evidence on the background; agrees with Grad-CAM | H1 (partly) |
| Background only | No bird visible, still classified by background type 5/5 (P = 0.98-0.99 for water) | H1 |
| Bird only | Gull and Albatross alone -> landbird | H3 (partly) |
| 5x5 background swap | Gull and Albatross correct on water, wrong on land; background eta^2 = 20.8% | H1 |
| Dose-response | Gull / Albatross switch to "waterbird" at 60% / 70% water, bird unchanged | H1 |
| Evaluation-shift simulation | Waterbird accuracy 97.5% at 95% typical backgrounds, 75% on a balanced set, 50% on atypical backgrounds | H2 |
| Preprocessing check | Identical predictions under 3 preprocessing variants | robustness |

## Verdict on the hypotheses
- **H1 (background shortcut) - SUPPORTED, in a qualified form.** The
  background has a large causal effect on the output: it explains about 21%
  of the variance in the swap experiment, the model predicts a class for
  images that contain no bird, and changing only the background removes the
  customer errors. The model does **not** ignore the bird: for birds with
  strong class features (Tern, Pelican, Warbler) the bird dominates and the
  background barely changes the prediction.
- **H2 (misleading internal evaluation) - SUPPORTED by experiment.** Using
  the group accuracies measured on our composites, a test set with the
  training correlation (95% typical backgrounds) yields 97.5% waterbird and
  100% landbird accuracy, close to the reported 99% / 98%, while a balanced
  test set yields 75% for waterbirds. The internal test set itself was not
  provided, so its exact composition remains an assumption.
- **H3 (bird features / domain shift alone) - REJECTED as the sole cause,
  SUPPORTED as a contributing factor.** The Gull and the Albatross have weak
  "waterbird" features for this model (bird-only images -> landbird), but
  they are classified correctly as soon as water is present. Bird
  appearance determines **how much** the model needs the background.

## Final diagnosis
The model relies partly on a spurious correlation: "water background ->
waterbird, land background -> landbird". Bird features dominate for
typical-looking birds; for less typical birds (a gull in flight over
vegetation, an albatross on a rocky nest) the background overrides them.
The model is also overconfident: it reports P ~ 1.00 for its wrong
predictions.

## Why the internal evaluation showed 99% / 98%
- The model was trained with standard ERM on the Waterbirds training split,
  in which about 95% of the birds appear on their typical background
  (Sagawa et al., 2020). A partial background shortcut therefore reduces the
  training loss almost as well as learning the bird.
- Our evaluation-shift simulation shows the consequence: the same model
  reaches 97.5-100% per-class accuracy when the test data follow this
  correlation, because nearly all test birds then belong to the groups where
  the shortcut agrees with the bird. Average accuracy hides the failure on
  the rare atypical groups (waterbirds on land: 50%).
- In the customer's real-world images, birds appear on atypical backgrounds
  much more often (2 of 4 waterbirds), so the hidden failure becomes visible.
- The internal evaluation did not report per-group (worst-group) accuracy,
  which would have revealed the problem before deployment.

## Limitations
- Only five customer scenes. The experiments multiply them into 25 swap,
  330 dose-response and 3,125 occlusion inputs, but birds and backgrounds all
  come from the same five scenes; results describe these birds, not all
  birds.
- The 25 swap composites are not independent samples, so the ANOVA p-values
  are indicative only; the conclusions rest on effect sizes and on the
  consistent flips of the Gull and Albatross.
- The evaluation-shift simulation uses group accuracies from few composites
  (wide Wilson intervals, especially for landbirds) and assumes the internal
  test set followed the training correlation.
- Inpainting and blending leave visible artifacts; they do not drive the
  prediction on their own, since Tern and Pelican keep their class on all
  backgrounds.
- Predictions are identical under three preprocessing variants, so the
  unknown training preprocessing does not affect the conclusions.

## Recommendation (not part of this analysis - the model was not modified or retrained)
Evaluate per group (bird type x background) and report worst-group accuracy;
retrain with group-balanced data, background augmentation or Group DRO.