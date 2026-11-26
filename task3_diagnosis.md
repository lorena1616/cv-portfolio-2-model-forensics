# Task 3 - Diagnosis and Verification

## Summary of evidence
| Method | Key result | Hypothesis |
|---|---|---|
| Customer images | Prediction matches background type 5/5, bird type 3/5; both errors = waterbird on land | H1 |
| Grad-CAM | Peak on the bird (ratio 2.2-2.9), but 62-81% of energy on background; same pattern for correct and wrong images | inconclusive |
| Background only | No bird visible, still classified by background type 5/5 (P = 0.98-0.99 for water) | H1 |
| Bird only | Gull and Albatross alone -> landbird | H3 (partly) |
| 5x5 background swap | Gull and Albatross correct on water, wrong on land; background eta^2 = 20.8%, p = 1.2e-6 | H1 |
| Dose-response | Gull/Albatross switch to "waterbird" at 60% / 70% water, bird unchanged | H1 |
| Preprocessing check | Identical predictions under 3 preprocessing variants | robustness |

## Verdict on the hypotheses
- H1 (background shortcut) - SUPPORTED. The background has a large,
  statistically significant causal effect on the output. Changing only
  the background removes the customer errors, and the model predicts a
  bird class for images that contain no bird.
- H2 (misleading internal evaluation) - SUPPORTED as the explanation for
  the accuracy gap (see below). It is consistent with all observations,
  but we could not verify it directly because the internal test set was
  not provided.
- H3 (bird features / domain shift alone) - REJECTED as the sole cause,
  PARTLY SUPPORTED as a contributing factor. The Gull and the Albatross
  have weak "waterbird" features for this model (flying pose, dark
  plumage on a nest), but they are classified correctly as soon as water
  is present. The model uses the bird when it is typical (Tern, Pelican,
  Warbler) and falls back on the background when it is not.

## Final diagnosis
The model learned a spurious correlation: "water background = waterbird,
land background = landbird". Bird features dominate for typical birds,
but for less typical birds the background decides. The model is also
overconfident: it reports P ~ 1.00 for its wrong predictions.

## Why the internal evaluation showed 99% / 98%
- The model was trained with standard ERM on the Waterbirds training
  split, in which about 95% of the birds appear on their "typical"
  background (Sagawa et al., 2020). A background shortcut therefore
  reduces the training loss almost as well as learning the bird.
- If the internal test data follow the same correlation, nearly all test
  images belong to the majority groups (waterbird on water, landbird on
  land), where the shortcut gives the right answer. Average per-class
  accuracy hides the errors on the rare minority groups.
- In the customer's real-world images, birds appear on atypical
  backgrounds much more often (gull over vegetation, albatross on a
  rocky nest), so the shortcut fails.
- The evaluation did not report per-group (worst-group) accuracy, which
  would have revealed the problem before deployment.

## Limitations
- Only five customer images; the experiments multiply them into 25
  background-swap and 330 dose-response composites, but birds and
  backgrounds come from the same five scenes.
- The 25 composites are not independent samples from a population, so the
  ANOVA p-values are indicative; the main evidence is the effect size
  (eta^2 = 20.8% for the background).
- Inpainting and blending leave visible artifacts; they do not drive the
  prediction on their own, since Tern and Pelican keep their class on all
  backgrounds.
- H2 could not be tested directly because the internal test set was not
  provided.
- Predictions are identical under three preprocessing variants, so the
  unknown training preprocessing does not affect the conclusions.

## Recommendation (not part of this analysis - the model was not modified or retrained)
Evaluate per group (bird type x background) and report worst-group
accuracy; retrain with group-balanced data, background augmentation or
Group DRO.