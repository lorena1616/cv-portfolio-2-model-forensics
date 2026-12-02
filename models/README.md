# Model provenance

The analysed model is provided by the lecturer and is not modified or
retrained in this assignment. It is not committed to the repository; place it
in the assignment folder next to `assignment1_model_forensics.py`.

| Property | Value |
| --- | --- |
| File | `waterbirds_erm_resnet18_biased.pt` |
| Size | 44,790,608 bytes |
| SHA-256 | `a0a1bc81e6dcaeb08dd9242720a205b6975fc7c95f5b94238f9096cbf0f6f4f8` |
| Architecture | ResNet-18, final layer `Linear(512, 2)` |
| Classes | 0 = landbird, 1 = waterbird |
| Normalisation | ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]` |
| Training (checkpoint metadata) | "ERM on Waterbirds training split", seed 42 |

Verify the file before running the analysis:

```powershell
Get-FileHash waterbirds_erm_resnet18_biased.pt -Algorithm SHA256
```
