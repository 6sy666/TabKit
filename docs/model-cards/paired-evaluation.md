# Paired TabArena-Lite evaluation

This comparison covers six of 51 Lite splits, all repeat 0 and fold 0.
Both implementations used the same released checkpoints and the same TabArena
runner. Each fit used eight validation folds, followed by a full refit.
We checked task metadata, fold counts, CPU budgets, labels, row indices,
class order, finite predictions and array shapes for each pair. The reference
scores below come from local reruns. A subset cannot establish a Lite Elo score.

## Reference implementations

- [EXAONE-Tabular-1.5](exaone_tabular_1_5.md) uses the standard 32-member
  configuration in [TabArena #798](https://github.com/autogluon/tabarena/pull/798)
  with context retained for refit.
- [Xiaomi-TabLDM-2](tabldm_v2.md) uses the inductive settings proposed in
  [TabArena #813](https://github.com/autogluon/tabarena/pull/813).
  The reference uses the submitted adapter and the v2 SDK.

The benchmark driver registered these reference classes with TabArena's
`ConfigGenerator` and used TabKit's native adapter for the paired run.
The linked model cards specify the SDK and weight revisions.

## Prediction quality

Lower errors are better. OOF denotes the validation error from out-of-fold
predictions. The last column is the largest absolute difference between
individual test probabilities or regression predictions in target units.
Compare values within each row because metrics and target scales vary.

### EXAONE-Tabular-1.5

| OpenML task | Dataset | Error | Reference test | TabKit test | Reference OOF | TabKit OOF | Max prediction difference |
|---:|---|---|---:|---:|---:|---:|---:|
| 363621 | blood-transfusion-service-center | 1 − AUC | 0.257807018 | 0.257807018 | 0.238280553 | 0.238436664 | 0.00054145 |
| 363612 | airfoil_self_noise | RMSE | 0.783651880 | 0.783781688 | 1.025103754 | 1.025047592 | 0.013794 |
| 363614 | anneal | Log loss | 0.017749976 | 0.017748777 | 0.020968070 | 0.020962643 | 0.00032496 |
| 363626 | credit-g | 1 − AUC | 0.192905983 | 0.192735043 | 0.186791845 | 0.186748927 | 0.00067452 |
| 363625 | concrete_compressive_strength | RMSE | 3.587161752 | 3.587316911 | 3.991598232 | 3.991791809 | 0.020584 |
| 363685 | maternal_health_risk | Log loss | 0.336596161 | 0.336595625 | 0.406613410 | 0.406609893 | 0.00050604 |

### Xiaomi-TabLDM-2

| OpenML task | Dataset | Error | Reference test | TabKit test | Reference OOF | TabKit OOF | Max prediction difference |
|---:|---|---|---:|---:|---:|---:|---:|
| 363621 | blood-transfusion-service-center | 1 − AUC | 0.254912281 | 0.254912281 | 0.243978591 | 0.243978591 | 0 |
| 363612 | airfoil_self_noise | RMSE | 0.738522198 | 0.738522107 | 1.040933158 | 1.040933174 | 3.0518e-05 |
| 363614 | anneal | Log loss | 0.017662551 | 0.017662553 | 0.020283207 | 0.020283207 | 1.1921e-07 |
| 363626 | credit-g | 1 − AUC | 0.193717949 | 0.193717949 | 0.187988197 | 0.187988197 | 0 |
| 363625 | concrete_compressive_strength | RMSE | 3.566552066 | 3.566552231 | 3.997933809 | 3.997933679 | 7.6294e-06 |
| 363685 | maternal_health_risk | Log loss | 0.331556380 | 0.331556380 | 0.382782429 | 0.382782429 | 1.1921e-07 |

## Wall time

All times are seconds per 1,000 rows. Fit includes validation and refit.
Inference covers the held-out test rows. Each pair used the same visible CPU
count, two PyTorch threads and an NVIDIA A100 PCIe 40 GB with the PyTorch
allocator limited to 60% of device memory. Runs included benchmark warmup.
The GPUs were shared, physical devices could differ and compilation caches
were uncontrolled. Each cell reflects a single run. Treat these as diagnostic
measurements only. No RTX PRO 6000 timing was collected.

### EXAONE-Tabular-1.5 timings

| Dataset | CPUs | Reference fit | TabKit fit | Reference inference | TabKit inference |
|---|---:|---:|---:|---:|---:|
| blood-transfusion-service-center | 96 | 8.103 | 21.984 | 0.997 | 1.183 |
| airfoil_self_noise | 96 | 7.045 | 8.587 | 0.956 | 0.746 |
| anneal | 96 | 11.685 | 17.257 | 1.570 | 1.375 |
| credit-g | 8 | 11.653 | 14.913 | 1.201 | 1.230 |
| concrete_compressive_strength | 8 | 6.809 | 10.597 | 1.082 | 1.045 |
| maternal_health_risk | 8 | 5.995 | 10.311 | 0.916 | 1.086 |
| **Median** | | 7.574 | 12.755 | 1.039 | 1.135 |

### Xiaomi-TabLDM-2 timings

| Dataset | CPUs | Reference fit | TabKit fit | Reference inference | TabKit inference |
|---|---:|---:|---:|---:|---:|
| blood-transfusion-service-center | 96 | 72.130 | 37.196 | 3.605 | 3.307 |
| airfoil_self_noise | 96 | 48.754 | 18.609 | 1.857 | 1.753 |
| anneal | 96 | 191.561 | 131.834 | 42.797 | 9.284 |
| credit-g | 8 | 63.526 | 34.908 | 2.742 | 2.753 |
| concrete_compressive_strength | 8 | 52.440 | 28.879 | 2.792 | 2.387 |
| maternal_health_risk | 8 | 138.756 | 82.785 | 34.059 | 7.610 |
| **Median** | | 67.828 | 36.052 | 3.199 | 3.030 |

The largest EXAONE test score difference occurred on credit-g. EXAONE
also took longer to fit in these runs. Xiaomi matched both binary test AUCs.
The large Xiaomi inference time differences on the two multiclass datasets
warrant repeated measurements on an isolated device. These runs cover
498 to 1,002 training rows and do not assess long-context scaling.
