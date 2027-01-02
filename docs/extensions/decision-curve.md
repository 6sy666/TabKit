# Decision curve analysis

Use `decision_curve` to compare a binary probability rule with intervening on
everyone or on nobody across a range of probability cutoffs. It evaluates held-out
probabilities only; no model is fitted or modified.

```python
import numpy as np
from tabkit.decisions import decision_curve

y = np.array([0, 1, 1, 0, 1, 0])
p = np.array([0.1, 0.8, 0.6, 0.2, 0.9, 0.4])
curve = decision_curve(y, p, thresholds=(0.2, 0.5, 0.8), harm=1.0)
print(curve.net_benefit, curve.treat_all, curve.treat_none)
```

For a cutoff `t`, the rule treats rows with `probabilities >= t`. With a fixed
`harm` (the cost of a false positive relative to the benefit of a true positive),
`net_benefit = (TP - harm * FP) / n`, where `TP` and `FP` are counts on the
supplied rows and `n` is the row count. `treat_all` is the same expression for
treating every row, and `treat_none` is zero. Higher net benefit is better;
a curve below `treat_none` at a cutoff should not be used for intervention.

With `harm=None` (the default), the standard threshold-equivalent cost
`harm = t / (1 - t)` is used, so `thresholds` must lie strictly below 1. In that
mode `harm` varies with each cutoff and `treat_all` is an array aligned to
`thresholds`. When `thresholds` is omitted, the default grid is
`0.00, 0.05, ..., 0.95` for `harm=None` and `0.00, 0.05, ..., 1.00` for a fixed
`harm`. Explicitly passing `1.0` with `harm=None` still raises `ValueError`.
In both modes `DecisionCurve` exposes `thresholds`, `net_benefit`,
`treat_all`, `treat_none`, `true_positives`, `false_positives`, `interventions`,
`harm`, `sample_count`, `prevalence` and `positive_label` as aligned arrays or
scalars. `positive_label` defaults to `1` and must match one of exactly two
target classes.

The net benefit is an empirical comparison on the supplied rows, not a
causal estimate or a guarantee under a different prevalence or harm ratio.
Choose the cutoff and harm on separate labeled rows before evaluating on a
held-out test set.

## References

- [tabpfn-iml decision curve analysis](https://github.com/david-rundel/tabpfn_iml/blob/7bd39bc2e6b2f7a16602983c01086e962db45c37/tabpfniml/methods/dca.py#L152-L167)
  motivates the threshold-dependent net benefit and treat-all/treat-none baselines.
  TabKit also accepts a fixed harm-to-benefit ratio and returns the underlying
  intervention counts.

[All extensions](README.md)
