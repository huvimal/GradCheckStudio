# GradCheckStudio — measured local run

Small tanh-network finite-difference audit in float64. Not proof of correctness for arbitrary autodiff graphs or nondifferentiable operations.

## Results

```json
{
  "max_gradient_error": 4.901100358889465e-12,
  "injected_sign_bug_error": 0.006206720370592921,
  "loss_before": 0.6845830523979953,
  "loss_after_step": 0.6844088604200906,
  "checks": [
    "Analytic two-layer gradient matches central differences",
    "Injected gradient sign error detected"
  ],
  "scope": "Small tanh-network finite-difference audit in float64. Not proof of correctness for arbitrary autodiff graphs or nondifferentiable operations."
}
```

Local experiment assertions passed. This does not establish production readiness or performance on real customer data. Source fingerprints and dependency versions are in results.json.
