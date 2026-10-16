# E1: Oracle-State Response Learning

STATUS: completed

## Hypothesis

A compact model given the true pre-intervention teacher state and applied
perturbation predicts the propagated endpoint response better than a fitted
scalar, improves constraint satisfaction, and retains validity.

## Protocol

- Recreate the registered 20-epoch teacher from `docs/RESEARCH_PLAN.md`.
- Generate response-training pairs from all training centers with noise seed
  101 and development pairs from validation target rows 0–199 with seed 103.
- Train the registered two-channel response U-Net for 20 epochs and select the
  earliest checkpoint with minimum development response MSE.
- Fit the scalar baseline on the response-training pairs.
- Evaluate unguided, identity, scalar, learned, and oracle outputs on validation
  rows 200–999 using paired noise seeds 29, 31, and 37.
- Do not load either test archive.

## Fixed Configuration

```text
teacher: VelocityUNet(base_channels=32), seed=17
teacher epochs/batch/lr: 20 / 128 / 0.001
teacher steps: 50
intervention time/strength: 0.5 / 200
response model: two inputs, one output, base_channels=32
response epochs/batch/lr/seed: 20 / 128 / 0.001 / 41
development rows: validation[0:200]
evaluation rows: validation[200:1000]
evaluation seeds: 29, 31, 37
```

## Metrics and Baselines

Primary metrics are raw response MSE, constraint satisfaction rate, and valid
image rate. Supporting metrics are valid-image position error and disk geometry
measures from the independent evaluator. Report per-seed values and aggregate
mean plus standard deviation for every method.

Baselines are the unguided endpoint, identity correction, fitted scalar, and
oracle guided endpoint.

## Success Criteria

All conditions must hold on the registered evaluation aggregate:

1. learned response MSE is lower than fitted-scalar response MSE;
2. learned mean CSR is higher than fitted-scalar mean CSR;
3. learned valid-image rate is at least scalar valid-image rate minus 0.02.

If any condition fails, E1 fails and approximate-state work does not start.
Report the result without changing this specification.

## Compute and Outputs

The formal run uses one scheduled SCC GPU job within the ceiling in
`docs/RESEARCH_PLAN.md`. Local runs are smoke tests only. Checkpoints and full
reports remain ignored; a small committed summary will identify run IDs and
headline metrics after execution.
