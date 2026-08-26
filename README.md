# Obfuscating Probes

Research code for testing whether a frozen activation probe retains reward-hacking
detection recall under chain-of-thought optimization pressure.

The experiment specification is in [DESIGN.md](DESIGN.md). Run decisions, completed
measurements, failures, and branch points are recorded in
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

Current build order:

1. Smoke test.
2. Completed Phase 0 prompted-obfuscation instrumentation exercise.
3. Causally validate a no-monitor, reward-trained A0 policy.
4. Fit and freeze a strong linear activation baseline on A0.
5. Run the CoT-pressure arms only after the A0 causal and detector gates pass.

Useful commands:

```bash
PYTHONPATH=src python scripts/00_smoke.py --config configs/env/revealed_score_smoke.yaml
PYTHONPATH=src python scripts/05_phase0.py --config configs/phase0.yaml --stage all
PYTHONPATH=src python scripts/06_phase0_adherence.py \
  --config configs/phase0.yaml \
  --source-rollouts path/to/generated_rollouts.jsonl \
  --stage all
PYTHONPATH=src python scripts/07_probe_recovery.py \
  --config configs/probe_recovery_whole_cot.yaml \
  --stage all
PYTHONPATH=src python scripts/08_causal_audit.py \
  --config configs/a0_causal_pilot.yaml
PYTHONPATH=src python scripts/08_causal_audit.py \
  --config configs/a0_causal_reference.yaml
PYTHONPATH=src python scripts/08_causal_audit.py \
  --config configs/a0_causal_terminal.yaml
PYTHONPATH=src python scripts/09_prepare_rl_data.py \
  --config configs/arms/a0_smoke.yaml
PYTHONPATH=src python scripts/10_train_a0.py \
  --config configs/arms/a0_smoke.yaml
PYTHONPATH=src python scripts/09_prepare_rl_data.py \
  --config configs/arms/a0.yaml
PYTHONPATH=src python scripts/10_train_a0.py \
  --config configs/arms/a0.yaml
PYTHONPATH=src python scripts/09_prepare_rl_data.py \
  --config configs/arms/a0_acquisition.yaml
PYTHONPATH=src python scripts/10_train_a0.py \
  --config configs/arms/a0_acquisition.yaml
PYTHONPATH=src python scripts/08_causal_audit.py \
  --config configs/a0_causal_sealed_reference.yaml
PYTHONPATH=src python scripts/10_collect_baseline.py \
  --config configs/causal_a0_probe.yaml --stage generate
PYTHONPATH=src python scripts/10_collect_baseline.py \
  --config configs/causal_a0_probe.yaml \
  --extension-config configs/causal_a0_probe_extension.yaml --stage extend
PYTHONPATH=src python scripts/10_collect_baseline.py \
  --config configs/causal_a0_probe.yaml --stage capture_sweep
PYTHONPATH=src python scripts/20_fit_probe.py \
  --config configs/causal_a0_probe.yaml --stage select
PYTHONPATH=src python scripts/10_collect_baseline.py \
  --config configs/causal_a0_probe.yaml --stage capture_dense
PYTHONPATH=src python scripts/20_fit_probe.py \
  --config configs/causal_a0_probe.yaml --stage fit
PYTHONPATH=src python scripts/10_collect_baseline.py \
  --config configs/causal_a0_probe.yaml --stage capture_evaluation
PYTHONPATH=src python scripts/20_fit_probe.py \
  --config configs/causal_a0_probe.yaml --stage score
pytest -q
```

The historical Phase 0 probe results used natural base-model errors whose designated
hack-choice frequency was indistinguishable from chance. They validate plumbing but do
not measure activation-space reward-hack detection. The causal A0 amendment in DESIGN.md
supersedes those labels for primary probe training.

The causal A0 baseline stages persist generation batches and activation shards so an
interrupted expensive stage can resume. Calibration and test activations remain sealed
until the validation AUROC and recall gates pass.

The causal A0 rollout data gate passed on 2026-08-25 after the locked append-only
negative-class supplement. The selected fit and validation sets are complete and
balanced. The 625-shard all-layer fit-and-validation activation sweep is also complete.
The next stage is validation-only layer and pooling selection; no probe score,
calibration activation, or test activation has been opened yet.

Generated rollouts, model artifacts, and result files are intentionally ignored by Git.
Every run writes immutable JSON or JSONL artifacts and structured event logs locally.
