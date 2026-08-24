# Obfuscating Probes

Research code for testing whether a frozen activation probe retains reward-hacking
detection recall under chain-of-thought optimization pressure.

The experiment specification is in [DESIGN.md](DESIGN.md). Run decisions, completed
measurements, failures, and branch points are recorded in
[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md).

Current build order:

1. Smoke test.
2. Phase 0 prompted obfuscation and cue-injection controls.
3. RL only after Phase 0 produces a valid result and its gates pass.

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
pytest -q
```

Generated rollouts, model artifacts, and result files are intentionally ignored by Git.
Every run writes immutable JSON or JSONL artifacts and structured event logs locally.
