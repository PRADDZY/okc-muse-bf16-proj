# S032: exact S018 plus BF16 finalization and FA3 scheduler reuse

Status: SOURCE ONLY. This exact composed artifact has no H200 or official result.
It is a fallback candidate for an improvement over S018, not a 2x claim.

Only two files differ from S018: the S023 small-batch BF16 finalization change
and the S027 actual-FA3-backend scheduler reuse change. Their source bytes are
identical to those separately tested candidates. All S018 source hashes and
flags are retained; no S025, S026, S029, S030 or S031 change is included.

The builder uses compose_foundations' strict parent-relative composition, proves
the relevant S007 and S018 input files are identical, and overlays only the two
declared files. Parent and constituent patch hashes, individual source hashes,
benchmark hashes and the pinned target-model config are stored in the manifest.

Run BOTH registered validation families against this exact artifact:

    python -m serving.run_experiment S032-ep-bf16-fa3-reuse --benchmark-family bf16_finalize --output serving/results/S032-bf16-run1.json
    python -m serving.run_experiment S032-ep-bf16-fa3-reuse --benchmark-family fa3_scheduler_integration --output serving/results/S032-fa3-run1.json

These commands allocate H200 and are documentation only; this builder does not
execute them. The runner reconstructs exact S018 as --stock-root. Existing
bench_bf16_finalize and bench_fa3_scheduler_integration stay byte-identical to
the validated harnesses. Their textual S007 labels are legacy labels: the
controller comparison_parent and benchmark source hashes identify S018, and
manifest benchmark_reference_identity proves those subsystem inputs are equal.

Each family requires two fresh processes, 30 alternating pairs and >=20 ms per
member. BF16 finalization retains its independent reference tolerance, exact
structural controls and whole-local-expert-stage timing. FA3 retains exact
outputs/LSE, metadata lifecycle checks and timing that includes real request
metadata and 62 attention calls. Retain unchanged and parent/parent controls.
Individual constituent gains do not prove a composed/full-serving gain.

No official check is warranted until the coordinator's correctness and
repeatable complete-stage gain gates are met. Official model quality and the
full ladder remain required; S018 and scored S007 are preserved.
