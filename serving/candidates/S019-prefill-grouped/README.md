# S019: transient Marlin operands with Hopper grouped FC1

November 16 outcome: **reject the tested form**. One completed H200 process
passed its numerical probes but all six complete-FC1 cases regressed, with
2.3-6.7x parent latency. A Daytona connection error prevented completion of the
second process; no replicated result is claimed. Cleanup completed with zero
remaining sandboxes. See `decision.json` and `results/S019-run2/` for evidence.
No FC2 integration or official submission is warranted by this screen.

Parent: protected S007 (`1.0477x` official serving score). This candidate adds a
prepared FC1 primitive; the production model dispatcher is unchanged.

The primitive routes rows into aligned expert segments, decodes eight experts
at a time to Marlin's actual BF16 tensor-core operands, invokes the pinned SM90
grouped WGMMA kernel, and applies the stock BF16 global scale after accumulator
rounding. A 512 MiB weight scratch window is reused at the real W13 dimensions.
No checkpoint weights are changed or retained in a new persistent format.

`bench_prefill.py` times routing, decoding, schedules, GEMM and scaling together.
Its output is compact expert rows plus an inverse pair map; it does not claim
to replace FC2, SiLU or finalization. The next integration is conditional on this
complete FC1 portion beating the parent.

Before timing, require exact decoder bits, exact dense/sparse underflow controls,
and a predeclared FP32 forward-error envelope followed by the two BF16 roundings.
Captured real-K probes use K=4096, 32 experts in four scratch windows, top-2
routes, heterogeneous weights/scales and both output widths. The independent
route oracle checks unique compact rows, expert ownership and exact padding;
replays include empty first/last windows and changing routes/activations.
The decoder's K=16 permutation and metadata/offset-alignment guards also have
CPU tests. These checks do not replace the H200 numerical gates.
Bitwise differences are recorded separately and cannot establish full-model
correctness. Fresh-process replication uses seeds 1301 and 1302.

Initial screen: token counts 4096/8192/16384, token tile 128, output width 128/64.
No parameter search beyond these two declared schedules. A failed numerical
gate closes this form before timing. A complete-FC1 regression closes it before
building the remainder of the MoE path.

Execution is Daytona-only, explicitly requesting and verifying H200. Official
score delta is unmeasured; no OKC check or submission is authorized by this run.

Reproduce the experiment from the outer repository:

```text
.venv-serving/Scripts/python.exe -m serving.run_experiment S019-prefill-grouped --output serving/results/S019-runN.json
```

Use a new report name so previous evidence is never overwritten.
