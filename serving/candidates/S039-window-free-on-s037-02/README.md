# S039-window-free-on-s037-02

SOURCE ONLY / UNTESTED. Stage 02; production ratio 0.2,
target-host 128 decimal GB. Source-identical S034 ancestry
and every inherited file are verified; the only new source edit removes the Muse
override that forces out-of-window SWA freeing off. Explicit environment overrides
remain respected. No KV precision, attention scope, draft KV representation,
write-through policy, page size or model computation changes.

Run only stage08 first. Stage04 requires a qualified08 result; stage02 requires a
qualified04 result. Each stage has one measured attempt plus one explained bug
repair, not a parameter sweep. The ratio variants share source but are distinct
launch configurations and must never inherit another stage's timing result.

The standalone harness uses the real pinned CUDA pools, allocator, Python and
Rust trees, write-through backups and host loads. Local target-host budgets are
20/18/16 decimal GB with device bytes scaled1/8; draft sidecars are additional,
allocated through the production assembler. Window2048 and each KV row's native
bytes stay unchanged. Long-pressure scenarios have at most16 live requests;
the32-fork test uses short windows. This is a scaled pressure test, not evidence
that production32-request scheduling or eight-rank RAM fits. Exact allocation
and transfer counts are recorded; calculated capacity is not measured occupancy.

Two fresh processes, both trees, byte-exact lifecycle checks, complete slot
recovery and seven alternating A/B traces with A/A controls per scenario are
required. Any stale/live byte mismatch, allocation stall, host-load failure or
foreground recomputation increase blocks advancement. A stage-time improvement
must exceed A/A variation in both processes; retaining only more tokens is not a
speed result. Synthetic byte generation/checking is outside timing; transformer
recomputation, production scheduler, attention and collectives are not timed.
Full-model correctness, peak memory, TTFT and actual score require official checks.

Both production-chunk pressure scenarios use16384 tokens, matching S034's
resolved official startup. Each must show positive actually freed SWA tokens on
both tree cores. Merely invoking the callback cannot satisfy the mechanism gate.
The2048-and-smaller chunk traces are explicitly small-chunk controls.

No GPU allocation, benchmark or official submission is performed by this builder.

Implementation parent: measured S037-grouped-loading-residency (e3c19dcffdee69c332ade96ef520555620f261cb44c7ab3583ee4709a3462860). Stage08 compares directly with that exact S037; later stages compare with the preceding fixed cache stage. Cache budgets remain the conservative S034-derived synthetic-pressure model (reference full capacity1,087,974). They are not inferred S037 capacity or occupancy and do not establish actual S037 serving pressure.
