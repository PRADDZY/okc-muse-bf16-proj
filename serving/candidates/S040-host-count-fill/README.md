# S040: host-count metadata fill

Exact S034 parent plus one decode-registry change. When the existing invariant
CPU token count is available, compute the same bounded local count with the
existing CPU twin and fill the live graph buffer. Missing host counts retain
the original GPU subtract/clamp/copy; missing global counts retain local-copy
or no-write behavior. No output caching, sampling, precision, model or flags
change. This is only one small subset of upstream PR50032, whose full-bundle
GB300/DeepSeek result does not predict a Muse/H200 gain.

The harness invokes actual DFlashVerifyInput.prepare_for_verify,
ForwardBatch.init_new, DecodeCudaGraphRunner.load_batch twice and the actual
next-draft-input constructor. It captures a small consumer that reads live
metadata. Transformer compute, attention planning, scheduler and collectives
are excluded; the measured local preparation cycle is not a full verify cycle
or a serving score. All host work and real count H2D creation remain timed.
Two fresh processes and A/A controls are required. Any metadata mismatch,
fallback regression or missing trace reduction rejects this candidate. Source
tests alone establish neither runnable GPU status nor a performance gain.
