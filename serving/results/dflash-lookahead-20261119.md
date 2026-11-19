# DFlash2 selector and eight-row tree replay

November 19, 2026. The experiment tested whether changing only the speculative proposal policy could plausibly close the remaining gap from the recorded S037 score of **1.4286×** to **2×**. It used one Daytona H200 with 143,771 MiB, pinned SGLang `297e54fd105e974cdf401e5b4d20253a22c16f90`, BF16 Qwen3.8-27B `37561816e66b5b9153b1b64c10968c18c1e6f4a0`, and Inco AI's DFlash2 `015e795645c74b1a0eeef3b570031fb62e769bc5`.

## Measured verification rounds

| Comparisons | Prompts | Verified output tokens | Stock rounds | Lookahead rounds | S021 tree rounds | Hindsight oracle rounds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Target-only, stock DFlash2 and serial trace all match | 19 | 2,282 | 560 | 561 | 526 | 346 |
| Stock DFlash2 and serial trace match | 24 | 2,917 | 733 | 730 | 685 | 442 |

The fixture used short-context coding and multi-turn prompts, greedy generation with up to 128 output tokens, and serial execution with CUDA graphs and the radix cache disabled. The initial two-prompt smoke test passed. It needed 10 stock rounds, 10 lookahead rounds and eight oracle rounds. The first attempt at the full sample stopped on a target-only mismatch at prompt 6, after six successful cases. The continuation reused those 24 independent target-only completions and collected all 24 stock and serial DFlash2 comparisons. The two DFlash2 modes matched for every prompt. Independent target-only tokens diverged at zero-based prompt indices 6, 18, 19, 22 and 23. The compared decoding modes differed in verifier input width. The cause of the five divergences was unmeasured.

Every recorded stock proposal and live stock verification count was reproduced from the all-position traces, and the result was independently regenerated from the archive after download. The lookahead's prompt-resampled 95% intervals for proportional round savings were **−2.52% to +2.05%** on the three-way matches and **−1.52% to +2.23%** on all same-shape matches.

S021 used its best-first prefix selection with eight total verifier rows per request, one reserved for the anchor, and no suffix copy. The replay fell back to stock when fewer than 17 of the request's 128 allowed output tokens remained, as its guard requires. Forcing tree selection at every anchor lowered the counts to 523 and 681. The CPU reference was `serving/spec_tree_oracle.py` from the local S021 experiment. Its source hash appears in the [machine-readable result](dflash-lookahead-20261119.json).

## Decision

- Drop the tested lookahead chain. It used one additional round on the three-way matches and saved three rounds in the broader same-shape diagnostic. Both paired intervals include zero.
- Drop the tested S021 eight-row selection. Its 6.1% round reduction on the three-way matches is an ideal **1.065×** decode factor at identical round cost. The experiment measured no tree-attention, KV-commit, or graph overhead.
- The oracle saved **38.2%** of rounds on the three-way matches. At constant round cost, capturing every bit of that oracle gain would need decode to occupy **74.8%** of elapsed time to yield a 1.40× service speedup. It sees future target tokens and can choose shorter commits to reach better anchors. Its result measures remaining headroom in this fixture. Achieving it on Muse would require a new selection mechanism and new evidence.

The benchmark established neither full-ladder wall time nor transfer to 8×H200 Muse. The experiment consumed zero OKC checks and scored slots. The H200 sandbox was deleted after the trace was retrieved and verified. The local archive is `serving/private/dflash-lookahead-20261119/dflash-replay-evidence.tar.gz` with SHA-256 `5bfd705ea2ecfa183b5a071eed9692ce6bb91e6929591eb44364ba14fb608954`.
