# A100 Codex results

The eight rows in measurements.csv each describe one hardware replay on a Colab NVIDIA A100-SXM4-40GB. All used Qwen3-4B, engine 3f1bb0be1, batch invariance off, a 32,768-token context limit and 27 concurrent agents. Each replay used 108 Codex sessions with recorded tool delays, 806 requests and a 211,168-token KV cache. Treat the eight measurements as a separate panel from the repeated 16-agent SWE-bench experiment. Positive reduction values mean faster completion. P90 uses the sorted session JCT at zero-based index 97, matching the replay client.

## Evidence

The five original records come from the verified a100_codex_rec entries in results/rerun_status.csv. The five source hashes cover their archived summary JSON files. They used automatic cache sizing. Their reported GPU, engine, trace hash, replay settings, token totals, cache size and aggregate counts agree with the comparison. We lack their raw per-turn logs for an independent reconstruction.

The three new runs are Current B, moving average and Distribution. The source hashes for them cover individual ZIP files inside codex/ in the private Drive export codex-20261216T034255Z-1-001.zip. The runner explicitly set 6,599 blocks of 32 tokens to reproduce the original capacity. All three used the A100 table with 257 decoder columns. Current B samples the running count at departure. The history-based predictors use a half-life of ten return observations. There was no preloaded tool history.

* Export SHA-256   8a7edc0a8ac4d9bcc50962662fe39503655240c2ca028371c019429310a15e68
* Trace content SHA-256   279f943109ef4c0aeaf41b1b0fd43187fcaa48f1f04a62b1d30a3864d80178f6
* New replay workload SHA-256   790b255d240af1c700723d34b435e7d0ec27f7722564b010c433fc9647959ea9
* Table SHA-256   3d29191e7a3214660b3769c0ee2b51523542ada10c2e55be752dbd4f89fe7c20
* Notebook input SHA-256   737aa0bd7cc3de69effe9932774dfc18e39cf08224f0c704de068ca1b6acdb92

All seven archives matched their checkpoint hashes. The baseline and repeated baseline agreed on six greedy token sequences. All three policy probes matched those sequences. For each timed replay, the logs confirm 108 complete sessions, 806 successful requests, 18,399,416 prompt tokens, 314,336 generated tokens, 698 policy decisions and equal pin and release counts. The audit recomputed mean JCT, P90 and prefix-hit fractions from raw logs and checked the scheduler configuration. The new runs account for 2,418 requests. Counting the five archival summaries gives 6,448 requests in this Codex panel.

Moving average and Distribution returned the same cached-token count for each matched request, despite 244 of the 698 recorded TTL decisions differing by more than one millisecond. Each recorded 58 preemptions. Current B averaged 368.62 seconds versus 374.66 for zero-decoder Continuum TTL, while its P90 was about two seconds higher. These are single-run observations. No across-repetition variability is available.
