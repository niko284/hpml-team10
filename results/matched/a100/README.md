# Matched SWE-bench extension on A100

[Measurements](measurements.csv) contains 24 new replays for the [matched experiment](../../../docs/MATCHED.md). Combine these rows with the original [72 measurements](../measurements.csv) for 96 distinct hardware runs. The original index and Colab reference checks remain unchanged. The older five A100 Codex runs belong to a separate experiment.

The Colab A100-SXM4-40GB ran Qwen3-4B with GPU batch invariance, full-input admission and vLLM fork 3f1bb0be1df12b821f086cd89e34bddd1382301a. Each policy has three repetitions of the same 48 sessions, 536 requests, 16 concurrent agents, 16,384 context limit and 50,912 KV tokens. The calibration used two disjoint 24-session sets, and Lazy Release used κ = 2 and 19,812.52 tokens/s. Every timed run finished with zero failed requests.

The source is the private Google Drive export swebench-20261216T015855Z-1-001.zip. SHA-256 is f3dfb40fcbc37bc2c60763e1861f40a7061f8b1bb6eb6092379e3fd6c525eec7. The summary paths refer to the individual ZIPs under swebench/ in this export. The sha256 field covers each inner ZIP. Workload digest is fd658370d364b529c2d6b308404cb7e15eaeb083164e7478155da9dd80998fdd. The archived client was based on 8d5221e with runner SHA-256 678d4b82b05eaf7572822984a402d896d14c0c7f73b70aeb08c33de4311c9b12.

All checkpoints passed the checksum check. Raw session JCT means, per-replay P90, token counts, hit rates, pin balance, token probes and workload digests were checked. Times are seconds, cache hit rate is a fraction and pressure is average live KV demand divided by capacity. Policy keys match the original 72 rows. The code continuum denotes fixed two-second TTL, cost denotes Continuum TTL and cost_release denotes Lazy Release.
