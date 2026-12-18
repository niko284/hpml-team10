# Run data for the final comparison

The [dashboard](../dashboard/) links to each study. Run identifiers and counts overlap across these files.

| File | How to use it |
| --- | --- |
| [hardware.csv](hardware.csv) | Unified index of 212 hardware records. Includes pilots and validation. Use the [72 cloud](../matched/measurements.csv) and [24 Colab](../matched/a100/measurements.csv) measurements to select the matched comparison, since ten reused controls keep their original suite names. |
| [workload_check.csv](workload_check.csv) and [running.csv](running.csv) | Join on device, policy and repeat. Order and input signatures cover all 96 matched replays. The A100 measurements file hashes the inner ZIP. The workload check hashes the summary JSON in that ZIP. |
| [matched16_sim.csv](matched16_sim.csv) | Forty predictions, including eight controls. The other 32 have corresponding hardware means. |
| [scaling.csv](scaling.csv) | Three seeds per combination of series, trace, agent limit, KV capacity, device and policy. The reference is cost. The workload column is a hash of replay inputs. |
| [profiles.csv](profiles.csv) | Five device profiles, three workloads, nine policies and three seeds. The reference is paper_ttl. |
| [capacity.csv](capacity.csv) | Three policies at two A100 budgets. The 27 full-budget rows reproduce matched values in profiles.csv. |
| [repository_inventory.csv](repository_inventory.csv) | 3,754 summary files, including backups, failed requests, calibration, harness tests, Colab exports and records from both repos. These are file counts, not unique timed trials. |
| [simulation_inventory.csv](simulation_inventory.csv) | Summaries of the three comparison studies and diagnostic runs, indexed by digest. The matched 16K check and the [admission sensitivity experiment](sensitivity.csv) are separate. |

Source snapshots include hpml-team10 at [8d5221e](https://github.com/niko284/hpml-team10/tree/8d5221e44f5656616fc7351ae5b0e219434c100f), continuum_gpu at [974dfa4](https://github.com/Edwardzzz-c/continuum_gpu/tree/974dfa40f77d628429aac1c2244898c2ec7ded32) and the [Zoe branch](https://github.com/Edwardzzz-c/continuum_gpu/tree/355c574d95f8cbddd5217c41628b559f5d2c24ca). Local campaigns also contributed evidence. Some source paths identify files inside private Colab archives or worker directories. Raw conversations, session records and model weights are excluded.
