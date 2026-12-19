# V-01 runs (verifier), `--min-digits 2`, other defaults, OMP/OPENBLAS 4 threads, 4 epochs each

Each row: valid exact match per epoch 1..4 / valid loss per token epoch 1 -> epoch 4 / wall seconds (wall times of seeds 6 to 8 were longer: the machine was busy with my own polling).

| seed | exact match per epoch | valid loss/token first -> last | wall |
|---|---|---|---|
| 1 | 0.9530, 0.9990, 1.0000, 1.0000 | 0.0707 -> 0.0078 | 37.90 |
| 2 | 0.9320, 1.0000, 1.0000, 1.0000 | 0.0813 -> 0.0077 | 42.30 |
| 3 | 0.7865, 0.9965, 1.0000, 1.0000 | 0.2020 -> 0.0076 | 43.19 |
| 4 | 0.9750, 0.9990, 0.9995, 0.9995 | 0.0680 -> 0.0082 | 43.55 |
| 5 | 0.9965, 1.0000, 1.0000, 1.0000 | 0.0398 -> 0.0080 | 43.75 |
| 6 | 0.9995, 0.9995, 0.9995, 0.9995 | 0.0361 -> 0.0080 | 74.02 |
| 7 | 0.9865, 0.9905, 0.9995, 1.0000 | 0.0498 -> 0.0080 | 73.52 |
| 8 | 0.9670, 0.9965, 1.0000, 1.0000 | 0.0708 -> 0.0083 | 74.93 |

Samples shown had sources of 2 to 6 digits, no padding or end symbols. `git status --short examples` after the runs: only the modified example, no new file.
Fixed-length runs (default, `--task reverse --digits 4`, `--task add --digits 2`) print byte-identical output to the tree at 6b19be5 (tiny runs, seed 3).
