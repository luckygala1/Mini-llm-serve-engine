# Prefill-20 · Token-length bounds for the MLP BM32 route

Prefill-18 and Prefill-19 measured full-request wins at 128 input tokens. This operator experiment checks where the larger row tile helps or hurts before integrating a length-dependent route.

On the same RTX 5090, each case used four real checkpoint matrices, alternating gate and up for N=17408/K=5120 and using down for N=5120/K=17408. Inputs were seeded synthetic BF16 activations. Each arm rotated four matrices twice per CUDA Event interval. Six alternating paired intervals per length excluded initialization and correctness checks. Both arms used the same original checkpoint, inputs and binaries. Only the required weight tensors were loaded.

| Rows | Gate/up paired reduction | Down paired reduction |
|---:|---:|---:|
| 8 | −48.92% | −11.21% |
| 16 | −49.52% | −11.09% |
| 17 | 5.14% | 0.10% |
| 32 | 5.93% | −2.80% |
| 33 | −5.28% | −18.02% |
| 48 | −5.18% | −18.31% |
| 49 | 16.94% | 1.91% |
| 64 | 17.01% | 2.84% |
| 65 | 4.81% | 6.37% |
| 128 | 23.13% | 29.32% |

The first run covered 16 boundary and representative lengths. The second run measured every previously untested integer from 49 through 128. Across both runs all 176 shape/length cases produced finite outputs exactly equal between BM16 and BM32 for each of the four matrices. At each of the 80 lengths from 49 through 128, BM32 won all six pairs on both shapes. Gate/up reductions ranged from 4.80% to 23.14%, down reductions from 1.91% to 30.03%. For down, every tested length from 49 through 64 saved under 3%. The sign reversals at short lengths are consistent with partially filled tiles. Actual hardware occupancy was not measured.

A simple candidate policy for these two MLP shapes on SM120 is BM32 for 49–128 flattened token rows and BM16 for other multi-row inputs. Single-row Decode keeps its GEMV. Maintaining the previous path outside the measured interval avoids extrapolating to longer prompts. The strongest whole-engine evidence is still the independently timed 128-token workload in Prefill-18/19. This experiment does not measure request-level latency at other lengths.

Reproduce with the Prefill-16 packaged and Prefill-18 candidate binaries on PYTHONPATH. Run trial.py in a fresh directory. For the interior phase, change the loop from `for rows in sizes:` to `for rows in sorted(set(range(49, 129)) - set(sizes)):` in a separate fresh directory. Save its result as interior_result.json beside the initial result.json and run analyze.py. summary.json contains both coverage checks and timing aggregates.
