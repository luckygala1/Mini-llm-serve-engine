# Shared public W4 loader verification

The three-engine comparison uses the same public checkpoint revision f2e0cac39907e7b1ed7fdb210363dd33cc18f993. Its 496 packed linear layers and dense LM head differ from the 401-linear project checkpoint. The loader translates the signed group weights to the Mini Engine representation and consumes the dense tensors from the same file.

CPU validation used PyTorch 2.14.0. The two-layer hybrid fixture loaded 15 packed linear layers and 13 dense parameters (58 keys). Across four logits rows, the reference and loader produced finite outputs with maximum absolute difference zero and token IDs 33, 63, 98 and 83. The reference reinitializes rotary frequencies in FP32 after the BF16 conversion, matching the loader.

The first published MLP down row contains 17,408 weights. For seeded BF16 inputs with 1, 16 and 128 rows the maximum absolute output error was zero in each case. row.json records individual SHA256 values for the shape, scales and packed bytes. The comparison used CPU reference arithmetic.

The GPU entry point checks the complete checkpoint and config digests before loading, runs a diagnostic request and records five timed requests with 128 prompt tokens and 20 output tokens. Checkpoint-wide GPU correctness, latency and cross-engine comparisons still require real executions. The CPU results carry no speedup estimate.
