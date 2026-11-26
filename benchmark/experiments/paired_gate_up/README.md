# Paired gate/up on RTX 5090

The experiment targets single-request decode at N=17408, K=5120, group size 128. The reference uses two independent Vec4 projections. The shared-input CUDA candidate and the stacked-row Vec4 candidate are independently selectable. Both synthetic outputs must match the reference bit for bit, including after replay with a changed input. A failed comparison exits before timing.

Run the synthetic experiment from a checkout with the working Vec4 extension. Supply a fresh output directory on each invocation.

```bash
PAIR_MODE=shared bash benchmark/experiments/paired_gate_up/gpu.sh /tmp/gate-shared-run
PAIR_MODE=stacked bash benchmark/experiments/paired_gate_up/gpu.sh /tmp/gate-stacked-run
```

For the 27B experiment, activate the existing quantization environment, check GPU occupancy, and set PYTHONPATH to the checkout's benchmark and src directories. Run engine.py from an empty result directory. The default compares separate projections with stacked rows. Use --compare-epilogue to compare stacked rows with and without the fused BF16 epilogue. Use --cumulative to compare both changes directly against the separate projections. The harness keeps the historical 16-token prompt and checkpoint locations. Prefill uses the original MLP in every arm. Packing occurs once, outside timing, with both arms reading views of the same checkpoint storage. The historical request harness checks captures, replays, token IDs, and resource release. Its per-linear dispatch field describes configured routing, not physical Graph launch counts.

The CUDA shared-input candidate is experimental and has no model entry point. Hardware-counter attribution remains open.
