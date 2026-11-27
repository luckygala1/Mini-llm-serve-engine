# Prefill-14 · Integrated tail-tile sampling

Prefill-13 measured the same quantized vocabulary projection on 128 hidden rows versus the last 16. The engine consumes only the last row for token generation. Enable the integrated path with `engine.model_runner.prefill_tail_tile = True`. The default, direct execute_eager API and full finite-check diagnostic retain all-position projection. Completed chunks use up to 16 rows, preserving multi-row INT4 dispatch. Partial chunks update all layers and caches and skip final norm and head. The sampled matrix has one row per sampling request in scheduler order. Graph Decode uses its existing entry point.

On the RTX 5090 the focused engine, base integration and decode-graph suites passed (21 tests). The new mixed-batch coverage uses a tiny CPU model. It checks an empty sampling set, an incomplete and a completed request sharing a batch, single-token Decode mixed with an 18-token final chunk, head input row counts, sampled logits, written KV slots and GDN conv/recurrent states. Direct full-logit and finite-check paths are exercised separately. The local CPU engine and base integration suites also passed (16 tests).

| Measurement | Full median ms | Tail median ms | Paired median latency reduction | Faster pairs |
|---|---:|---:|---:|---:|
| First token | 1031.125 | 980.946 | 4.45% | 6/6 |
| Complete request | 1410.421 | 1364.774 | 3.49% | 5/6 |
| Steady Decode TPOT | 14.507 | 14.397 | 0.09% | 4/6 |

These six alternating pairs share one model load and the fixed 128-input, 20-output workload from Prefill-13. Both arms retain its ordered projection stack. The first two additional diagnostic requests compare all 20 sampled-position logits explicitly. All were finite and bitwise equal. The runtime observed 128 versus 16 actual head rows. All 14 recorded requests produced identical IDs, released KV/GDN/graph state, and had zero reference linear calls. Weight download and environment setup were running on the host. Decode timing shows little change. The real 27B measurement covers single-request Prefill; mixed-batch correctness was tested on the tiny model.

The initial harness imported a benchmark helper that prepended an older checkout to sys.path. The head row assertion rejected that run. initial-run.log retains the traceback and the earlier passing tests. The corrected harness imports the patched factory directly and asserts that the new runner interface exists before loading. Only the corrected run is summarized. The isolated base revision is recorded in run.log. Its engine sources match the parent of this commit before applying the feature. Use this commit's src with the original SM120 extensions, the Prefill-09 ordered extension and checkpoint paths in trial.py. Run trial.py from a fresh result directory, followed by analyze.py beside result.json.
