# Integration source provenance

## User-owned project code

- Engine interfaces: luckygala1/Mini-llm-serve-engine,
  commit cba9774a80e9f7e3477c1bd78f646725176f27fb.
- INT4 CUDA source and adapter contract: luckygala1/ada-sprint,
  commit e791c610cdc0fabde85b6f29abd0613c468dfc95.
  Kernels are migrated byte-for-byte using tools/import_adasprint_kernels.py.
  The resulting csrc/adasprint/SOURCE_MANIFEST.json records per-file provenance.

No new license is imposed on these repositories by this patch. Preserve their
original ownership, history, and any applicable licenses when publishing.

## Transformers reference mathematics and primitive interfaces

The hybrid text-model layout, gated/zero-centered RMSNorm conventions, partial text
RoPE, convolution history behavior and reference Gated Delta recurrence in
src/mini_llm/models/qwen3_5/model.py and ops.py are based on:

https://github.com/huggingface/transformers/blob/v5.22.2/src/transformers/models/qwen3_5/modeling_qwen3_5.py

Original copyright: Copyright 2025 The Qwen Team and The HuggingFace Inc. team.
License: Apache License, Version 2.0.
https://www.apache.org/licenses/LICENSE-2.0

Changes in this integration: flat-token model interface, explicit Mini Engine
paged-Attention backend, request-owned GDN state slots, streamlined CPU reference
recurrence, and compatibility with AdaSprint INT4 modules. The reference model is
not a claim of independently inventing Qwen/Gated DeltaNet mathematics.
Retain this notice and the Apache-2.0 terms with redistributed derived files.
The runtime Transformers/FLA libraries keep their respective upstream licenses.

The calibration algorithm previously reused from Token Rush is not reimplemented
or relicensed in this patch. Historical calibration provenance remains in AdaSprint.
