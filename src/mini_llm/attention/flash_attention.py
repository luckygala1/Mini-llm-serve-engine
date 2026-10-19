import torch

from .backend import AttentionBackend


class FlashAttentionBackend(
    AttentionBackend
):

    def __init__(self):

        try:
            from flash_attn import (
                flash_attn_with_kvcache
            )

        except ImportError as exc:

            raise RuntimeError(
                "flash-attn is required "
                "for FlashAttentionBackend"
            ) from exc

        self.flash_attn_with_kvcache = (
            flash_attn_with_kvcache
        )

    def forward(
        self,
        q,
        k,
        v,
        layer_idx,
        metadata,
        kv_cache,
    ):

        k_cache, v_cache = (
            kv_cache.get_layer_cache(
                layer_idx
            )
        )

        batch_size = len(
            metadata.seq_ids
        )

        # 第一版限制：
        # decode 或等长 query。
        #
        # 真正 varlen prefill 后面单独接
        # flash_attn_varlen / vLLM metadata。

        query_lens = (
            metadata.query_start_loc[1:]
            -
            metadata.query_start_loc[:-1]
        )

        if not torch.all(
            query_lens == query_lens[0]
        ):
            raise NotImplementedError(
                "Varlen mixed prefill will "
                "be handled by the metadata "
                "builder path."
            )

        query_len = int(
            query_lens[0].item()
        )

        q = q.view(
            batch_size,
            query_len,
            q.shape[-2],
            q.shape[-1],
        )

        k = k.view(
            batch_size,
            query_len,
            k.shape[-2],
            k.shape[-1],
        )

        v = v.view(
            batch_size,
            query_len,
            v.shape[-2],
            v.shape[-1],
        )

        context_lens = (
            metadata.context_lens
            .to(
                device=q.device,
                dtype=torch.int32,
            )
        )

        block_table = (
            metadata.block_table
            .to(
                device=q.device,
                dtype=torch.int32,
            )
        )

        output = (
            self.flash_attn_with_kvcache(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                k=k,
                v=v,
                cache_seqlens=context_lens,
                block_table=block_table,
                causal=True,
            )
        )

        return output.reshape(
            -1,
            output.shape[-2],
            output.shape[-1],
        )