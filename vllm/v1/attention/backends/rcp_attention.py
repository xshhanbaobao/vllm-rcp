# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch

from vllm.attention.ops.common import cp_lse_ag_out_rs_dim0
from vllm.attention.ops.merge_attn_states import merge_attn_states
from vllm.attention.utils.fa_utils import is_flash_attn_varlen_func_available
from vllm.distributed.parallel_state import GroupCoordinator

if is_flash_attn_varlen_func_available():
    from vllm.attention.utils.fa_utils import flash_attn_varlen_func


class RcpAttentionExecutor:
    """RCP decode-context attention executor (padding + dim0 collectives)."""

    def __init__(
        self,
        rcp_group: GroupCoordinator,
        max_rcp_size: int,
        max_rcp_reqs: int,
        scale: float,
        sliding_window: tuple[int, int] | None,
        alibi_slopes: torch.Tensor | None,
        logits_soft_cap: float | None,
        fa_version: int,
    ):
        if not is_flash_attn_varlen_func_available():
            raise RuntimeError("RCP attention requires flash_attn_varlen_func.")
        self.rcp_group = rcp_group
        self.max_rcp_size = max_rcp_size
        self.max_rcp_reqs = max_rcp_reqs
        self.scale = scale
        self.sliding_window = sliding_window
        self.alibi_slopes = alibi_slopes
        self.logits_soft_cap = logits_soft_cap
        self.fa_version = fa_version
        self.rcp_rank = rcp_group.rank_in_group

    def _run_context_attention(
        self,
        q: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        kv_lens: torch.Tensor,
        block_table: torch.Tensor,
        q_descale: torch.Tensor | None,
        k_descale: torch.Tensor | None,
        v_descale: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if q.shape[0] == 0:
            num_heads = q.shape[1]
            head_size = q.shape[2]
            out = torch.empty_like(q)
            lse = torch.empty(
                (num_heads, 0), device=q.device, dtype=torch.float32
            )
            return out, lse

        max_kv = int(kv_lens.max().item())
        if max_kv <= 0:
            out = torch.zeros_like(q)
            lse = torch.full(
                (q.shape[1], q.shape[0]),
                float("-inf"),
                device=q.device,
                dtype=torch.float32,
            )
            return out, lse

        cu_seqlens_q = torch.arange(
            q.shape[0] + 1, dtype=torch.int32, device=q.device
        )
        out, lse = flash_attn_varlen_func(
            q=q,
            k=key_cache,
            v=value_cache,
            out=None,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            seqused_k=kv_lens,
            max_seqlen_k=max_kv,
            softmax_scale=self.scale,
            causal=False,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            block_table=block_table,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.fa_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        return out, lse

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_cache: torch.Tensor,
        value_cache: torch.Tensor,
        output: torch.Tensor,
        attn_metadata,
        rcp_sizes: torch.Tensor,
        q_descale: torch.Tensor | None = None,
        k_descale: torch.Tensor | None = None,
        v_descale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # RCP is decode-only. Keep a strict shape contract.
        if query.shape[0] != rcp_sizes.shape[0] or attn_metadata.max_query_len != 1:
            return output

        query_kv_lens = attn_metadata.query_start_loc[1:] - attn_metadata.query_start_loc[:-1]
        context_kv_lens = attn_metadata.seq_lens - query_kv_lens

        local_mask = rcp_sizes <= 1
        dist_mask = rcp_sizes > 1

        context_out = torch.zeros_like(query)
        context_lse = torch.full(
            (query.shape[1], query.shape[0]),
            float("-inf"),
            device=query.device,
            dtype=torch.float32,
        )

        if bool(local_mask.any()):
            local_idx = local_mask.nonzero(as_tuple=False).flatten()
            local_out, local_lse = self._run_context_attention(
                query[local_idx],
                key_cache,
                value_cache,
                context_kv_lens[local_idx],
                attn_metadata.block_table[local_idx],
                q_descale[local_idx] if q_descale is not None else None,
                k_descale[local_idx] if k_descale is not None else None,
                v_descale[local_idx] if v_descale is not None else None,
            )
            context_out[local_idx] = local_out
            context_lse[:, local_idx] = local_lse

        if bool(dist_mask.any()):
            dist_idx = dist_mask.nonzero(as_tuple=False).flatten()
            b_dist = dist_idx.shape[0]
            if b_dist > self.max_rcp_reqs:
                raise ValueError(
                    f"RCP scheduled {b_dist} distributed requests, "
                    f"but max_rcp_reqs={self.max_rcp_reqs}."
                )

            dist_q = query[dist_idx].contiguous()
            if b_dist < self.max_rcp_reqs:
                pad_q = torch.zeros(
                    (self.max_rcp_reqs - b_dist, *dist_q.shape[1:]),
                    device=dist_q.device,
                    dtype=dist_q.dtype,
                )
                dist_q = torch.cat([dist_q, pad_q], dim=0)

            query_ag = self.rcp_group.all_gather(dist_q, dim=0)
            select_indices = (
                torch.arange(b_dist, device=query.device, dtype=torch.long)
                + self.rcp_rank * self.max_rcp_reqs
            )

            dist_out, dist_lse = self._run_context_attention(
                query_ag[select_indices],
                key_cache,
                value_cache,
                context_kv_lens[dist_idx],
                attn_metadata.block_table[dist_idx],
                q_descale[dist_idx] if q_descale is not None else None,
                k_descale[dist_idx] if k_descale is not None else None,
                v_descale[dist_idx] if v_descale is not None else None,
            )

            b_total = self.max_rcp_reqs * self.max_rcp_size
            out_buf = torch.zeros(
                (b_total, *dist_out.shape[1:]),
                device=dist_out.device,
                dtype=dist_out.dtype,
            )
            lse_buf = torch.full(
                (b_total, dist_lse.shape[0]),
                float("-inf"),
                device=dist_lse.device,
                dtype=dist_lse.dtype,
            )
            out_buf[select_indices] = dist_out
            lse_buf[select_indices] = dist_lse.transpose(0, 1)

            dist_out_padded, dist_lse_padded = cp_lse_ag_out_rs_dim0(
                out_buf, lse_buf, self.rcp_group, return_lse=True
            )
            context_out[dist_idx] = dist_out_padded[:b_dist]
            context_lse[:, dist_idx] = dist_lse_padded[:b_dist].transpose(0, 1)

        query_attn_out, query_lse = flash_attn_varlen_func(
            q=query,
            k=key,
            v=value,
            out=None,
            cu_seqlens_q=attn_metadata.query_start_loc,
            max_seqlen_q=attn_metadata.max_query_len,
            cu_seqlens_k=attn_metadata.query_start_loc,
            max_seqlen_k=attn_metadata.max_query_len,
            softmax_scale=self.scale,
            causal=attn_metadata.causal,
            alibi_slopes=self.alibi_slopes,
            window_size=self.sliding_window,
            softcap=self.logits_soft_cap,
            return_softmax_lse=True,
            fa_version=self.fa_version,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        merge_attn_states(output, context_out, context_lse, query_attn_out, query_lse)
        return output
