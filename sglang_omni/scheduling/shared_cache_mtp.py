# SPDX-License-Identifier: Apache-2.0
"""Multi-Token Prediction (MTP) speculative decoding for SharedCacheScheduler.

Supports Qwen4-Exp hybrid models (``Qwen4ExpForCausalLMMTP`` 1-layer
full-attention draft model paired with ``Qwen4ExpForConditionalGeneration``
target model) with:
- Standalone 1-layer draft KV buffer (direct 1:1 indexing with target slots).
- Exact per-step KV, GDN (``gdn_state_hist`` / ``conv_state_hist``), and PLE
  (``NGRAM_PART`` / ``SHORT_CONV_PART``) state rollback on rejected draft tokens.
- ``NPUGraph`` / ``CUDAGraph`` capture & replay for both draft decode and
  target verify steps.
"""

from __future__ import annotations

import contextlib
import json
import types
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.distributed as dist

from sglang_omni.scheduling.shared_cache_gdn import (
    fold_gdn_affine_chain,
    run_gdn_verify_step_static,
)
from sglang_omni.scheduling.shared_cache_scheduler import (
    SharedCacheBlock,
    SharedCacheContext,
    SharedCacheScheduler,
    _SharedCacheStepPlan,
    _get_kv_buffers,
)


class _SingleLayerKVPool:
    """Minimal KV pool facade for a 1-layer MTP draft model."""

    def __init__(self, k_buf: torch.Tensor, v_buf: torch.Tensor) -> None:
        self._k = k_buf
        self._v = v_buf

    def get_kv_buffer(self, layer_id: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self._k, self._v


def load_qwen4_mtp_draft(target_runner: Any, model_path: str) -> Any:
    """Load only ``mtp.*`` weights into ``Qwen4ExpForCausalLMMTP`` and tie embeddings/head."""
    from safetensors import safe_open
    from sglang.srt.models.qwen4_exp_mtp import Qwen4ExpForCausalLMMTP

    target_model = target_runner.model
    quant_config = getattr(target_runner.model_config, "quant_config", None)
    if quant_config is None:
        quant_config = getattr(target_model, "quant_config", None)

    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        draft_model = Qwen4ExpForCausalLMMTP(
            config=target_runner.model_config.hf_config,
            quant_config=quant_config,
        )
    finally:
        torch.set_default_dtype(prev_dtype)
    # Move to device WITHOUT casting quantized int8/int32/fp32 parameters to bf16!
    draft_model = draft_model.to(device=target_runner.device)

    # Locate safetensors index
    index_candidates = (
        f"{model_path}/quant_model_weights.safetensors.index.json",
        f"{model_path}/model.safetensors.index.json",
    )
    weight_map: Dict[str, str] = {}
    for idx_path in index_candidates:
        try:
            with open(idx_path) as f:
                weight_map = json.load(f)["weight_map"]
            break
        except FileNotFoundError:
            continue
    if not weight_map:
        raise FileNotFoundError(f"No safetensors index found under {model_path}")

    mtp_keys = sorted(k for k in weight_map if k.startswith("mtp."))
    if not mtp_keys:
        raise ValueError(f"No 'mtp.*' weights found in {model_path}")

    def _weight_iter():
        open_files: Dict[str, Any] = {}
        try:
            for key in mtp_keys:
                fname = weight_map[key]
                if fname not in open_files:
                    open_files[fname] = safe_open(
                        f"{model_path}/{fname}", framework="pt", device="cpu"
                    )
                yield key, open_files[fname].get_tensor(key)
        finally:
            open_files.clear()

    draft_model.load_weights(_weight_iter(), is_mtp=True)

    # Run SGLang's standard post-load finalization for ModelSlim W4A8/W8A8 layers
    try:
        from sglang.srt.model_loader.loader import post_load_weights

        post_load_weights(draft_model)
    except Exception as exc:
        print(f"[MTP warn] post_load_weights failed: {exc}", flush=True)

    # Finalize quantized weights (e.g., squeeze 2D->1D weight_scale for NPU quant_matmul)
    for name, mod in draft_model.named_modules():
        qm = getattr(mod, "quant_method", None)
        if qm is not None and hasattr(qm, "process_weights_after_loading"):
            try:
                qm.process_weights_after_loading(mod)
            except Exception as exc:
                print(f"[MTP warn] process_weights_after_loading failed on {name}: {exc}", flush=True)

    # Tie input embeddings and LM head to target model (when not dedicated)
    text_cfg = getattr(target_runner.model_config.hf_config, "text_config", target_runner.model_config.hf_config)
    if not getattr(text_cfg, "mtp_use_dedicated_embeddings", False):
        draft_model.model.embed_tokens = target_model.model.embed_tokens
    draft_model.lm_head = target_model.lm_head
    draft_model.eval()
    return draft_model


@dataclass
class _DraftGraphBucket:
    num_workers: int
    max_segments: int
    max_slots: int
    graph: Any
    input_ids: torch.Tensor
    hc_in: torch.Tensor
    positions: torch.Tensor
    plan: _SharedCacheStepPlan
    logits_out: torch.Tensor
    hc_out: torch.Tensor
    forward_batch: Any = None


@dataclass
class _VerifyGraphBucket:
    num_workers: int
    k_verify: int
    max_ctx_segments: int
    max_slots: int
    graph: Any
    input_ids: torch.Tensor
    positions: torch.Tensor
    plan: _SharedCacheStepPlan
    logits_out: torch.Tensor
    hc_out: torch.Tensor
    gdn_states: Dict[int, torch.Tensor]
    gdn_conv_states: Dict[int, torch.Tensor]
    gdn_state_hist: Dict[int, torch.Tensor]
    conv_state_hist: Dict[int, torch.Tensor]
    gdn_worker_sigs: List[Optional[Tuple[Any, ...]]]
    ple_stub_backend: Any
    forward_batch: Any = None
    ple_ng_snap: Optional[torch.Tensor] = None
    ple_cv_snap: Optional[torch.Tensor] = None
    hc_indices_buf: Optional[torch.Tensor] = None
    draft_ids_buf: Optional[torch.Tensor] = None
    packed_out_buf: Optional[torch.Tensor] = None
    host_cur_toks: Optional[torch.Tensor] = None
    host_out_loc: Optional[torch.Tensor] = None
    host_kpos: Optional[torch.Tensor] = None
    host_self_slots: Optional[torch.Tensor] = None
    host_ctx_qpos: Optional[torch.Tensor] = None
    host_ctx_soff: Optional[torch.Tensor] = None
    host_ctx_slen: Optional[torch.Tensor] = None
    host_slots: Optional[torch.Tensor] = None
    host_hc_indices: Optional[torch.Tensor] = None
    # Contiguous stacked GDN/conv tensors for O(1) 2-copy rollback (replaces 60x copy_!)
    gdn_states_stacked: Optional[torch.Tensor] = None
    gdn_hist_stacked: Optional[torch.Tensor] = None
    conv_states_stacked: Optional[torch.Tensor] = None
    conv_hist_stacked: Optional[torch.Tensor] = None
    # Pre-batched ALL-K draft plan buffers (eliminates 24 H2D copies inside draft loop!)
    d_all_out_loc: Optional[torch.Tensor] = None
    d_all_kpos: Optional[torch.Tensor] = None
    d_all_qpos: Optional[torch.Tensor] = None
    d_all_soff: Optional[torch.Tensor] = None
    d_all_slen: Optional[torch.Tensor] = None
    h_all_out_loc: Optional[torch.Tensor] = None
    h_all_kpos: Optional[torch.Tensor] = None
    h_all_qpos: Optional[torch.Tensor] = None
    h_all_soff: Optional[torch.Tensor] = None
    h_all_slen: Optional[torch.Tensor] = None
    h_draft_slots: Optional[torch.Tensor] = None


class SharedCacheMTPEngine:
    """Speculative decoding engine coupling ``SharedCacheScheduler`` with an MTP draft."""

    def __init__(
        self,
        scheduler: SharedCacheScheduler,
        draft_model: Any,
        *,
        num_draft_tokens: int = 1,
    ) -> None:
        self.scheduler = scheduler
        self.target_model = scheduler.model
        self.draft_model = draft_model
        self.device = scheduler.device
        self.num_draft_tokens = int(num_draft_tokens)
        self.hc_width = int(draft_model.input_embeds_hidden_size)
        scheduler._install_npu_gemma_rmsnorm_fastpath(draft_model)

        # Standalone 1-layer KV buffer indexed 1:1 with target physical slots
        k0, _ = _get_kv_buffers(scheduler.kv_pool, scheduler.full_attn_layer_ids[0])
        num_slots = int(k0.shape[0])
        self.draft_k_buf = torch.zeros(
            (num_slots, scheduler.num_kv_heads, scheduler.head_dim),
            dtype=scheduler.kv_dtype,
            device=self.device,
        )
        self.draft_v_buf = torch.zeros_like(self.draft_k_buf)
        self.draft_kv_pool = _SingleLayerKVPool(self.draft_k_buf, self.draft_v_buf)

        self._draft_graphs: Dict[Tuple[int, int, int], _DraftGraphBucket] = {}
        self._verify_graphs: Dict[Tuple[int, int, int, int], _VerifyGraphBucket] = {}

    @contextlib.contextmanager
    def _hook_draft_attention(self, plan: _SharedCacheStepPlan):
        """Hook the 1-layer draft model's full-attention to use ``draft_kv_pool``."""
        layer = self.draft_model.model.layers[0]
        orig_sa = layer.self_attention
        orig_kv_pool = self.scheduler.kv_pool
        scheduler = self.scheduler
        draft_kv = self.draft_kv_pool

        def _draft_sa(self_mod, positions, hidden_states, forward_batch):
            if hidden_states.shape[0] == 0:
                return hidden_states
            qkv, _ = self_mod.qkv_proj(hidden_states)
            if getattr(self_mod, "attn_output_gate", False):
                q_and_gate, k, v = qkv.split(
                    [self_mod.q_size * 2, self_mod.kv_size, self_mod.kv_size], dim=-1
                )
                q, gate = q_and_gate.view(
                    -1, self_mod.num_heads, 2 * self_mod.head_dim
                ).chunk(2, dim=-1)
                gate = gate.reshape(-1, self_mod.q_size)
            else:
                q, k, v = qkv.split(
                    [self_mod.q_size, self_mod.kv_size, self_mod.kv_size], dim=-1
                )
                q = q.view(-1, self_mod.num_heads, self_mod.head_dim)
                gate = None
            k = k.view(-1, self_mod.num_kv_heads, self_mod.head_dim)
            v = v.view(-1, self_mod.num_kv_heads, self_mod.head_dim)
            if hasattr(self_mod, "q_norm"):
                q = self_mod.q_norm(q)
            if hasattr(self_mod, "k_norm"):
                k = self_mod.k_norm(k)
            prev_pool = scheduler.kv_pool
            scheduler.kv_pool = draft_kv
            try:
                merged = scheduler._run_shared_cache_full_attn(
                    q,
                    k,
                    v,
                    layer_id=0,
                    cos_sin_cache=self_mod.rotary_emb.cos_sin_cache,
                    scaling=float(self_mod.scaling),
                    num_heads=int(self_mod.num_heads),
                    head_dim=int(self_mod.head_dim),
                    plan=plan,
                )
            finally:
                scheduler.kv_pool = prev_pool
            attn_output = merged.reshape(plan.num_q_tokens, self_mod.q_size)
            if gate is not None:
                attn_output = attn_output * torch.sigmoid(gate)
            output, _ = self_mod.o_proj(attn_output)
            return output

        layer.self_attention = types.MethodType(_draft_sa, layer)
        try:
            yield
        finally:
            layer.self_attention = orig_sa
            scheduler.kv_pool = orig_kv_pool

    def _run_draft_forward(
        self,
        input_ids: torch.Tensor,
        hc_in: torch.Tensor,
        positions: torch.Tensor,
        fb: Any,
        plan: _SharedCacheStepPlan,
        *,
        compute_logits: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        embeds = self.draft_model.model.embed_tokens(input_ids)
        fused = self.draft_model._mtp_input_fusion(embeds, hc_in)
        with self._hook_draft_attention(plan):
            h_out, hc_out, _ = self.draft_model.model(
                input_ids, positions, fb, fused
            )
        logits = self.scheduler._compute_logits(h_out) if compute_logits else None
        return logits, hc_out

    def _run_target_forward_with_hc(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        fb: Any,
        plan: _SharedCacheStepPlan,
        *,
        gdn_verify_cfg: Optional[Tuple[int, int, Dict[int, torch.Tensor], Dict[int, torch.Tensor]]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run target model forward returning ``(logits, hc_hidden_states)``."""
        saved_gdn: List[Tuple[Any, Any]] = []
        scheduler = self.scheduler
        if gdn_verify_cfg is not None:
            num_w, k_ver, s_hist_map, c_hist_map = gdn_verify_cfg
            # Hook GDN layers AFTER _hook_qwen3_moe_attention installs its hook
            with scheduler._hook_qwen3_moe_attention(plan):
                for idx, layer in enumerate(self.target_model.model.layers):
                    if hasattr(layer, "linear_attn") and hasattr(layer.linear_attn, "attn"):
                        gdn_attn = layer.linear_attn.attn
                        saved_gdn.append((gdn_attn, gdn_attn.forward))
                        lid = int(getattr(gdn_attn, "layer_id", idx))

                        def _make_ver(mod, layer_id: int):
                            cw_t = getattr(mod, "_sc_cw_t", None)
                            if cw_t is None:
                                cw_t = mod.conv_weights.detach().t().to(torch.float32).contiguous()
                                mod._sc_cw_t = cw_t
                                mod._sc_neg_exp_alog = -torch.exp(mod.A_log.detach().float()).view(1, 1, int(mod.num_v_heads))
                                mod._sc_dt_bias = mod.dt_bias.detach().float().view(1, 1, int(mod.num_v_heads))

                            def _ver_fwd(self_mod, forward_batch, mixed_qkv, a, b):
                                return run_gdn_verify_step_static(
                                    mixed_qkv,
                                    a,
                                    b,
                                    num_workers=num_w,
                                    k_verify=k_ver,
                                    conv_weights=mod.conv_weights,
                                    conv_bias=getattr(mod, "bias", None),
                                    activation=getattr(mod, "activation", "silu"),
                                    a_log=mod.A_log,
                                    dt_bias=mod.dt_bias,
                                    num_k_heads=int(mod.num_k_heads),
                                    num_v_heads=int(mod.num_v_heads),
                                    head_k_dim=int(mod.head_k_dim),
                                    head_v_dim=int(mod.head_v_dim),
                                    gdn_state=plan.static_gdn_states[layer_id],
                                    conv_state=plan.static_gdn_conv_states[layer_id],
                                    gdn_state_hist=s_hist_map[layer_id],
                                    conv_state_hist=c_hist_map[layer_id],
                                    conv_state_ch_last=plan.static_gdn_conv_ch_last,
                                    cached_cw_t=cw_t,
                                    cached_neg_exp_alog=mod._sc_neg_exp_alog,
                                    cached_dt_bias=mod._sc_dt_bias,
                                )

                            return types.MethodType(_ver_fwd, mod)

                        gdn_attn.forward = _make_ver(gdn_attn, lid)
                try:
                    hidden_states = self.target_model.model(
                        input_ids=input_ids, positions=positions, forward_batch=fb
                    )
                finally:
                    for obj, orig_fn in saved_gdn:
                        obj.forward = orig_fn
        else:
            with scheduler._hook_qwen3_moe_attention(plan):
                hidden_states = self.target_model.model(
                    input_ids=input_ids, positions=positions, forward_batch=fb
                )

        # Capture unmixed HC stream for MTP draft conditioning
        hc_out = getattr(self.target_model.model, "last_hc_hidden_states", None)
        if hc_out is None:
            hc_out = hidden_states.repeat(1, self.hc_width // hidden_states.shape[-1])
        logits = scheduler._compute_logits(hidden_states[plan.last_indices])
        return logits, hc_out

    def _enable_hc_capture(self, fb: Any) -> None:
        """Ensure Qwen4ExpVLModel populates ``last_hc_hidden_states``."""
        try:
            from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode

            fb.capture_hidden_mode = CaptureHiddenMode.FULL
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Graph capture for draft decode & target verify
    # ------------------------------------------------------------------

    def capture_mtp_graphs(
        self,
        buckets: Sequence[Tuple[int, int, int]],
        *,
        num_draft_tokens: Optional[int] = None,
    ) -> None:
        k_draft = self.num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        k_ver = k_draft + 1
        scheduler = self.scheduler
        is_npu = self.device.type == "npu"
        graph_cls = torch.npu.NPUGraph if is_npu else torch.cuda.CUDAGraph
        graph_ctx = torch.npu.graph if is_npu else torch.cuda.graph
        sync = torch.npu.synchronize if is_npu else torch.cuda.synchronize

        from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
        from sglang.srt.model_executor.forward_mode import ForwardMode

        has_ple = bool(getattr(self.target_model.model, "has_ple", False))

        for w, m_ctx, max_slots in buckets:
            w, m_ctx, max_slots = int(w), int(m_ctx), int(max_slots)

            # 1. Draft 1-layer decode graph (W tokens, max_segments = m_ctx + 1)
            d_key = (w, m_ctx, max_slots)
            if d_key not in self._draft_graphs:
                m_draft = m_ctx + 1
                n_sub = w * m_draft
                d_ids = torch.zeros((w,), dtype=torch.int64, device=self.device)
                d_hc = torch.zeros((w, self.hc_width), dtype=torch.bfloat16, device=self.device)
                d_pos = torch.zeros((w,), dtype=torch.int64, device=self.device)
                d_plan = _SharedCacheStepPlan(
                    out_cache_loc=torch.zeros((w,), dtype=torch.long, device=self.device),
                    key_rope_pos=torch.zeros((w,), dtype=torch.int32, device=self.device),
                    sub_q_row=torch.arange(w, dtype=torch.long, device=self.device).repeat_interleave(m_draft),
                    sub_q_rope_pos=torch.zeros((n_sub,), dtype=torch.int32, device=self.device),
                    sub_pad_slot=torch.arange(n_sub, dtype=torch.long, device=self.device),
                    slots=torch.zeros((max_slots,), dtype=torch.int32, device=self.device),
                    slot_offsets=torch.zeros((n_sub,), dtype=torch.int32, device=self.device),
                    slot_lens=torch.zeros((n_sub,), dtype=torch.int32, device=self.device),
                    num_q_tokens=w,
                    max_segments=m_draft,
                    last_indices=torch.arange(w, dtype=torch.long, device=self.device),
                    static_out_pad=torch.empty((0,), device=self.device),
                    static_lse_pad=torch.empty((0,), dtype=torch.float32, device=self.device),
                )
                d_fb = ForwardBatch(
                    forward_mode=ForwardMode.DECODE,
                    batch_size=w,
                    input_ids=d_ids,
                    req_pool_indices=torch.arange(1, w + 1, dtype=torch.int64, device=self.device),
                    seq_lens=torch.ones((w,), dtype=torch.int64, device=self.device),
                    out_cache_loc=torch.ones((w,), dtype=torch.long, device=self.device),
                    seq_lens_sum=w,
                    global_num_tokens_cpu=[w],
                    global_num_tokens_for_logprob_cpu=[w],
                    is_extend_in_batch=False,
                    seq_lens_cpu=torch.ones((w,), dtype=torch.int64),
                    positions=d_pos,
                    num_token_non_padded=torch.tensor([w], dtype=torch.int32, device=self.device),
                )
                self._enable_hc_capture(d_fb)

                with torch.inference_mode():
                    self._run_draft_forward(d_ids, d_hc, d_pos, d_fb, d_plan)
                sync()

                dg = graph_cls()
                with torch.inference_mode(), graph_ctx(dg):
                    d_logits, d_hc_out = self._run_draft_forward(d_ids, d_hc, d_pos, d_fb, d_plan)
                sync()

                self._draft_graphs[d_key] = _DraftGraphBucket(
                    num_workers=w,
                    max_segments=m_draft,
                    max_slots=max_slots,
                    graph=dg,
                    input_ids=d_ids,
                    hc_in=d_hc,
                    positions=d_pos,
                    plan=d_plan,
                    logits_out=d_logits,
                    hc_out=d_hc_out,
                    forward_batch=d_fb,
                )

            # 2. Target verify graph (W * k_ver tokens, causal self-attn + GDN verify + PLE)
            v_key = (w, k_ver, m_ctx, max_slots)
            if v_key not in self._verify_graphs:
                n_q = w * k_ver
                n_ctx_sub = n_q * m_ctx
                v_ids = torch.zeros((n_q,), dtype=torch.int64, device=self.device)
                v_pos = torch.zeros((n_q,), dtype=torch.int64, device=self.device)
                # Allocate contiguous stacked GDN/conv buffers when all layers share identical shapes
                specs = scheduler._gdn_layer_specs
                gdn_states_stacked = None
                gdn_hist_stacked = None
                conv_states_stacked = None
                conv_hist_stacked = None
                if specs and len({(hv, dv, dk, cdim, ck, cdtype) for _, hv, dv, dk, cdim, ck, cdtype in specs}) == 1:
                    _, hv0, dv0, dk0, cdim0, ck0, cdtype0 = specs[0]
                    n_l = len(specs)
                    gdn_states_stacked = torch.zeros((n_l, w, hv0, dv0, dk0), dtype=torch.float32, device=self.device)
                    gdn_hist_stacked = torch.zeros((k_ver, n_l, w, hv0, dv0, dk0), dtype=torch.float32, device=self.device)
                    conv_states_stacked = torch.zeros((n_l, w, ck0, cdim0), dtype=cdtype0, device=self.device)
                    conv_hist_stacked = torch.zeros((k_ver, n_l, w, ck0, cdim0), dtype=cdtype0, device=self.device)
                    gdn_states = {lid: gdn_states_stacked[i] for i, (lid, *_) in enumerate(specs)}
                    gdn_state_hist = {lid: gdn_hist_stacked[:, i] for i, (lid, *_) in enumerate(specs)}
                    gdn_conv_states = {lid: conv_states_stacked[i] for i, (lid, *_) in enumerate(specs)}
                    conv_state_hist = {lid: conv_hist_stacked[:, i] for i, (lid, *_) in enumerate(specs)}
                else:
                    gdn_states = {
                        lid: torch.zeros((w, hv, dv, dk), dtype=torch.float32, device=self.device)
                        for lid, hv, dv, dk, _, _, _ in specs
                    }
                    gdn_conv_states = {
                        lid: torch.zeros((w, ck, cdim), dtype=cdtype, device=self.device)
                        for lid, _, _, _, cdim, ck, cdtype in specs
                    }
                    gdn_state_hist = {
                        lid: torch.zeros((k_ver, w, hv, dv, dk), dtype=torch.float32, device=self.device)
                        for lid, hv, dv, dk, _, _, _ in specs
                    }
                    conv_state_hist = {
                        lid: torch.zeros((k_ver, w, ck, cdim), dtype=cdtype, device=self.device)
                        for lid, _, _, _, cdim, ck, cdtype in specs
                    }
                self_req_slots = torch.zeros((n_q,), dtype=torch.int32, device=self.device)
                self_req_offs = torch.arange(0, n_q, k_ver, dtype=torch.int32, device=self.device)
                self_q_rid = torch.arange(w, dtype=torch.int32, device=self.device).repeat_interleave(k_ver)
                self_q_clen = torch.arange(1, k_ver + 1, dtype=torch.int32, device=self.device).repeat(w)
                v_plan = _SharedCacheStepPlan(
                    out_cache_loc=torch.zeros((n_q,), dtype=torch.long, device=self.device),
                    key_rope_pos=torch.zeros((n_q,), dtype=torch.int32, device=self.device),
                    sub_q_row=torch.arange(n_q, dtype=torch.long, device=self.device).repeat_interleave(m_ctx),
                    sub_q_rope_pos=torch.zeros((n_ctx_sub,), dtype=torch.int32, device=self.device),
                    sub_pad_slot=(
                        torch.arange(n_q, dtype=torch.long, device=self.device)[:, None] * (1 + m_ctx)
                        + torch.arange(m_ctx, dtype=torch.long, device=self.device)[None, :]
                    ).reshape(-1),
                    slots=torch.zeros((max_slots,), dtype=torch.int32, device=self.device),
                    slot_offsets=torch.zeros((n_ctx_sub,), dtype=torch.int32, device=self.device),
                    slot_lens=torch.zeros((n_ctx_sub,), dtype=torch.int32, device=self.device),
                    num_q_tokens=n_q,
                    max_segments=1 + m_ctx,
                    last_indices=torch.arange(n_q, dtype=torch.long, device=self.device),
                    use_causal_self=True,
                    uniform_causal_merge=True,
                    self_req_slots=self_req_slots,
                    self_req_slot_offsets=self_req_offs,
                    self_q_req_id=self_q_rid,
                    self_q_causal_len=self_q_clen,
                    self_q_rope_pos=torch.zeros((n_q,), dtype=torch.int32, device=self.device),
                    self_pad_slot=torch.arange(n_q, dtype=torch.long, device=self.device) * (1 + m_ctx) + m_ctx,
                    static_gdn_states=gdn_states,
                    static_gdn_conv_states=gdn_conv_states,
                    static_gdn_conv_ch_last=True,
                )
                ext_lens = torch.full((w,), k_ver, dtype=torch.int64, device=self.device)
                v_fb = ForwardBatch(
                    forward_mode=ForwardMode.EXTEND,
                    batch_size=w,
                    input_ids=v_ids,
                    req_pool_indices=torch.arange(1, w + 1, dtype=torch.int64, device=self.device),
                    seq_lens=ext_lens,
                    out_cache_loc=torch.ones((n_q,), dtype=torch.long, device=self.device),
                    seq_lens_sum=n_q,
                    global_num_tokens_cpu=[n_q],
                    global_num_tokens_for_logprob_cpu=[n_q],
                    is_extend_in_batch=True,
                    seq_lens_cpu=torch.full((w,), k_ver, dtype=torch.int64),
                    extend_seq_lens=ext_lens,
                    extend_seq_lens_cpu=[k_ver] * w,
                    extend_num_tokens=n_q,
                    positions=v_pos,
                    num_token_non_padded=torch.tensor([n_q], dtype=torch.int32, device=self.device),
                )
                self._enable_hc_capture(v_fb)

                ple_stub = None
                if has_ple:
                    static_working = torch.arange(1, w + 1, dtype=torch.int32, device=self.device)
                    ple_stub = types.SimpleNamespace(
                        token_to_kv_pool=scheduler.kv_pool,
                        req_to_token_pool=scheduler.req_to_token_pool,
                        forward_state_slots=lambda seq_count, _=None, _w=static_working: types.SimpleNamespace(
                            working=_w[:seq_count]
                        ),
                    )
                    router = scheduler.kv_pool.layer_router
                    reset_idx = torch.arange(1, w + 1, dtype=torch.long, device=self.device)
                    if router.part_view(NGRAM_PART).enabled:
                        router.part_view(NGRAM_PART).reset_slots(reset_idx)
                    if router.part_view(SHORT_CONV_PART).enabled:
                        router.part_view(SHORT_CONV_PART).reset_slots(reset_idx)

                gdn_ver_cfg = (w, k_ver, gdn_state_hist, conv_state_hist)
                ctx_warm = (
                    forward_context(ForwardContext(attn_backend=ple_stub), forward_batch=v_fb)
                    if has_ple
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(), ctx_warm:
                    self._run_target_forward_with_hc(v_ids, v_pos, v_fb, v_plan, gdn_verify_cfg=gdn_ver_cfg)
                sync()

                def _pure_short_conv1d(conv_input, weight, dilation):
                    # Exact pure-tensor dilated depthwise conv1d (avoids NPU aclop Conv2D during capture)
                    k_size = int(weight.shape[-1])
                    d = int(dilation)
                    w_f = weight.squeeze(1).to(torch.float32)  # [C, K]
                    l_out = int(conv_input.shape[-1]) - (k_size - 1) * d
                    acc = torch.zeros(
                        (conv_input.shape[0], conv_input.shape[1], l_out),
                        dtype=torch.float32,
                        device=conv_input.device,
                    )
                    for tap in range(k_size):
                        st = tap * d
                        acc = acc + conv_input[:, :, st : st + l_out].to(torch.float32) * w_f[:, tap : tap + 1]
                    return acc.to(conv_input.dtype)

                import sglang.srt.models.qwen4_exp as _q4_mod

                orig_sc = getattr(_q4_mod, "_short_conv1d", None)
                if has_ple and orig_sc is not None:
                    _q4_mod._short_conv1d = _pure_short_conv1d
                vg = graph_cls()
                ctx_cap = (
                    forward_context(ForwardContext(attn_backend=ple_stub), forward_batch=v_fb)
                    if has_ple
                    else contextlib.nullcontext()
                )
                try:
                    with torch.inference_mode(), ctx_cap, graph_ctx(vg):
                        v_logits, v_hc = self._run_target_forward_with_hc(
                            v_ids, v_pos, v_fb, v_plan, gdn_verify_cfg=gdn_ver_cfg
                        )
                finally:
                    if has_ple and orig_sc is not None:
                        _q4_mod._short_conv1d = orig_sc
                sync()

                ple_ng_snap = None
                ple_cv_snap = None
                if has_ple:
                    router = scheduler.kv_pool.layer_router
                    ng_p = router.part_view(NGRAM_PART)
                    cv_p = router.part_view(SHORT_CONV_PART)
                    if ng_p.enabled:
                        ple_ng_snap = torch.empty_like(ng_p.context[1 : w + 1])
                    if cv_p.enabled:
                        ple_cv_snap = torch.empty_like(cv_p.conv_state[:, 1 : w + 1])
                self._verify_graphs[v_key] = _VerifyGraphBucket(
                    num_workers=w,
                    k_verify=k_ver,
                    max_ctx_segments=m_ctx,
                    max_slots=max_slots,
                    graph=vg,
                    input_ids=v_ids,
                    positions=v_pos,
                    plan=v_plan,
                    logits_out=v_logits,
                    hc_out=v_hc,
                    gdn_states=gdn_states,
                    gdn_conv_states=gdn_conv_states,
                    gdn_state_hist=gdn_state_hist,
                    conv_state_hist=conv_state_hist,
                    gdn_worker_sigs=[None] * w,
                    ple_stub_backend=ple_stub,
                    forward_batch=v_fb,
                    ple_ng_snap=ple_ng_snap,
                    ple_cv_snap=ple_cv_snap,
                    hc_indices_buf=torch.zeros((w,), dtype=torch.long, device=self.device),
                    draft_ids_buf=torch.zeros((w, k_draft), dtype=torch.int64, device=self.device),
                    packed_out_buf=torch.zeros((w, k_ver + k_draft), dtype=torch.int64, device=self.device),
                    host_cur_toks=torch.zeros((w,), dtype=torch.int64),
                    host_out_loc=torch.zeros((n_q,), dtype=torch.long),
                    host_kpos=torch.zeros((n_q,), dtype=torch.int32),
                    host_self_slots=torch.zeros((n_q,), dtype=torch.int32),
                    host_ctx_qpos=torch.zeros((n_ctx_sub,), dtype=torch.int32),
                    host_ctx_soff=torch.zeros((n_ctx_sub,), dtype=torch.int32),
                    host_ctx_slen=torch.zeros((n_ctx_sub,), dtype=torch.int32),
                    host_slots=torch.zeros((max_slots,), dtype=torch.int32),
                    host_hc_indices=torch.zeros((w,), dtype=torch.long),
                    gdn_states_stacked=gdn_states_stacked,
                    gdn_hist_stacked=gdn_hist_stacked,
                    conv_states_stacked=conv_states_stacked,
                    conv_hist_stacked=conv_hist_stacked,
                    d_all_out_loc=torch.zeros((k_draft, w), dtype=torch.long, device=self.device),
                    d_all_kpos=torch.zeros((k_draft, w), dtype=torch.int32, device=self.device),
                    d_all_qpos=torch.zeros((k_draft, w * (m_ctx + 1)), dtype=torch.int32, device=self.device),
                    d_all_soff=torch.zeros((k_draft, w * (m_ctx + 1)), dtype=torch.int32, device=self.device),
                    d_all_slen=torch.zeros((k_draft, w * (m_ctx + 1)), dtype=torch.int32, device=self.device),
                    h_all_out_loc=torch.zeros((k_draft, w), dtype=torch.long),
                    h_all_kpos=torch.zeros((k_draft, w), dtype=torch.int32),
                    h_all_qpos=torch.zeros((k_draft, w * (m_ctx + 1)), dtype=torch.int32),
                    h_all_soff=torch.zeros((k_draft, w * (m_ctx + 1)), dtype=torch.int32),
                    h_all_slen=torch.zeros((k_draft, w * (m_ctx + 1)), dtype=torch.int32),
                    h_draft_slots=torch.zeros((max_slots,), dtype=torch.int32),
                )

    # ------------------------------------------------------------------
    # Prefill & speculative MTP decode step
    # ------------------------------------------------------------------

    def mtp_prefill(
        self,
        prompt_ids: Sequence[int],
        write_to: SharedCacheBlock,
        *,
        cache_view: Optional[Sequence[SharedCacheBlock]] = None,
        prev_hc: Optional[torch.Tensor] = None,
    ) -> Tuple[int, torch.Tensor]:
        """Run target prefill + warm 1-layer draft KV; return ``(first_tok, last_hc)``."""
        ids = torch.as_tensor(prompt_ids, dtype=torch.int64, device="cpu").flatten()
        s_len = int(ids.numel())
        if s_len == 0:
            raise ValueError("mtp_prefill requires at least 1 token")
        scheduler = self.scheduler

        ctx_blocks = (
            [b for b in cache_view if b is not write_to and b.num_tokens > 0]
            if cache_view
            else []
        )
        old_tokens = write_to.num_tokens
        new_pages = scheduler._alloc_pages(write_to.pages_needed(s_len))
        new_slots = write_to.append_with_pages(new_pages, ids.tolist())

        local_arange = torch.arange(s_len, dtype=torch.int32, device=self.device)
        rope_s = local_arange + old_tokens if old_tokens > 0 else local_arange
        q_rows = local_arange.to(torch.long)
        n_ctx = len(ctx_blocks)
        max_segments = 1 + n_ctx

        if n_ctx > 0:
            ctx_total = sum(b.num_tokens for b in ctx_blocks)
            ctx_q_row_parts: List[torch.Tensor] = []
            ctx_q_rope_parts: List[torch.Tensor] = []
            ctx_pad_parts: List[torch.Tensor] = []
            ctx_slots_parts: List[torch.Tensor] = []
            ctx_slot_off_parts: List[torch.Tensor] = []
            ctx_slot_len_parts: List[torch.Tensor] = []
            ctx_slot_cursor = 0
            seg_start = 0
            for seg_idx, cb in enumerate(ctx_blocks):
                cb_len = cb.num_tokens
                cb_slots_t = torch.tensor(cb.slots, dtype=torch.int32, device=self.device)
                ctx_q_row_parts.append(q_rows)
                ctx_q_rope_parts.append(rope_s + (ctx_total - seg_start))
                ctx_pad_parts.append(q_rows * max_segments + seg_idx)
                ctx_slots_parts.append(cb_slots_t.repeat(s_len))
                ctx_slot_off_parts.append(local_arange * cb_len + ctx_slot_cursor)
                ctx_slot_len_parts.append(
                    torch.full((s_len,), cb_len, dtype=torch.int32, device=self.device)
                )
                ctx_slot_cursor += cb_len * s_len
                seg_start += cb_len
            sub_q_row = torch.cat(ctx_q_row_parts, dim=0)
            sub_q_rope_pos = torch.cat(ctx_q_rope_parts, dim=0)
            sub_pad_slot = torch.cat(ctx_pad_parts, dim=0)
            ctx_slots = torch.cat(ctx_slots_parts, dim=0)
            ctx_slot_offsets = torch.cat(ctx_slot_off_parts, dim=0)
            ctx_slot_lens = torch.cat(ctx_slot_len_parts, dim=0)
        else:
            sub_q_row = torch.empty((0,), dtype=torch.long, device=self.device)
            sub_q_rope_pos = torch.empty((0,), dtype=torch.int32, device=self.device)
            sub_pad_slot = torch.empty((0,), dtype=torch.long, device=self.device)
            ctx_slots = torch.empty((0,), dtype=torch.int32, device=self.device)
            ctx_slot_offsets = torch.empty((0,), dtype=torch.int32, device=self.device)
            ctx_slot_lens = torch.empty((0,), dtype=torch.int32, device=self.device)

        plan = _SharedCacheStepPlan(
            out_cache_loc=torch.tensor(new_slots, dtype=torch.long, device=self.device),
            key_rope_pos=rope_s,
            sub_q_row=sub_q_row,
            sub_q_rope_pos=sub_q_rope_pos,
            sub_pad_slot=sub_pad_slot,
            slots=ctx_slots,
            slot_offsets=ctx_slot_offsets,
            slot_lens=ctx_slot_lens,
            num_q_tokens=s_len,
            max_segments=max_segments,
            last_indices=torch.tensor([s_len - 1], dtype=torch.long, device=self.device),
            use_causal_self=True,
            self_req_slots=torch.tensor(write_to.slots, dtype=torch.int32, device=self.device),
            self_req_slot_offsets=torch.tensor([0], dtype=torch.int32, device=self.device),
            self_q_req_id=torch.zeros((s_len,), dtype=torch.int32, device=self.device),
            self_q_causal_len=rope_s + 1,
            self_q_rope_pos=rope_s,
            self_pad_slot=q_rows * max_segments + n_ctx,
            gdn_requests=((0, s_len, tuple(ctx_blocks), write_to),),
            npu_prefill_self_ranges=(
                (0, s_len, 0, len(write_to.slots), old_tokens),
            ),
        )
        ids_dev = ids.to(self.device)
        pos_dev = torch.zeros_like(ids_dev)
        fb = scheduler._make_forward_batch(ids_dev, pos_dev, plan.out_cache_loc, s_len, plan=plan)
        self._enable_hc_capture(fb)

        with torch.inference_mode(), scheduler._ple_forward_context(plan, fb):
            logits, hc_all = self._run_target_forward_with_hc(ids_dev, pos_dev, fb, plan)

        first_tok = int(logits[0].argmax().item())
        if scheduler.tp_size > 1:
            t = torch.tensor([first_tok], dtype=torch.int64, device=self.device)
            dist.broadcast(t, src=0, group=scheduler.tp_group.device_group)
            first_tok = int(t.item())

        # Warm draft KV: when prefix cache + prev_hc are supplied, warm the exact
        # cross-block boundary slot (ctx_blocks[-1].slots[-1]) together with new_slots[:-1]
        # so zero draft KV slots are left cold!
        if n_ctx > 0 and prev_hc is not None:
            last_ctx_blk = ctx_blocks[-1]
            d_ids = ids_dev
            d_hc = torch.cat(
                [
                    prev_hc.to(device=self.device, dtype=torch.bfloat16).reshape(1, -1),
                    hc_all[:-1].to(torch.bfloat16),
                ],
                dim=0,
            ).contiguous()
            d_write_slots = [last_ctx_blk.slots[-1], *new_slots[:-1]]
            d_len = int(d_ids.numel())
            d_arange = torch.arange(d_len, dtype=torch.int32, device=self.device)
            d_q_rows = d_arange.to(torch.long)
            # Context for draft: all earlier ctx blocks + last_ctx_blk[:-1]
            d_ctx_segs: List[List[int]] = [list(cb.slots) for cb in ctx_blocks[:-1]]
            if last_ctx_blk.num_tokens > 1:
                d_ctx_segs.append(list(last_ctx_blk.slots[:-1]))
            d_n_ctx = len(d_ctx_segs)
            d_max_seg = 1 + d_n_ctx
            d_ctx_total = sum(len(seg) for seg in d_ctx_segs)
            if d_n_ctx > 0:
                dq_r, dq_p, dq_pad, dq_sl, dq_off, dq_ln = [], [], [], [], [], []
                cur_c = 0
                seg_st = 0
                for si, seg_slots in enumerate(d_ctx_segs):
                    cl = len(seg_slots)
                    st_t = torch.tensor(seg_slots, dtype=torch.int32, device=self.device)
                    dq_r.append(d_q_rows)
                    dq_p.append(d_arange + (d_ctx_total - seg_st))
                    dq_pad.append(d_q_rows * d_max_seg + si)
                    dq_sl.append(st_t.repeat(d_len))
                    dq_off.append(d_arange * cl + cur_c)
                    dq_ln.append(torch.full((d_len,), cl, dtype=torch.int32, device=self.device))
                    cur_c += cl * d_len
                    seg_st += cl
                d_sub_r = torch.cat(dq_r, dim=0)
                d_sub_p = torch.cat(dq_p, dim=0)
                d_sub_pad = torch.cat(dq_pad, dim=0)
                d_sl_cat = torch.cat(dq_sl, dim=0)
                d_off_cat = torch.cat(dq_off, dim=0)
                d_ln_cat = torch.cat(dq_ln, dim=0)
            else:
                d_sub_r = torch.empty((0,), dtype=torch.long, device=self.device)
                d_sub_p = torch.empty((0,), dtype=torch.int32, device=self.device)
                d_sub_pad = torch.empty((0,), dtype=torch.long, device=self.device)
                d_sl_cat = torch.empty((0,), dtype=torch.int32, device=self.device)
                d_off_cat = torch.empty((0,), dtype=torch.int32, device=self.device)
                d_ln_cat = torch.empty((0,), dtype=torch.int32, device=self.device)
            d_kpos = torch.tensor(
                [last_ctx_blk.num_tokens - 1, *range(old_tokens, old_tokens + s_len - 1)],
                dtype=torch.int32,
                device=self.device,
            )
            d_plan = _SharedCacheStepPlan(
                out_cache_loc=torch.tensor(d_write_slots, dtype=torch.long, device=self.device),
                key_rope_pos=d_kpos,
                sub_q_row=d_sub_r,
                sub_q_rope_pos=d_sub_p,
                sub_pad_slot=d_sub_pad,
                slots=d_sl_cat,
                slot_offsets=d_off_cat,
                slot_lens=d_ln_cat,
                num_q_tokens=d_len,
                max_segments=d_max_seg,
                last_indices=torch.tensor([d_len - 1], dtype=torch.long, device=self.device),
                use_causal_self=True,
                self_req_slots=torch.tensor(d_write_slots, dtype=torch.int32, device=self.device),
                self_req_slot_offsets=torch.tensor([0], dtype=torch.int32, device=self.device),
                self_q_req_id=torch.zeros((d_len,), dtype=torch.int32, device=self.device),
                self_q_causal_len=d_arange + 1,
                self_q_rope_pos=d_arange,
                self_pad_slot=d_q_rows * d_max_seg + d_n_ctx,
                npu_prefill_self_ranges=((0, d_len, 0, d_len, 0),),
            )
            d_pos = torch.zeros_like(d_ids)
            d_fb = scheduler._make_forward_batch(d_ids, d_pos, d_plan.out_cache_loc, d_len)
            with torch.inference_mode():
                self._run_draft_forward(d_ids, d_hc, d_pos, d_fb, d_plan, compute_logits=False)
        elif s_len > 1:
            d_len = s_len - 1
            d_ids = ids_dev[1:]
            d_hc = hc_all[:-1].to(torch.bfloat16)
            d_slots = new_slots[:d_len]
            d_plan = _SharedCacheStepPlan(
                out_cache_loc=torch.tensor(d_slots, dtype=torch.long, device=self.device),
                key_rope_pos=torch.arange(d_len, dtype=torch.int32, device=self.device),
                sub_q_row=torch.empty((0,), dtype=torch.long, device=self.device),
                sub_q_rope_pos=torch.empty((0,), dtype=torch.int32, device=self.device),
                sub_pad_slot=torch.empty((0,), dtype=torch.long, device=self.device),
                slots=torch.empty((0,), dtype=torch.int32, device=self.device),
                slot_offsets=torch.empty((0,), dtype=torch.int32, device=self.device),
                slot_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
                num_q_tokens=d_len,
                max_segments=1,
                last_indices=torch.tensor([d_len - 1], dtype=torch.long, device=self.device),
                use_causal_self=True,
                self_req_slots=torch.tensor(d_slots, dtype=torch.int32, device=self.device),
                self_req_slot_offsets=torch.tensor([0], dtype=torch.int32, device=self.device),
                self_q_req_id=torch.zeros((d_len,), dtype=torch.int32, device=self.device),
                self_q_causal_len=torch.arange(1, d_len + 1, dtype=torch.int32, device=self.device),
                self_q_rope_pos=torch.arange(d_len, dtype=torch.int32, device=self.device),
                self_pad_slot=torch.arange(d_len, dtype=torch.long, device=self.device),
                npu_prefill_self_ranges=((0, d_len, 0, d_len, 0),),
            )
            d_pos = torch.zeros_like(d_ids)
            d_fb = scheduler._make_forward_batch(d_ids, d_pos, d_plan.out_cache_loc, d_len)
            with torch.inference_mode():
                self._run_draft_forward(d_ids, d_hc, d_pos, d_fb, d_plan, compute_logits=False)

        return first_tok, hc_all[-1:].to(torch.bfloat16).contiguous()

    def _fill_draft_decode_plan(
        self,
        bucket: _DraftGraphBucket,
        ctx_views: Sequence[List[Tuple[int, List[int]]]],
        write_slots: Sequence[int],
        write_kpos: Sequence[int],
    ) -> None:
        w = bucket.num_workers
        m = bucket.max_segments
        all_slots: List[int] = []
        qpos_flat = [0] * (w * m)
        soff_flat = [0] * (w * m)
        slen_flat = [0] * (w * m)
        for wi in range(w):
            segs = ctx_views[wi]
            total = sum(len(sl) for _, sl in segs) + 1
            q_pos = total - 1
            seg_start = 0
            seg_idx = 0
            for _, seg_slots in segs:
                if seg_idx >= m - 1:
                    break
                flat = wi * m + seg_idx
                qpos_flat[flat] = q_pos - seg_start
                soff_flat[flat] = len(all_slots)
                slen_flat[flat] = len(seg_slots)
                all_slots.extend(seg_slots)
                seg_start += len(seg_slots)
                seg_idx += 1
            flat = wi * m + seg_idx
            qpos_flat[flat] = 0
            soff_flat[flat] = len(all_slots)
            slen_flat[flat] = 1
            all_slots.append(write_slots[wi])
        if len(all_slots) > bucket.max_slots:
            raise ValueError(
                f"Draft decode plan requires {len(all_slots)} slots, exceeding bucket.max_slots={bucket.max_slots}"
            )
        # Fast path: populate host staging buffers directly to avoid per-step allocations
        h_out = getattr(bucket, "_host_out_loc", None)
        if h_out is None:
            h_out = torch.zeros((w,), dtype=torch.long)
            bucket._host_out_loc = h_out
            bucket._host_kpos = torch.zeros((w,), dtype=torch.int32)
            bucket._host_qpos = torch.zeros((w * m,), dtype=torch.int32)
            bucket._host_soff = torch.zeros((w * m,), dtype=torch.int32)
            bucket._host_slen = torch.zeros((w * m,), dtype=torch.int32)
            bucket._host_slots = torch.zeros((bucket.max_slots,), dtype=torch.int32)
        h_out.copy_(torch.as_tensor(write_slots, dtype=torch.long))
        bucket._host_kpos.copy_(torch.as_tensor(write_kpos, dtype=torch.int32))
        bucket._host_qpos.copy_(torch.as_tensor(qpos_flat, dtype=torch.int32))
        bucket._host_soff.copy_(torch.as_tensor(soff_flat, dtype=torch.int32))
        bucket._host_slen.copy_(torch.as_tensor(slen_flat, dtype=torch.int32))
        bucket.plan.out_cache_loc.copy_(h_out, non_blocking=True)
        bucket.plan.key_rope_pos.copy_(bucket._host_kpos, non_blocking=True)
        bucket.plan.sub_q_rope_pos.copy_(bucket._host_qpos, non_blocking=True)
        bucket.plan.slot_offsets.copy_(bucket._host_soff, non_blocking=True)
        bucket.plan.slot_lens.copy_(bucket._host_slen, non_blocking=True)
        if all_slots:
            n_sl = len(all_slots)
            bucket._host_slots[:n_sl].copy_(torch.as_tensor(all_slots, dtype=torch.int32))
            bucket.plan.slots[:n_sl].copy_(bucket._host_slots[:n_sl], non_blocking=True)

    def mtp_step(
        self,
        contexts: Sequence[SharedCacheContext],
        cur_tokens: Sequence[int],
        cur_hc: torch.Tensor,
        *,
        num_draft_tokens: Optional[int] = None,
    ) -> Tuple[List[List[int]], List[int], torch.Tensor, Dict[str, Any]]:
        """Run 1 speculative MTP step (K draft + 1 target verify + exact rollback)."""
        k_draft = self.num_draft_tokens if num_draft_tokens is None else int(num_draft_tokens)
        k_ver = k_draft + 1
        w = len(contexts)
        scheduler = self.scheduler

        # Find matching captured buckets (reserve +1 ctx segment for out_blk[:old_t])
        m_ctx = max(
            sum(1 for b in ctx.cache_view.non_empty_blocks() if b is not ctx.output_block)
            + (1 if ctx.output_block.num_tokens > 0 else 0)
            for ctx in contexts
        )
        d_bucket = next(
            (b for (bw, bm, _), b in self._draft_graphs.items() if bw == w and bm >= m_ctx),
            None,
        )
        v_bucket = next(
            (b for (bw, bk, bm, _), b in self._verify_graphs.items() if bw == w and bk == k_ver and bm >= m_ctx),
            None,
        )
        if d_bucket is None or v_bucket is None:
            raise RuntimeError(
                f"No MTP graph bucket for W={w}, k_ver={k_ver}, m_ctx={m_ctx}. Call capture_mtp_graphs() first."
            )

        # Snapshot blocks & allocate k_ver target slots per worker
        snapshots: List[Tuple[SharedCacheBlock, int, int]] = []
        worker_new_slots: List[List[int]] = []
        worker_old_tokens: List[int] = []
        worker_ctx_only: List[List[SharedCacheBlock]] = []
        for ctx in contexts:
            out_blk = ctx.output_block
            old_t = out_blk.num_tokens
            old_p = out_blk.num_pages
            snapshots.append((out_blk, old_t, old_p))
            worker_old_tokens.append(old_t)
            ctx_only = [b for b in ctx.cache_view.non_empty_blocks() if b is not out_blk]
            worker_ctx_only.append(ctx_only)
            new_pages = scheduler._alloc_pages(out_blk.pages_needed(k_ver))
            assigned = out_blk.append_with_pages(new_pages, [0] * k_ver)
            worker_new_slots.append(assigned)

        # 1. Draft K tokens per worker entirely on-device (ZERO host sync inside loop!)
        use_dev_loop = v_bucket.draft_ids_buf is not None and v_bucket.packed_out_buf is not None
        draft_tokens: List[List[int]] = [[] for _ in range(w)]
        d_hc_cur = cur_hc.to(device=self.device, dtype=torch.bfloat16)
        if use_dev_loop:
            v_bucket.host_cur_toks.copy_(torch.as_tensor(cur_tokens, dtype=torch.int64))
            d_bucket.input_ids.copy_(v_bucket.host_cur_toks, non_blocking=True)
            v_bucket.input_ids.view(w, k_ver)[:, 0].copy_(d_bucket.input_ids)
            d_bucket.hc_in.copy_(d_hc_cur, non_blocking=True)
            # Pre-compute ALL K draft steps' metadata ONCE and push in a single H2D batch!
            # Base slots per worker contain [ctx_only..., out_blk[:old_t], new_slots[:k_draft]]
            # so every draft step simply updates qpos/soff/slen via on-device copies!
            m_d = d_bucket.max_segments
            can_prebatch = (
                v_bucket.d_all_out_loc is not None
                and m_d == v_bucket.max_ctx_segments + 1
            )
            if can_prebatch:
                # Build shared draft slots layout: per worker [ctx_only segs..., out_blk[:old_t] + new_slots[:k_draft]]
                d_slots_flat: List[int] = []
                w_seg_meta: List[List[Tuple[int, int, int]]] = []  # per worker: list of (off, len, seg_start)
                w_out_base_off: List[int] = []
                w_out_base_start: List[int] = []
                w_total_ctx: List[int] = []
                for wi, ctx in enumerate(contexts):
                    meta: List[Tuple[int, int, int]] = []
                    seg_start = 0
                    for cb in worker_ctx_only[wi]:
                        if len(meta) >= m_d - 1:
                            break
                        meta.append((len(d_slots_flat), len(cb.slots), seg_start))
                        d_slots_flat.extend(cb.slots)
                        seg_start += len(cb.slots)
                    old_t = worker_old_tokens[wi]
                    out_off = len(d_slots_flat)
                    if old_t > 0:
                        d_slots_flat.extend(ctx.output_block.slots[:old_t])
                    d_slots_flat.extend(worker_new_slots[wi][:k_draft])
                    w_seg_meta.append(meta)
                    w_out_base_off.append(out_off)
                    w_out_base_start.append(seg_start)
                    w_total_ctx.append(seg_start + old_t)
                if len(d_slots_flat) > d_bucket.max_slots:
                    raise ValueError(
                        f"Draft decode plan requires {len(d_slots_flat)} slots, exceeding bucket.max_slots={d_bucket.max_slots}"
                    )
                # Fill all K draft steps on CPU staging tensors
                h_out = v_bucket.h_all_out_loc
                h_kpos = v_bucket.h_all_kpos
                h_qpos = v_bucket.h_all_qpos
                h_soff = v_bucket.h_all_soff
                h_slen = v_bucket.h_all_slen
                h_qpos.zero_()
                h_soff.zero_()
                h_slen.zero_()
                for step in range(k_draft):
                    for wi in range(w):
                        old_t = worker_old_tokens[wi]
                        h_out[step, wi] = worker_new_slots[wi][step]
                        h_kpos[step, wi] = old_t + step
                        q_pos = w_total_ctx[wi] + step
                        seg_i = 0
                        for s_off, s_len, s_start in w_seg_meta[wi]:
                            flat = wi * m_d + seg_i
                            h_qpos[step, flat] = q_pos - s_start
                            h_soff[step, flat] = s_off
                            h_slen[step, flat] = s_len
                            seg_i += 1
                        # Last active segment attends to out_blk[:old_t + step + 1] (inclusive of new slot!)
                        flat = wi * m_d + seg_i
                        h_qpos[step, flat] = q_pos - w_out_base_start[wi]
                        h_soff[step, flat] = w_out_base_off[wi]
                        h_slen[step, flat] = old_t + step + 1
                # ONE H2D push for ALL K draft steps!
                n_ds = len(d_slots_flat)
                v_bucket.h_draft_slots[:n_ds].copy_(torch.as_tensor(d_slots_flat, dtype=torch.int32))
                d_bucket.plan.slots[:n_ds].copy_(v_bucket.h_draft_slots[:n_ds], non_blocking=True)
                v_bucket.d_all_out_loc.copy_(h_out, non_blocking=True)
                v_bucket.d_all_kpos.copy_(h_kpos, non_blocking=True)
                v_bucket.d_all_qpos.copy_(h_qpos, non_blocking=True)
                v_bucket.d_all_soff.copy_(h_soff, non_blocking=True)
                v_bucket.d_all_slen.copy_(h_slen, non_blocking=True)

                for step in range(k_draft):
                    d_bucket.plan.out_cache_loc.copy_(v_bucket.d_all_out_loc[step])
                    d_bucket.plan.key_rope_pos.copy_(v_bucket.d_all_kpos[step])
                    d_bucket.plan.sub_q_rope_pos.copy_(v_bucket.d_all_qpos[step])
                    d_bucket.plan.slot_offsets.copy_(v_bucket.d_all_soff[step])
                    d_bucket.plan.slot_lens.copy_(v_bucket.d_all_slen[step])
                    d_bucket.graph.replay()
                    next_d = d_bucket.logits_out.argmax(dim=-1)
                    if scheduler.tp_size > 1:
                        dist.broadcast(next_d, src=0, group=scheduler.tp_group.device_group)
                    v_bucket.draft_ids_buf[:, step].copy_(next_d)
                    if step + 1 < k_draft:
                        d_bucket.input_ids.copy_(next_d)
                        d_bucket.hc_in.copy_(d_bucket.hc_out)
            else:
                # Fallback path (m_d mismatch)
                base_views: List[List[Tuple[int, List[int]]]] = [
                    [(b.block_id, list(b.slots)) for b in worker_ctx_only[wi]]
                    for wi in range(w)
                ]
                for wi, ctx in enumerate(contexts):
                    old_t = worker_old_tokens[wi]
                    if old_t > 0:
                        base_views[wi].append(
                            (ctx.output_block.block_id, list(ctx.output_block.slots[:old_t]))
                        )
                for step in range(k_draft):
                    d_views = []
                    d_wslots = []
                    d_kpos = []
                    for wi, ctx in enumerate(contexts):
                        if step == 0:
                            d_views.append(base_views[wi])
                        else:
                            segs = list(base_views[wi])
                            extra = worker_new_slots[wi][:step]
                            if worker_old_tokens[wi] > 0:
                                bid, sl = segs[-1]
                                segs[-1] = (bid, sl + extra)
                            else:
                                segs.append((ctx.output_block.block_id, extra))
                            d_views.append(segs)
                        d_wslots.append(worker_new_slots[wi][step])
                        d_kpos.append(worker_old_tokens[wi] + step)
                    self._fill_draft_decode_plan(d_bucket, d_views, d_wslots, d_kpos)
                    d_bucket.graph.replay()
                    next_d = d_bucket.logits_out.argmax(dim=-1)
                    if scheduler.tp_size > 1:
                        dist.broadcast(next_d, src=0, group=scheduler.tp_group.device_group)
                    v_bucket.draft_ids_buf[:, step].copy_(next_d)
                    if step + 1 < k_draft:
                        d_bucket.input_ids.copy_(next_d)
                        d_bucket.hc_in.copy_(d_bucket.hc_out)
        else:
            d_in_toks = list(cur_tokens)
            for step in range(k_draft):
                d_bucket.input_ids.copy_(torch.tensor(d_in_toks, dtype=torch.int64), non_blocking=True)
                d_bucket.hc_in.copy_(d_hc_cur, non_blocking=True)
                d_views = []
                d_wslots = []
                d_kpos = []
                for wi, ctx in enumerate(contexts):
                    prev_segs: List[Tuple[int, List[int]]] = [
                        (b.block_id, list(b.slots)) for b in worker_ctx_only[wi]
                    ]
                    prev_out_len = worker_old_tokens[wi] + step
                    if prev_out_len > 0:
                        prev_segs.append(
                            (ctx.output_block.block_id, list(ctx.output_block.slots[:prev_out_len]))
                        )
                    d_views.append(prev_segs)
                    slot_pos = worker_new_slots[wi][step]
                    d_wslots.append(slot_pos)
                    d_kpos.append(prev_out_len)
                self._fill_draft_decode_plan(d_bucket, d_views, d_wslots, d_kpos)
                d_bucket.graph.replay()
                next_d = d_bucket.logits_out.argmax(dim=-1)
                if scheduler.tp_size > 1:
                    dist.broadcast(next_d, src=0, group=scheduler.tp_group.device_group)
                d_in_toks = [int(x) for x in next_d.tolist()]
                d_hc_cur = d_bucket.hc_out
                for wi in range(w):
                    draft_tokens[wi].append(d_in_toks[wi])

        # 2. Seed target verify GDN & PLE states on context change; snapshot PLE for rollback
        has_ple = v_bucket.ple_stub_backend is not None
        ple_ng_snap = None
        ple_cv_snap = None
        if has_ple:
            from sglang.srt.mem_cache.ple_state_pool import NGRAM_PART, SHORT_CONV_PART

            router = scheduler.kv_pool.layer_router
            ngram_pool = router.part_view(NGRAM_PART)
            conv_pool = router.part_view(SHORT_CONV_PART)

        for wi, ctx in enumerate(contexts):
            out_blk = ctx.output_block
            ctx_only = worker_ctx_only[wi]
            all_ctx = ctx.cache_view.non_empty_blocks()
            expected_sig = (
                tuple(b.block_id for b in all_ctx),
                out_blk.block_id,
                worker_old_tokens[wi],
            )
            if v_bucket.gdn_worker_sigs[wi] != expected_sig:
                write_in_ctx = any(b is out_blk for b in all_ctx)
                for lid, _, _, _, _, _, cdtype in scheduler._gdn_layer_specs:
                    chain = [
                        (b.linear_affine[lid][0].to(self.device), b.linear_affine[lid][1].to(self.device))
                        for b in ctx_only
                        if lid in b.linear_affine
                    ]
                    if lid in out_blk.linear_affine:
                        wa, wb = out_blk.linear_affine[lid]
                        chain.append((wa.to(self.device), wb.to(self.device)))
                    if chain:
                        v_bucket.gdn_states[lid][wi].copy_(fold_gdn_affine_chain(chain).squeeze(0))
                    else:
                        v_bucket.gdn_states[lid][wi].zero_()
                    c_src = out_blk.linear_conv_state.get(lid)
                    if c_src is None:
                        for b in reversed(ctx_only):
                            if lid in b.linear_conv_state:
                                c_src = b.linear_conv_state[lid]
                                break
                    if c_src is not None:
                        v_bucket.gdn_conv_states[lid][wi].copy_(c_src.to(self.device, cdtype).t())
                    else:
                        v_bucket.gdn_conv_states[lid][wi].zero_()
                if has_ple:
                    slot_idx = torch.tensor([wi + 1], dtype=torch.long, device=self.device)
                    if ngram_pool.enabled:
                        src_ng = out_blk.ple_ngram_state
                        if src_ng is None:
                            for b in reversed(ctx_only):
                                if b.ple_ngram_state is not None:
                                    src_ng = b.ple_ngram_state
                                    break
                        if src_ng is not None:
                            ngram_pool.set_context(slot_idx, src_ng.unsqueeze(0))
                        else:
                            ngram_pool.reset_slots(slot_idx)
                    if conv_pool.enabled:
                        src_cv = out_blk.ple_short_conv_state
                        if src_cv is None:
                            for b in reversed(ctx_only):
                                if b.ple_short_conv_state is not None:
                                    src_cv = b.ple_short_conv_state
                                    break
                        if src_cv is not None:
                            conv_pool.conv_state[:, wi + 1].copy_(
                                src_cv.to(conv_pool.conv_state.device, conv_pool.conv_state.dtype)
                            )
                        else:
                            conv_pool.reset_slots(slot_idx)

        if has_ple:
            if ngram_pool.enabled:
                if v_bucket.ple_ng_snap is not None:
                    v_bucket.ple_ng_snap.copy_(ngram_pool.context[1 : w + 1])
                    ple_ng_snap = v_bucket.ple_ng_snap
                else:
                    ple_ng_snap = ngram_pool.context[1 : w + 1].clone()
            if conv_pool.enabled:
                if v_bucket.ple_cv_snap is not None:
                    v_bucket.ple_cv_snap.copy_(conv_pool.conv_state[:, 1 : w + 1])
                    ple_cv_snap = v_bucket.ple_cv_snap
                else:
                    ple_cv_snap = conv_pool.conv_state[:, 1 : w + 1].clone()

        # 3. Populate target verify graph inputs
        n_q = w * k_ver
        m_ctx_b = v_bucket.max_ctx_segments
        verify_ids_flat: List[int] = []
        out_loc_flat: List[int] = []
        kpos_flat: List[int] = []
        self_slots_flat: List[int] = []
        self_qpos_flat: List[int] = []
        all_ctx_slots: List[int] = []
        ctx_qpos_flat = [0] * (n_q * m_ctx_b)
        ctx_soff_flat = [0] * (n_q * m_ctx_b)
        ctx_slen_flat = [0] * (n_q * m_ctx_b)
        row = 0
        for wi, ctx in enumerate(contexts):
            if not use_dev_loop:
                cand = [cur_tokens[wi]] + draft_tokens[wi]
                verify_ids_flat.extend(cand)
            out_loc_flat.extend(worker_new_slots[wi])
            old_t = worker_old_tokens[wi]
            # Context segments: all other non-empty blocks PLUS already-accepted out_blk[:old_t]!
            ctx_segs: List[List[int]] = [list(cb.slots) for cb in worker_ctx_only[wi]]
            if old_t > 0:
                ctx_segs.append(list(ctx.output_block.slots[:old_t]))
            ctx_total = sum(len(s) for s in ctx_segs)
            # Deduplicate context slots per worker: append once and reuse offsets across k_ver rows.
            seg_meta: List[Tuple[int, int, int]] = []
            seg_start = 0
            for seg_slots in ctx_segs[:m_ctx_b]:
                seg_meta.append((len(all_ctx_slots), len(seg_slots), seg_start))
                all_ctx_slots.extend(seg_slots)
                seg_start += len(seg_slots)
            for s_i in range(k_ver):
                kpos_flat.append(old_t + s_i)
                self_slots_flat.append(worker_new_slots[wi][s_i])
                self_qpos_flat.append(old_t + s_i)
                abs_q_pos = ctx_total + s_i
                for seg_i, (s_off, s_len, s_start) in enumerate(seg_meta):
                    flat = row * m_ctx_b + seg_i
                    ctx_qpos_flat[flat] = abs_q_pos - s_start
                    ctx_soff_flat[flat] = s_off
                    ctx_slen_flat[flat] = s_len
                row += 1

        if len(all_ctx_slots) > v_bucket.max_slots:
            raise ValueError(
                f"Verify plan requires {len(all_ctx_slots)} slots, exceeding v_bucket.max_slots={v_bucket.max_slots}"
            )

        if use_dev_loop:
            v_bucket.input_ids.view(w, k_ver)[:, 1:].copy_(v_bucket.draft_ids_buf)
            v_bucket.host_out_loc.copy_(torch.as_tensor(out_loc_flat, dtype=torch.long))
            v_bucket.host_kpos.copy_(torch.as_tensor(kpos_flat, dtype=torch.int32))
            v_bucket.host_self_slots.copy_(torch.as_tensor(self_slots_flat, dtype=torch.int32))
            v_bucket.host_ctx_qpos.copy_(torch.as_tensor(ctx_qpos_flat, dtype=torch.int32))
            v_bucket.host_ctx_soff.copy_(torch.as_tensor(ctx_soff_flat, dtype=torch.int32))
            v_bucket.host_ctx_slen.copy_(torch.as_tensor(ctx_slen_flat, dtype=torch.int32))
            v_bucket.plan.out_cache_loc.copy_(v_bucket.host_out_loc, non_blocking=True)
            v_bucket.plan.key_rope_pos.copy_(v_bucket.host_kpos, non_blocking=True)
            v_bucket.plan.self_req_slots.copy_(v_bucket.host_self_slots, non_blocking=True)
            v_bucket.plan.self_q_rope_pos.copy_(v_bucket.host_kpos, non_blocking=True)
            v_bucket.plan.sub_q_rope_pos.copy_(v_bucket.host_ctx_qpos, non_blocking=True)
            v_bucket.plan.slot_offsets.copy_(v_bucket.host_ctx_soff, non_blocking=True)
            v_bucket.plan.slot_lens.copy_(v_bucket.host_ctx_slen, non_blocking=True)
            if all_ctx_slots:
                n_sl = len(all_ctx_slots)
                v_bucket.host_slots[:n_sl].copy_(torch.as_tensor(all_ctx_slots, dtype=torch.int32))
                v_bucket.plan.slots[:n_sl].copy_(v_bucket.host_slots[:n_sl], non_blocking=True)
        else:
            v_bucket.input_ids.copy_(torch.tensor(verify_ids_flat, dtype=torch.int64), non_blocking=True)
            v_bucket.plan.out_cache_loc.copy_(torch.tensor(out_loc_flat, dtype=torch.long), non_blocking=True)
            v_bucket.plan.key_rope_pos.copy_(torch.tensor(kpos_flat, dtype=torch.int32), non_blocking=True)
            v_bucket.plan.self_req_slots.copy_(torch.tensor(self_slots_flat, dtype=torch.int32), non_blocking=True)
            v_bucket.plan.self_q_rope_pos.copy_(torch.tensor(self_qpos_flat, dtype=torch.int32), non_blocking=True)
            v_bucket.plan.sub_q_rope_pos.copy_(torch.tensor(ctx_qpos_flat, dtype=torch.int32), non_blocking=True)
            v_bucket.plan.slot_offsets.copy_(torch.tensor(ctx_soff_flat, dtype=torch.int32), non_blocking=True)
            v_bucket.plan.slot_lens.copy_(torch.tensor(ctx_slen_flat, dtype=torch.int32), non_blocking=True)
            if all_ctx_slots:
                v_bucket.plan.slots[: len(all_ctx_slots)].copy_(
                    torch.tensor(all_ctx_slots, dtype=torch.int32), non_blocking=True
                )

        # 4. Replay target verify NPU Graph (runs immediately back-to-back after draft!)
        v_bucket.graph.replay()

        # 5. SINGLE D2H sync: fetch verify preds + draft tokens together
        ver_logits = v_bucket.logits_out.view(w, k_ver, -1)
        preds = ver_logits.argmax(dim=-1)  # [W, k_ver] int64
        if scheduler.tp_size > 1:
            dist.broadcast(preds, src=0, group=scheduler.tp_group.device_group)
        if use_dev_loop:
            v_bucket.packed_out_buf[:, :k_ver].copy_(preds)
            v_bucket.packed_out_buf[:, k_ver:].copy_(v_bucket.draft_ids_buf)
            packed_cpu = v_bucket.packed_out_buf.tolist()
            preds_cpu = [row[:k_ver] for row in packed_cpu]
            draft_tokens = [row[k_ver:] for row in packed_cpu]
        else:
            preds_cpu = preds.tolist()

        accepted_per_w: List[List[int]] = []
        next_tokens: List[int] = []
        hc_indices: List[int] = []
        total_accepted_draft = 0

        for wi, ctx in enumerate(contexts):
            out_blk, old_t, old_p = snapshots[wi]
            n_acc = 1  # token 0 (cur_tokens[wi]) is always accepted
            cand = [cur_tokens[wi]] + draft_tokens[wi]
            for s_i in range(k_draft):
                if preds_cpu[wi][s_i] == draft_tokens[wi][s_i]:
                    n_acc += 1
                else:
                    break
            total_accepted_draft += n_acc - 1
            accepted_seq = cand[:n_acc]
            # Write accepted tokens into block & truncate rejected KV tail
            for s_i in range(n_acc):
                out_blk.token_ids[old_t + s_i] = accepted_seq[s_i]
            if n_acc < k_ver:
                keep_pages = (old_t + n_acc + out_blk.page_size - 1) // out_blk.page_size
                freed = out_blk.truncate_to(old_t + n_acc, max(old_p, keep_pages))
                scheduler._free_pages(freed)
                # Roll back GDN state & conv state to exact accepted step
                if v_bucket.gdn_states_stacked is not None:
                    # 2 contiguous DMA copies instead of 60 separate launches! (1.44 ms -> ~0.08 ms)
                    v_bucket.gdn_states_stacked[:, wi].copy_(v_bucket.gdn_hist_stacked[n_acc - 1, :, wi])
                    v_bucket.conv_states_stacked[:, wi].copy_(v_bucket.conv_hist_stacked[n_acc - 1, :, wi])
                else:
                    for lid in v_bucket.gdn_states:
                        v_bucket.gdn_states[lid][wi].copy_(v_bucket.gdn_state_hist[lid][n_acc - 1, wi])
                        v_bucket.gdn_conv_states[lid][wi].copy_(v_bucket.conv_state_hist[lid][n_acc - 1, wi])
                # Roll back PLE n-gram tail & conv state
                if has_ple:
                    if ple_ng_snap is not None:
                        hist = ple_ng_snap[wi]
                        combined = torch.cat(
                            [hist, torch.tensor(accepted_seq, dtype=hist.dtype, device=hist.device)],
                            dim=0,
                        )
                        ngram_pool.context[wi + 1].copy_(combined[-hist.shape[0] :])
                    if ple_cv_snap is not None:
                        conv_pool.conv_state[:, wi + 1].copy_(ple_cv_snap[:, wi])

            bonus_tok = preds_cpu[wi][n_acc - 1]
            accepted_per_w.append(accepted_seq)
            next_tokens.append(bonus_tok)
            hc_indices.append(wi * k_ver + (n_acc - 1))
            v_bucket.gdn_worker_sigs[wi] = (
                tuple(b.block_id for b in ctx.cache_view.non_empty_blocks()),
                out_blk.block_id,
                out_blk.num_tokens,
            )

        if v_bucket.hc_indices_buf is not None:
            if v_bucket.host_hc_indices is not None:
                v_bucket.host_hc_indices.copy_(torch.as_tensor(hc_indices, dtype=torch.long))
                v_bucket.hc_indices_buf.copy_(v_bucket.host_hc_indices, non_blocking=True)
            else:
                v_bucket.hc_indices_buf.copy_(torch.tensor(hc_indices, dtype=torch.long), non_blocking=True)
            next_hc = v_bucket.hc_out[v_bucket.hc_indices_buf].clone()
        else:
            next_hc = v_bucket.hc_out[torch.tensor(hc_indices, dtype=torch.long, device=self.device)].clone()
        stats = {
            "num_workers": w,
            "k_draft": k_draft,
            "accepted_draft": total_accepted_draft,
            "mean_accepted_per_step": (w + total_accepted_draft) / w,
            "accept_rate": total_accepted_draft / (w * k_draft) if k_draft > 0 else 0.0,
        }
        return accepted_per_w, next_tokens, next_hc, stats
