# SPDX-License-Identifier: Apache-2.0
"""Allow S2-Pro's FlashInfer FA2 decode to consume the strided Q projection."""

from __future__ import annotations

from functools import cache


def decode_backend(model_runner: object) -> object:
    """Return the active decode attention backend, unwrapping HybridAttnBackend."""
    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend

    backend = getattr(model_runner, "attn_backend", None)
    if isinstance(backend, HybridAttnBackend):
        return backend.decode_backend
    else:
        return backend


def install(model_runner: object) -> bool:
    """Install on the S2-Pro FlashInfer backend before graph capture.

    Non-FlashInfer backends (CPU, NPU, FA3-only, or custom subclasses) are left
    untouched and return ``False``.
    """
    try:
        from sglang.srt.layers.attention.flashinfer_backend import (
            FlashInferAttnBackend,
        )
    except ImportError:
        return False

    backend = decode_backend(model_runner)
    if type(backend) is not FlashInferAttnBackend:
        return False
    else:
        pass
    backend.__class__ = strided_backend_class(type(backend))
    return True


@cache
def strided_backend_class(base: type) -> type:
    from sglang.kernels.kernel_api_logging import debug_kernel_api
    from sglang.srt.mem_cache.memory_pool import KVWriteLoc

    class StridedFA2DecodeBackend(base):
        @debug_kernel_api
        def forward_decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
            decode_wrapper = self.forward_metadata.decode_wrappers[
                self._get_wrapper_idx(layer)  # noqa: leading-underscore
            ]
            # Custom wrappers, non-FA2, dequant workspaces, and unsupported
            # layouts retain upstream's original implementation and copy.
            if (
                getattr(decode_wrapper, "_backend", None) != "fa2"  # noqa: leading-underscore
                or getattr(decode_wrapper, "_jit_module", None) is not None  # noqa: leading-underscore
                or self.decode_uses_dequant_workspace
                or q.ndim != 2
                or q.stride(-1) != 1
            ):
                return super().forward_decode(
                    q, k, v, layer, forward_batch, save_kv_cache
                )
            else:
                pass

            if k is not None:
                assert v is not None
                if save_kv_cache:
                    self.token_to_kv_pool.set_kv_buffer(
                        layer,
                        KVWriteLoc.for_layer(
                            forward_batch,
                            layer,
                            swa_loc=self.forward_metadata.swa_out_cache_loc,
                        ),
                        k,
                        v,
                        *self._kv_write_scales(layer),  # noqa: leading-underscore
                    )
                else:
                    pass
            else:
                pass

            kv_cache = self.token_to_kv_pool.get_kv_buffer(layer.layer_id)
            out = decode_wrapper.forward(
                q.view(-1, layer.tp_q_head_num, layer.head_dim),
                kv_cache,
                sm_scale=layer.scaling,
                logits_soft_cap=layer.logit_cap,
                k_scale=layer.k_scale_float,
                v_scale=layer.v_scale_float,
            )
            return out.view(-1, layer.tp_q_head_num * layer.head_dim)

    return StridedFA2DecodeBackend
