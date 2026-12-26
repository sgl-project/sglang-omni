from __future__ import annotations

import atexit
import json
import shutil
import tempfile
from pathlib import Path

from sglang.kernels.ops.mamba.triton_ops import (
    initialize_mamba_selective_state_update_backend,
)
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils import cpu_has_amx_support
from transformers import AutoTokenizer

from sglang_omni.model_runner.model_worker import ModelWorker
from sglang_omni.models.nemotron_voicechat.duplex_config import CONTEXT_LENGTH
from sglang_omni.models.nemotron_voicechat.hf_config import (
    VOICECHAT_MODEL_ARCH_OVERRIDE,
    NemotronVoiceChatConfig,
    register_voicechat_hf_config,
)
from sglang_omni.models.nemotron_voicechat.model_runner import (
    NemotronVoiceChatModelRunner,
)
from sglang_omni.models.nemotron_voicechat.request_builders import (
    SYSTEM_PROMPT,
    apply_talker_result,
    apply_thinker_result,
    build_talker_request,
    build_thinker_request,
    talker_stream_output_builder,
    thinker_stream_output_builder,
)
from sglang_omni.models.nemotron_voicechat.talker import TALKER_ARCH
from sglang_omni.models.nemotron_voicechat.talker_model_runner import (
    NemotronVoiceChatTalkerModelRunner,
)
from sglang_omni.models.nemotron_voicechat.talker_scheduler import (
    NemotronTalkerScheduler,
)
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.scheduling.engine_factory import (
    GenerationDefaults,
    SchedulerExtras,
    TtsEngineBuilder,
)
from sglang_omni.scheduling.omni_scheduler import OmniScheduler
from sglang_omni.scheduling.sglang_backend.request_data import SGLangARRequestData
from sglang_omni.scheduling.stage_kv_budget import peek_stage_kv_cache_bytes
from sglang_omni.utils.gpu_compat import get_visible_gpu_sm_version
from sglang_omni.vendor.sglang.server_args import override_server_args

if current_platform.is_cpu():
    from sglang_omni.models.nemotron_voicechat.cpu_mamba import (
        VoiceChatCPUMamba2Backend,
    )
else:
    pass

TALKER_SPEAKER = "Aria"
TALKER_PROMPT_FRAMES = 37
TALKER_PLACEHOLDER_VOCAB = 8


def shim_dir(name: str, source: Path) -> Path:
    source = source.resolve()
    shim = Path(tempfile.mkdtemp(prefix=f"sglang-omni-{name}-"))
    atexit.register(shutil.rmtree, shim, ignore_errors=True)
    for entry in source.iterdir():
        if entry.name != "config.json":
            (shim / entry.name).symlink_to(entry)
        else:
            pass
    return shim


def talker_config(source: Path) -> dict:
    speech = json.loads((source / "config.json").read_text())["model"][
        "speech_generation"
    ]["model"]
    backbone = speech["tts_config"]["backbone_config"]
    return {
        "model_type": "gemma3_text",
        "architectures": [TALKER_ARCH],
        "hidden_size": backbone["hidden_size"],
        "intermediate_size": backbone["intermediate_size"],
        "num_hidden_layers": backbone["num_hidden_layers"],
        "num_attention_heads": backbone["num_attention_heads"],
        "num_key_value_heads": backbone["num_key_value_heads"],
        "head_dim": backbone["head_dim"],
        "sliding_window": backbone["sliding_window"],
        "attention_dropout": 0.0,
        "vocab_size": TALKER_PLACEHOLDER_VOCAB,
        "torch_dtype": "bfloat16",
        "nemotron_speech": {
            "tts_config": speech["tts_config"],
            "codec_config": speech["codec_config"],
            "inference_top_p_or_k": speech["inference_top_p_or_k"],
            "inference_noise_scale": speech["inference_noise_scale"],
            "inference_force_speech_silence_on_eos": speech[
                "inference_force_speech_silence_on_eos"
            ],
            "tokenizer_name": speech["tts_config"]["cas_config"][
                "pretrained_tokenizer_name"
            ],
            "bos_token": speech.get("bos_token"),
            "eos_token": speech.get("eos_token"),
            "pad_token": speech.get("pad_token"),
            "text_vocab_size": 131072,
            "char_vocab_size": 256,
            "speaker": TALKER_SPEAKER,
            "prompt_frames": TALKER_PROMPT_FRAMES,
        },
    }


class VoiceChatEngineBuilder(TtsEngineBuilder[SGLangARRequestData]):
    scheduler_class: type
    # note (Lushali): thinker decode graphs flip greedy text where bf16 logits
    # tie, so only the talker captures by default, and only on CUDA and XPU where
    # it was validated; engine.disable_cuda_graph overrides either way.
    disable_cuda_graph = True

    def __init__(self, *, max_running_requests: int = 1) -> None:
        self.max_running_requests = max_running_requests

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults: GenerationDefaults = {
            "disable_cuda_graph": self.disable_cuda_graph
            or not (current_platform.is_cuda() or current_platform.is_xpu()),
            "disable_overlap_schedule": True,
            "disable_radix_cache": True,
            "enable_torch_compile": False,
            "max_running_requests": self.max_running_requests,
            "chunked_prefill_size": -1,
            "dtype": dtype,
            "trust_remote_code": False,
        }
        return defaults

    def adjust_overrides(self, overrides: dict[str, object]) -> None:
        if (
            current_platform.is_cpu()
            and overrides.get("max_total_tokens") is None
            and peek_stage_kv_cache_bytes() is None
        ):
            overrides["max_total_tokens"] = (
                int(overrides["max_running_requests"]) * self.context_length
            )
        else:
            pass

    def validate_before_infrastructure(self, server_args: ServerArgs) -> None:
        if not current_platform.is_cpu():
            return
        elif not cpu_has_amx_support():
            raise ValueError(
                "VoiceChat on CPU requires an Intel Xeon with AMX: SGLang's CPU "
                "convolution reads weights that only AMX loading packs."
            )
        elif resolved_view(server_args).dtype != "bfloat16":
            raise ValueError(
                "VoiceChat on CPU requires bfloat16 engines because SGLang's CPU "
                "convolution and RMSNorm kernels have no float32 path. Set dtype=bfloat16."
            )
        else:
            pass

    def setup_model(self, *, model_worker, checkpoint_dir, device, gpu_id, server_args):
        del model_worker, checkpoint_dir, device, gpu_id, server_args

    def make_scheduler(self, **kwargs):
        extra = (
            kwargs.pop("extra_scheduler_kwargs", None) or self.extra_scheduler_kwargs()
        )
        return self.scheduler_class(
            tp_worker=kwargs.pop("model_worker"),
            abort_callback=self.make_abort_callback(),
            request_finished_callback=self.make_request_finished_callback(),
            **kwargs,
            **extra,
        )


class NemotronVoiceChatEngineBuilder(VoiceChatEngineBuilder):
    model_name = "nemotron-voicechat"
    context_length = CONTEXT_LENGTH
    scheduler_class = OmniScheduler

    def __init__(
        self, *, max_running_requests: int = 1, system_prompt: str = SYSTEM_PROMPT
    ) -> None:
        super().__init__(max_running_requests=max_running_requests)
        self.model_arch_override = VOICECHAT_MODEL_ARCH_OVERRIDE
        self.source: Path | None = None
        self.system_prompt = system_prompt

    def resolve_checkpoint(self, model_path):
        source = Path(resolve_model_path(model_path))
        self.source = source
        shim = shim_dir("voicechat", source)
        config = NemotronVoiceChatConfig.from_dict(
            json.loads((source / "config.json").read_text())
        )
        (shim / "config.json").write_text(config.to_json_string())
        return str(shim)

    def prompt_tokens(self) -> tuple[list[int], int]:
        """The instruction a conversation opens with, and the padding id.

        Which token means begin, end and pad is the checkpoint's to say — the
        three are easy to confuse here, since this tokenizer's padding token is
        the frame-locked silence marker rather than anything called "pad".
        """
        stt = json.loads((self.source / "config.json").read_text())["model"]["stt"][
            "model"
        ]
        tokenizer_name = stt.get("pretrained_llm", "nvidia/NVIDIA-Nemotron-Nano-9B-v2")
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except OSError as exc:
            raise OSError(
                f"Failed to load Thinker tokenizer from {tokenizer_name!r}. "
                "Check the path or Hub access. "
                "For offline use, download the tokenizer files first."
            ) from exc
        ident = tokenizer.convert_tokens_to_ids
        prompt = [
            ident(stt.get("bos_token", "<s>")),
            *tokenizer.encode(self.system_prompt, add_special_tokens=False),
            ident(stt.get("eos_token", "</s>")),
        ]
        return prompt, ident(stt.get("pad_token", "<SPECIAL_12>"))

    def pre_infra_setup(self, checkpoint_dir):
        del checkpoint_dir
        register_voicechat_hf_config()

    def customize_server_args(self, server_args):
        initialize_mamba_selective_state_update_backend(server_args)

    def setup_model(
        self,
        *,
        model_worker: ModelWorker,
        checkpoint_dir: str,
        device: str,
        gpu_id: int,
        server_args: ServerArgs,
    ) -> None:
        if current_platform.is_cpu():
            model_runner = model_worker.model_runner
            mamba_backend = VoiceChatCPUMamba2Backend(model_runner)
            model_runner.attn_backend.linear_attn_backend = mamba_backend
            model_runner.attn_backend.attn_backend_list[1] = mamba_backend
        else:
            pass

    def make_model_runner(self, model_worker, output_proc):
        return NemotronVoiceChatModelRunner(model_worker, output_proc)

    def make_adapters(self, model):
        vocab_size = int(model.llm.config.vocab_size)

        prompt_token_ids, pad_token_id = self.prompt_tokens()
        self.model_runner_pad_id = pad_token_id

        def build(payload):
            return build_thinker_request(
                payload,
                vocab_size=vocab_size,
                prompt_token_ids=prompt_token_ids,
                pad_token_id=pad_token_id,
            )

        return build, apply_thinker_result

    def extra_scheduler_kwargs(self) -> SchedulerExtras[SGLangARRequestData]:
        return {"stream_output_builder": thinker_stream_output_builder}


class NemotronVoiceChatTalkerEngineBuilder(VoiceChatEngineBuilder):
    model_name = "nemotron-voicechat-talker"
    context_length = CONTEXT_LENGTH
    scheduler_class = NemotronTalkerScheduler
    disable_cuda_graph = False

    def __init__(
        self, *, max_running_requests: int = 1, context_length: int | None = None
    ) -> None:
        super().__init__(max_running_requests=max_running_requests)
        self.model_arch_override = TALKER_ARCH
        if context_length is not None:
            self.context_length = int(context_length)
        else:
            pass

    def generation_defaults(self, *, dtype: str) -> GenerationDefaults:
        defaults = super().generation_defaults(dtype=dtype)
        if current_platform.is_cuda() and get_visible_gpu_sm_version(self.gpu_id) != 90:
            defaults["attention_backend"] = "triton"
        elif current_platform.is_cpu():
            # SGLang's AMX attention needs a head width divisible by 32; the talker's is 72.
            defaults["attention_backend"] = "torch_native"
        else:
            pass
        return defaults

    def customize_server_args(self, server_args):
        # note (ratish): the talker's Gemma3 config would split its pool into window and full KV; it keeps one full pool.
        override_server_args(
            server_args,
            "sglang_omni.nemotron_voicechat.talker_kv",
            disable_hybrid_swa_memory=True,
        )

    def resolve_checkpoint(self, model_path):
        source = Path(resolve_model_path(model_path))
        shim = shim_dir("voicechat-talker", source)
        (shim / "config.json").write_text(json.dumps(talker_config(source)))
        return str(shim)

    def make_model_runner(self, model_worker, output_proc):
        return NemotronVoiceChatTalkerModelRunner(model_worker, output_proc)

    def make_adapters(self, model):
        vocab_size = int(model.config.vocab_size)
        prompt_frames = int(model.audio_prompt_latent.shape[0])

        def build(payload):
            return build_talker_request(
                payload, vocab_size=vocab_size, prompt_frames=prompt_frames
            )

        return build, apply_talker_result

    def extra_scheduler_kwargs(self) -> SchedulerExtras[SGLangARRequestData]:
        return {"stream_output_builder": talker_stream_output_builder}
