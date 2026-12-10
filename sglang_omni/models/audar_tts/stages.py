# SPDX-License-Identifier: Apache-2.0
"""Stage factories for Audar-TTS-V1 Turbo."""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING

import torch
from transformers import AutoFeatureExtractor, FeatureExtractionMixin, Wav2Vec2BertModel

if TYPE_CHECKING:
    from neucodec import NeuCodec
else:
    pass

from sglang_omni.models.audar_tts.payload_types import AudarTTSState
from sglang_omni.models.audar_tts.protocol import (
    TARGET_CODES_END,
    build_prompt,
    parse_speech_codes,
)
from sglang_omni.models.audar_tts.request_builders import build_audar_state
from sglang_omni.models.weight_loader import resolve_model_path
from sglang_omni.platforms import current_platform
from sglang_omni.preprocessing.audio import AudioMediaIO
from sglang_omni.preprocessing.cache_key import hash_bytes, reference_path_cache_key
from sglang_omni.proto import StagePayload
from sglang_omni.scheduling.pipeline_state import build_usage
from sglang_omni.scheduling.pipeline_state import load_state as load_pipeline_state
from sglang_omni.scheduling.pipeline_state import store_state as store_pipeline_state
from sglang_omni.scheduling.reference_encoder import (
    ReferenceEncodeKey,
    ReferenceEncodeService,
    TensorReferenceEncodeHook,
)
from sglang_omni.scheduling.simple_scheduler import SimpleScheduler
from sglang_omni.utils.audio_payload import audio_waveform_payload

DEFAULT_GGUF_FILENAME = "Audar-TTS-V1-Turbo-Q4_K_M.gguf"
DEFAULT_CODEC_MODEL = "neuphonic/neucodec"
DEFAULT_CODEC_W2V_MODEL = "facebook/w2v-bert-2.0"
REFERENCE_SAMPLE_RATE = 16000
OUTPUT_SAMPLE_RATE = 24000
MIN_REFERENCE_SECONDS = 5.0
MAX_REFERENCE_SECONDS = 15.0
XPU_WARMUP_PROMPT_TOKENS = 256  # measured on Arc Pro B60
logger = logging.getLogger(__name__)
_AUDAR_TTS_EXTRA_ERROR = "Audar-TTS requires the 'audar-tts' optional dependencies"
llama_cpp: ModuleType | None = None
llama_cpp_ggml: ModuleType | None = None


def load_neucodec() -> type[NeuCodec]:
    try:
        from neucodec import NeuCodec
    except ImportError as exc:
        raise RuntimeError(_AUDAR_TTS_EXTRA_ERROR) from exc
    else:
        pass
    return NeuCodec


def load_llama_cpp() -> ModuleType:
    global llama_cpp
    if llama_cpp is None:
        try:
            import llama_cpp
        except ImportError as exc:
            raise RuntimeError(_AUDAR_TTS_EXTRA_ERROR) from exc
        else:
            pass
    else:
        pass
    return llama_cpp


def load_llama_cpp_ggml() -> ModuleType:
    global llama_cpp_ggml
    if llama_cpp_ggml is None:
        try:
            from llama_cpp import _ggml as llama_cpp_ggml
        except ImportError as exc:
            raise RuntimeError(_AUDAR_TTS_EXTRA_ERROR) from exc
        else:
            pass
    else:
        pass
    return llama_cpp_ggml


CODEC_HOP_LENGTH = 480
_local_codec_construction_lock = threading.Lock()


class LocalFeatureExtractorLoader:
    def __init__(
        self,
        model_class: type[AutoFeatureExtractor],
        local_path: Path,
    ) -> None:
        self.model_class = model_class
        self.local_path = local_path

    def from_pretrained(self, model_name_or_path: str) -> FeatureExtractionMixin:
        if model_name_or_path == DEFAULT_CODEC_W2V_MODEL:
            return self.model_class.from_pretrained(
                str(self.local_path),
                local_files_only=True,
            )
        else:
            return self.model_class.from_pretrained(model_name_or_path)


class LocalW2VModelLoader:
    def __init__(
        self,
        model_class: type[Wav2Vec2BertModel],
        local_path: Path,
    ) -> None:
        self.model_class = model_class
        self.local_path = local_path

    def from_pretrained(
        self,
        model_name_or_path: str,
        *,
        output_hidden_states: bool,
    ) -> Wav2Vec2BertModel:
        if model_name_or_path == DEFAULT_CODEC_W2V_MODEL:
            return self.model_class.from_pretrained(
                str(self.local_path),
                output_hidden_states=output_hidden_states,
                local_files_only=True,
            )
        else:
            return self.model_class.from_pretrained(
                model_name_or_path,
                output_hidden_states=output_hidden_states,
            )


@dataclass(frozen=True)
class ReferenceInput:
    source_kind: str
    source: str | bytes
    media_type: str | None = None


@lru_cache(maxsize=None)
def load_codec(
    model: str,
    revision: str,
    device: str,
    codec_w2v_model_path: str | None = None,
) -> NeuCodec:
    NeuCodec = load_neucodec()
    local_codec_dir = Path(model).expanduser()
    is_local = local_codec_dir.is_dir()
    weights_path: Path | None = None
    w2v_path: Path | None = None
    if is_local:
        local_codec_dir = resolve_model_path(str(local_codec_dir))
        weights_path = local_codec_dir / "pytorch_model.bin"
        requested_w2v_path = Path(
            codec_w2v_model_path or DEFAULT_CODEC_W2V_MODEL
        ).expanduser()
        try:
            w2v_path = resolve_model_path(
                str(requested_w2v_path),
                local_files_only=True,
            )
        except (OSError, TypeError, ValueError) as exc:
            raise FileNotFoundError(
                "A local NeuCodec directory requires a resolvable W2V snapshot; "
                f"set codec_w2v_model_path explicitly: {requested_w2v_path}"
            ) from exc
        if not weights_path.is_file() or not w2v_path.is_dir():
            raise FileNotFoundError(
                "A local NeuCodec directory needs pytorch_model.bin and a "
                f"resolvable W2V snapshot: {local_codec_dir}, {w2v_path}"
            )
        else:
            pass
    else:
        pass

    with _local_codec_construction_lock:
        if is_local:
            import neucodec.model as neucodec_model

            assert w2v_path is not None
            feature_extractor_class = neucodec_model.AutoFeatureExtractor
            w2v_model_class = neucodec_model.Wav2Vec2BertModel
            neucodec_model.AutoFeatureExtractor = LocalFeatureExtractorLoader(
                feature_extractor_class, w2v_path
            )
            neucodec_model.Wav2Vec2BertModel = LocalW2VModelLoader(
                w2v_model_class, w2v_path
            )
            try:
                codec = NeuCodec(OUTPUT_SAMPLE_RATE, CODEC_HOP_LENGTH)
            finally:
                neucodec_model.AutoFeatureExtractor = feature_extractor_class
                neucodec_model.Wav2Vec2BertModel = w2v_model_class
        else:
            codec = NeuCodec.from_pretrained(model, revision=revision)

    if is_local:
        assert weights_path is not None
        state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
        codec.load_state_dict(state_dict, strict=False)
    else:
        pass
    return codec.eval().to(device)


@lru_cache(maxsize=None)
def codec_lock(model: str, revision: str, device: str) -> threading.Lock:
    return threading.Lock()


def normalize_reference(raw_input: object) -> ReferenceInput:
    if not isinstance(raw_input, dict):
        raise TypeError("Audar-TTS reference input must be a dict")
    else:
        pass
    if raw_input.get("audio_path") is not None:
        return ReferenceInput("path", str(raw_input["audio_path"]))
    else:
        pass
    if raw_input.get("bytes") is not None:
        return ReferenceInput("bytes", bytes(raw_input["bytes"]))
    else:
        pass
    data = raw_input.get("base64") or raw_input.get("data")
    if data is not None:
        return ReferenceInput(
            "base64", str(data), str(raw_input.get("media_type") or "audio/wav")
        )
    else:
        pass
    raise ValueError("Audar-TTS reference input has no audio payload")


def reference_key(item: ReferenceInput) -> str | None:
    if item.source_kind == "path":
        return reference_path_cache_key(item.source, trust_stat=False)
    else:
        pass
    if item.source_kind == "bytes":
        return f"bytes:{hash_bytes(item.source)}"
    else:
        pass
    if item.source_kind == "base64":
        payload = str(item.source).encode("utf-8")
        return f"base64:{item.media_type}:{hash_bytes(payload)}"
    else:
        pass
    return None


def load_reference_waveform(item: ReferenceInput) -> torch.Tensor:
    audio_io = AudioMediaIO(target_sr=REFERENCE_SAMPLE_RATE)
    if item.source_kind == "path":
        audio, _ = audio_io.load_file(Path(item.source).expanduser())
    elif item.source_kind == "bytes":
        audio, _ = audio_io.load_bytes(item.source)
    elif item.source_kind == "base64":
        audio, _ = audio_io.load_base64(item.media_type or "audio/wav", item.source)
    else:
        raise TypeError(f"unknown Audar-TTS reference source: {item.source_kind}")

    duration = len(audio) / REFERENCE_SAMPLE_RATE
    if not MIN_REFERENCE_SECONDS <= duration <= MAX_REFERENCE_SECONDS:
        raise ValueError(
            "Audar-TTS reference audio must be 5-15 seconds; "
            f"got {duration:.2f} seconds"
        )
    else:
        pass
    return torch.from_numpy(audio).float().reshape(1, 1, -1)


def encode_reference(
    codec: NeuCodec, device: str, item: ReferenceInput
) -> torch.Tensor:
    waveform = load_reference_waveform(item).to(device)
    with torch.inference_mode():
        codes = torch.as_tensor(codec.encode_code(waveform)).squeeze()
    if codes.ndim != 1 or codes.numel() == 0:
        raise RuntimeError(
            f"Audar-TTS codec returned invalid reference codes: {tuple(codes.shape)}"
        )
    else:
        pass
    return codes.detach().to(device="cpu", dtype=torch.long)


class AudarReferenceEncodeHook(TensorReferenceEncodeHook[ReferenceInput]):
    encoder_id = "neucodec"
    artifact_kind = "audar_reference_codes"
    storage_dtype = torch.int32
    output_dtype = torch.long

    def __init__(
        self,
        *,
        codec: NeuCodec,
        device: str,
        codec_model: str,
        codec_revision: str,
        codec_w2v_model_path: str | None = None,
        codec_lock: threading.Lock | None = None,
    ) -> None:
        self.codec = codec
        self.device = device
        self.model_id = codec_model
        self.model_revision = codec_revision
        self.codec_lock = codec_lock or threading.Lock()
        self.encoder_config_hash = hash_bytes(
            (
                f"sample_rate:{REFERENCE_SAMPLE_RATE};"
                f"w2v:{codec_w2v_model_path or DEFAULT_CODEC_W2V_MODEL}"
            ).encode("utf-8")
        )

    def normalize_input(self, raw_input: object) -> ReferenceInput:
        return normalize_reference(raw_input)

    def input_key(self, item: ReferenceInput) -> str | None:
        return reference_key(item)

    def encode_one(self, item: ReferenceInput) -> torch.Tensor:
        with self.codec_lock:
            return encode_reference(self.codec, self.device, item)

    def revalidate(self, item: ReferenceInput, key: ReferenceEncodeKey) -> bool:
        return item.source_kind != "path" or reference_key(item) == key.input_key


def create_preprocessing_executor() -> SimpleScheduler[StagePayload, StagePayload]:
    return SimpleScheduler(
        lambda payload: store_state(payload, build_audar_state(payload))
    )


def create_reference_encoder_executor(
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    codec_model: str = DEFAULT_CODEC_MODEL,
    codec_revision: str = "main",
    codec_w2v_model_path: str | None = None,
    cache_max_items: int = 256,
    cache_max_bytes: int = 64 * 1024 * 1024,
    max_concurrency: int = 8,
) -> SimpleScheduler[StagePayload, StagePayload]:
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    codec = load_codec(
        codec_model,
        codec_revision,
        device,
        codec_w2v_model_path=codec_w2v_model_path,
    )
    reference_service = ReferenceEncodeService(
        AudarReferenceEncodeHook(
            codec=codec,
            device=device,
            codec_model=codec_model,
            codec_revision=codec_revision,
            codec_w2v_model_path=codec_w2v_model_path,
            codec_lock=codec_lock(codec_model, codec_revision, device),
        ),
        max_items=cache_max_items,
        max_bytes=cache_max_bytes,
        log_prefix="Audar-TTS",
    )

    def _encode(payload: StagePayload) -> StagePayload:
        state = load_state(payload)
        codes = reference_service.get_or_encode(
            state.reference_audio, desc="Audar-TTS reference"
        )
        state.prompt = build_prompt(
            state.target_text, state.reference_text, codes.tolist()
        )
        state.target_text = ""
        state.reference_text = ""
        state.reference_audio = None
        return store_state(payload, state)

    return SimpleScheduler(_encode, max_concurrency=max_concurrency)


def resolve_gguf(model_path: str, filename: str, revision: str) -> str:
    path = Path(model_path).expanduser()
    if path.is_file():
        return str(path)
    else:
        pass
    if path.is_dir():
        candidate = path / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"Audar-TTS GGUF not found: {candidate}")
        else:
            pass
        return str(candidate)
    else:
        pass
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo_id=model_path, filename=filename, revision=revision)


def has_llama_cpp_backend(name: str) -> bool:
    libggml = load_llama_cpp_ggml().libggml
    libggml.ggml_backend_reg_by_name.restype = ctypes.c_void_p
    return libggml.ggml_backend_reg_by_name(name.encode()) is not None


def create_tts_engine_executor(
    model_path: str,
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    gguf_filename: str = DEFAULT_GGUF_FILENAME,
    model_revision: str = "main",
    n_ctx: int = 4096,
    n_gpu_layers: int = -1,
) -> SimpleScheduler[StagePayload, StagePayload]:
    from sglang_omni.utils.device import resolve_concrete_device

    llama_cpp = load_llama_cpp()
    concrete_device = resolve_concrete_device(device, gpu_id)
    if concrete_device.type not in ("cpu", "cuda", "xpu", "musa", "npu"):
        raise ValueError(
            "Audar-TTS llama.cpp engine runs on cuda, xpu, musa, npu or cpu only; "
            f"resolved device={concrete_device}"
        )
    elif concrete_device.type == "xpu":
        if not has_llama_cpp_backend("SYCL"):
            raise RuntimeError(
                "Audar-TTS on xpu needs llama-cpp-python built with GGML_SYCL=ON"
            )
        else:
            pass
    else:
        pass
    use_cpu_backend = concrete_device.type == "cpu"
    if current_platform.is_musa() and not use_cpu_backend:
        use_cpu_backend = not has_llama_cpp_backend("MUSA")
        if use_cpu_backend:
            logger.warning("llama.cpp MUSA backend not detected; falling back to CPU.")
        else:
            pass
    else:
        pass
    if concrete_device.type == "npu":
        # note (fanth): a quantization the CANN backend does not cover falls back
        # operator by operator to the host CPU, which measures slower than running the
        # whole engine there, so the NPU configuration names a gguf_filename it covers.
        use_cpu_backend = not has_llama_cpp_backend("CANN")
        if use_cpu_backend:
            logger.warning("llama.cpp CANN backend not detected; falling back to CPU.")
        else:
            pass
    else:
        pass
    main_gpu = 0 if use_cpu_backend else concrete_device.index
    if use_cpu_backend:
        # note (lennox): the n_gpu_layers default of -1 offloads every layer, so
        # a CPU-backed resolution would still run on GPU 0 without this.
        n_gpu_layers = 0
    else:
        pass
    model_file = resolve_gguf(model_path, gguf_filename, model_revision)
    llama_kwargs: dict[str, object] = {
        "model_path": model_file,
        "n_ctx": n_ctx,
        "n_gpu_layers": n_gpu_layers,
        "split_mode": llama_cpp.LLAMA_SPLIT_MODE_NONE,
        "main_gpu": main_gpu,
        "verbose": False,
    }
    if current_platform.is_musa() and not use_cpu_backend:
        # MUSA llama.cpp aborts for physical batches above 8 tokens.
        llama_kwargs["n_ubatch"] = 8
    else:
        pass
    llm = llama_cpp.Llama(**llama_kwargs)
    stop_tokens = llm.tokenize(
        TARGET_CODES_END.encode("utf-8"), add_bos=False, special=True
    )
    if len(stop_tokens) != 1:
        raise RuntimeError(
            "Audar-TTS GGUF must encode <|TARGET_CODES_END|> as one token"
        )
    else:
        pass
    stop_token = stop_tokens[0]
    if concrete_device.type == "xpu":
        # note (siju-samuel): the first one-token decode reorders the Q4_K weights,
        # which would make the first request sample unlike later ones, and the
        # multi-token eval after it warms the prefill path on the reordered weights.
        llm.eval([stop_token])
        llm.eval([stop_token] * XPU_WARMUP_PROMPT_TOKENS)
    else:
        pass

    def _generate(payload: StagePayload) -> StagePayload:
        state = load_state(payload)
        if not state.prompt:
            raise RuntimeError("Audar-TTS generation requires an encoded prompt")
        else:
            pass
        prompt_tokens = llm.tokenize(
            state.prompt.encode("utf-8"), add_bos=False, special=True
        )
        max_new_tokens = min(
            int(state.generation_kwargs["max_new_tokens"]),
            n_ctx - len(prompt_tokens),
        )
        if max_new_tokens <= 0:
            raise ValueError("Audar-TTS prompt exceeds the llama.cpp context window")
        else:
            pass
        llm.reset()
        seed = state.generation_kwargs.get("seed")
        if seed is not None:
            llm.set_seed(int(seed))
        else:
            pass

        generated: list[int] = []
        pieces: list[str] = []
        started = time.perf_counter()
        for token in llm.generate(
            prompt_tokens,
            temp=float(state.generation_kwargs["temperature"]),
            top_k=int(state.generation_kwargs["top_k"]),
            top_p=float(state.generation_kwargs["top_p"]),
            repeat_penalty=float(state.generation_kwargs["repetition_penalty"]),
        ):
            if token == stop_token or len(generated) >= max_new_tokens:
                break
            else:
                pass
            generated.append(int(token))
            pieces.append(
                llm.detokenize([token], special=True).decode("utf-8", "ignore")
            )
        state.engine_time_s = time.perf_counter() - started
        state.prompt_tokens = len(prompt_tokens)
        state.completion_tokens = len(generated)
        state.audio_codes = parse_speech_codes("".join(pieces))
        if not state.audio_codes:
            raise RuntimeError("Audar-TTS model emitted no speech tokens")
        else:
            pass
        state.prompt = None
        return store_state(payload, state)

    return SimpleScheduler(_generate)


def create_vocoder_executor(
    *,
    device: str | None = None,
    gpu_id: int | None = None,
    codec_model: str = DEFAULT_CODEC_MODEL,
    codec_revision: str = "main",
    codec_w2v_model_path: str | None = None,
) -> SimpleScheduler[StagePayload, StagePayload]:
    from sglang_omni.utils.device import resolve_concrete_device

    device = str(resolve_concrete_device(device, gpu_id))
    codec = load_codec(
        codec_model,
        codec_revision,
        device,
        codec_w2v_model_path=codec_w2v_model_path,
    )
    lock = codec_lock(codec_model, codec_revision, device)

    async def _decode(payload: StagePayload) -> StagePayload:
        state = load_state(payload)
        codes = torch.as_tensor(state.audio_codes, dtype=torch.long)
        if codes.ndim != 1 or codes.numel() == 0:
            raise RuntimeError("Audar-TTS vocoder requires non-empty audio codes")
        else:
            pass
        with lock, torch.inference_mode():
            waveform = codec.decode_code(codes.to(device)[None, None, :])
        waveform = torch.as_tensor(waveform).detach().cpu().reshape(-1)
        state.audio_codes = None
        state.sample_rate = OUTPUT_SAMPLE_RATE
        store_state(payload, state)
        payload.data.update(
            audio_waveform_payload(
                waveform,
                sample_rate=OUTPUT_SAMPLE_RATE,
                modality="audio",
                source_hint="Audar-TTS",
            )
        )
        usage = build_usage(state)
        if usage is not None:
            payload.data["usage"] = usage
        else:
            pass
        return payload

    return SimpleScheduler[StagePayload, StagePayload](_decode)


def load_state(payload: StagePayload) -> AudarTTSState:
    return load_pipeline_state(payload, AudarTTSState)


def store_state(payload: StagePayload, state: AudarTTSState) -> StagePayload:
    return store_pipeline_state(payload, state)
