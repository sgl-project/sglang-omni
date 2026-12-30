# SPDX-License-Identifier: Apache-2.0
"""Every published draft a model stage serves, pinned to one Hugging Face revision."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True, kw_only=True)
class PinnedDraft:
    """One draft for one model stage, and the engine keys that serve it.

    A cookbook command, an example config or a model's defaults that serve this
    draft give the keys from engine_overrides. They can leave out the revision,
    which EngineArgs.overrides fills from this entry for a separate draft.
    For bundled MTP, the recipe pins the target revision instead.
    """

    model_path: str
    stage: str
    algorithm: Literal["DFLASH", "DSPARK", "EAGLE3", "STANDALONE", "NEXTN"]
    draft_model_path: str
    draft_model_revision: str
    engine_settings: dict[str, int | str] = field(default_factory=dict)
    # note (Haoling Pu): None means the model card states no license, so the draft stays off by default.
    license: str | None
    is_default_on: bool = False
    is_default_on_xpu: bool = False
    # Largest stage tp_size that gets the draft by default; a draft measured only on one GPU stays at 1.
    max_default_on_tp_size: int = 1
    # Largest stage max_running_requests that gets the draft by default; None leaves it unbounded.
    max_default_on_running_requests: int | None = None
    # Smallest total memory of every GPU the stage runs on that gets the draft by default; None leaves it unbounded.
    min_default_on_gpu_memory_gib: int | None = None

    def engine_overrides(self) -> dict[str, str | int]:
        if self.draft_model_path == self.model_path:
            return {
                "speculative_algorithm": self.algorithm,
                "revision": self.draft_model_revision,
                **self.engine_settings,
            }
        else:
            return {
                "speculative_algorithm": self.algorithm,
                "speculative_draft_model_path": self.draft_model_path,
                "speculative_draft_model_revision": self.draft_model_revision,
                **self.engine_settings,
            }


DRAFT_REGISTRY: tuple[PinnedDraft, ...] = (
    PinnedDraft(
        model_path="Zyphra/ZONOS3-Small",
        stage="tts_engine",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/ZONOS3-Small-dflash2",
        draft_model_revision="81052abcfb41881212deb3f85bc241a9ee4968e8",
        license="apache-2.0",
    ),
    PinnedDraft(
        model_path="inclusionAI/Ming-3.0-asr-tiny",
        stage="thinker",
        algorithm="NEXTN",
        draft_model_path="wirybeaver/Ming-3.0-asr-tiny-mtp",
        draft_model_revision="5d6dabd0ba4c739c011951f8982d9d75077ab0e4",
        license="mit",
    ),
    PinnedDraft(
        model_path="inclusionAI/Ming-3.0-asr-tiny",
        stage="thinker",
        algorithm="DSPARK",
        draft_model_path="wirybeaver/Ming-3.0-asr-tiny-dspark",
        draft_model_revision="3c4d61f6b0e09e91db3480c73b9227e6e2af451d",
        license="mit",
        is_default_on=True,
    ),
    PinnedDraft(
        model_path="Qwen/Qwen3-ASR-0.6B",
        stage="asr",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/Qwen3-ASR-0.6B-dflash",
        draft_model_revision="fbf0ce97e3b76d8cd9f3da1791a8872c3d4c3a45",
        engine_settings={"speculative_num_draft_tokens": 8},
        license="apache-2.0",
        is_default_on=True,
    ),
    PinnedDraft(
        model_path="Qwen/Qwen3-ASR-1.7B",
        stage="asr",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/Qwen3-ASR-1.7B-dflash",
        draft_model_revision="d62bd4051e68282e02f93de774036a35f22f1373",
        engine_settings={"speculative_num_draft_tokens": 8},
        license="apache-2.0",
        is_default_on=True,
        is_default_on_xpu=True,
    ),
    PinnedDraft(
        model_path="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        stage="asr",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/MOSS-Transcribe-Diarize-dflash",
        draft_model_revision="2e3f00b0932112e4f92a4ef67a4cd60ee855056c",
        # note (wilsonzheng0327): the 5-layer draft adds 18% to each token's KV; fp8 halves that, which long meetings on 80 GB cards need to fit.
        engine_settings={"speculative_draft_kv_cache_dtype": "fp8_e4m3"},
        license="apache-2.0",
        is_default_on=True,
    ),
    PinnedDraft(
        model_path="OpenMOSS-Team/MOSS-Transcribe-Diarize",
        stage="asr",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/MOSS-Transcribe-Diarize-dflash2",
        draft_model_revision="201410d4b9c89e86d97af160658766206959ad40",
        license="apache-2.0",
    ),
    PinnedDraft(
        model_path="FunAudioLLM/Fun-ASR-Nano-2512-hf",
        stage="asr",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/Fun-ASR-Nano-dflash",
        draft_model_revision="b3cb091f554c88274378d549d7e7d3c5a13052e6",
        license="apache-2.0",
        is_default_on=True,
    ),
    PinnedDraft(
        model_path="AutoArk-AI/ARK-ASR-3B",
        stage="asr",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/ARK-ASR-3B-dflash",
        draft_model_revision="b0789bb314fab990e0f2377054c4b1947d204273",
        license="apache-2.0",
        is_default_on=True,
    ),
    PinnedDraft(
        model_path="openai/whisper-large-v3",
        stage="asr",
        algorithm="STANDALONE",
        draft_model_path="wilsonzheng0327/Whisper-large-v3-distil-draft",
        draft_model_revision="257104348ea24677cf6338967592a9d6078b383b",
        engine_settings={"speculative_num_steps": 7},
        license="apache-2.0",
    ),
    PinnedDraft(
        model_path="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        stage="tts_engine",
        algorithm="DSPARK",
        draft_model_path="wilsonzheng0327/Fun-CosyVoice3-0.5B-2512-dspark",
        draft_model_revision="695fbc9d88a99389cbe70a26b81c5fc404dcc83a",
        license="apache-2.0",
        is_default_on=True,
        is_default_on_xpu=True,
    ),
    # These dubbing packages carry the llm.pt of Fun-CosyVoice3-0.5B-2512 unchanged.
    *(
        PinnedDraft(
            model_path=f"IndexTeam/Index-Echo-S2ST-{package}",
            stage="tts_engine",
            algorithm="DSPARK",
            draft_model_path="wilsonzheng0327/Fun-CosyVoice3-0.5B-2512-dspark",
            draft_model_revision="695fbc9d88a99389cbe70a26b81c5fc404dcc83a",
            license="apache-2.0",
            is_default_on=True,
        )
        for package in ("2B", "2B-FP8", "9B", "9B-FP8")
    ),
    # note (wilsonzheng0327): configs written before the Apache-2.0 draft name only this path, so it keeps the revision they were measured on.
    PinnedDraft(
        model_path="FunAudioLLM/Fun-CosyVoice3-0.5B-2512",
        stage="tts_engine",
        algorithm="DSPARK",
        draft_model_path="yuekai/cosyvoice3_llm_dspark",
        draft_model_revision="0b1b28dbb751bac3b74eea5dcc11e0570c91563b",
        license=None,
    ),
    PinnedDraft(
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        stage="thinker",
        algorithm="DFLASH",
        draft_model_path="yuekai/qwen3_omni_30b_a3b_instruct_dflash_block8",
        draft_model_revision="47029d797b43f6fb8fba8948784ad221a55aafd6",
        engine_settings={"speculative_num_draft_tokens": 8},
        license=None,
    ),
    PinnedDraft(
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        stage="thinker",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/Qwen3-Omni-30B-A3B-Instruct-thinker-dflash",
        draft_model_revision="50fb6430c038def7429123838971978ce05aa544",
        engine_settings={"speculative_num_draft_tokens": 8},
        license="apache-2.0",
    ),
    PinnedDraft(
        model_path="Qwen/Qwen3-Omni-30B-A3B-Instruct",
        stage="thinker",
        algorithm="EAGLE3",
        draft_model_path="yuekai/qwen3_omni_30b_a3b_instruct_eagle3_audio",
        draft_model_revision="4c197a033a9ffec3f4fe693edc4e5e65a9d7fe89",
        engine_settings={
            "speculative_num_steps": 3,
            "speculative_eagle_topk": 1,
            "speculative_num_draft_tokens": 4,
        },
        license=None,
    ),
    PinnedDraft(
        model_path="openbmb/MiniCPM-o-4_5",
        stage="thinker",
        algorithm="DSPARK",
        draft_model_path="Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm",
        draft_model_revision="88fb37bbc8f1e8e150119e87b7d4e1016a03d03a",
        license="apache-2.0",
        is_default_on=True,
    ),
    PinnedDraft(
        model_path="openbmb/MiniCPM-o-4_5",
        stage="talker",
        algorithm="DSPARK",
        draft_model_path="Qun1023/MiniCPM-o-4_5-talker-DSpark",
        draft_model_revision="1d326f960fa604f78f97f9bf739a80a22bcb82cb",
        license="apache-2.0",
    ),
    # note (MayDomine): the VL-only draft is for simplex chat and has not been validated on GPU, so it stays off by default.
    PinnedDraft(
        model_path="openbmb/MiniCPM-o-5_5",
        stage="thinker",
        algorithm="DSPARK",
        draft_model_path="openbmb/MiniCPM-o-5_5-VL-only-DSpark",
        draft_model_revision="efff87e91521f08351929323db606f89cfd15f85",
        license="apache-2.0",
    ),
    PinnedDraft(
        model_path="openbmb/MiniCPM-o-5_5",
        stage="thinker",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/MiniCPM-o-5.5-thinker-dflash",
        draft_model_revision="931a457c9b23dd4b2c43481812dcfeff5e49ebdf",
        # note (wilsonzheng0327): the draft's config says 16; its model card recommends 8 for serving.
        engine_settings={"speculative_dflash_block_size": 8},
        license="apache-2.0",
    ),
    PinnedDraft(
        model_path="inclusionAI/Ming-3.0-audio-flash",
        stage="thinker",
        algorithm="NEXTN",
        draft_model_path="inclusionAI/Ming-3.0-audio-flash",
        draft_model_revision="db94e0de19f6d05adc0413c255a28eb480cd1fae",
        license="mit",
        is_default_on=True,
        # note (wilsonzheng0327): the thinker needs two GPUs; MTP was measured at TP 2 on H200 and TP 4 on H20.
        max_default_on_tp_size=4,
        # note (wilsonzheng0327): MTP's Kimi delta attention state grows with running requests; at TP 2 on H200, 32 starts and 64 leaves no KV cache.
        max_default_on_running_requests=32,
    ),
    PinnedDraft(
        model_path="inclusionAI/Ming-3.0-audio-flash",
        stage="thinker",
        algorithm="DFLASH",
        draft_model_path="wilsonzheng0327/Ming-3.0-audio-flash-dflash",
        draft_model_revision="0286123b6ce56a691b37fba0220d1e979f08ffff",
        engine_settings={"speculative_num_draft_tokens": 16},
        license="mit",
    ),
    PinnedDraft(
        model_path="IndexTeam/Index-Translate-omni-9B",
        stage="translate",
        algorithm="NEXTN",
        draft_model_path="IndexTeam/Index-Translate-omni-9B",
        draft_model_revision="9815a970b71f961064a4605fe4a6f6dd927f7769",
        # The MTP layer speeds up text translation and slows down speech.
        engine_settings={"speculative_num_steps": 1},
        license=None,
    ),
    PinnedDraft(
        model_path="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        stage="asr",
        algorithm="NEXTN",
        draft_model_path="nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B",
        draft_model_revision="c17667641642c4265ff2b7037dd101b7d4567634",
        license="openmdw-1.1",
        is_default_on=True,
        # note (wilsonzheng0327): verify keeps an fp32 SSM state per draft token for every slot, 11.7 GB at the default 64 slots, which leaves an 80 GB GPU no room to start; measured on H200 (141 GB).
        min_default_on_gpu_memory_gib=128,
    ),
)
