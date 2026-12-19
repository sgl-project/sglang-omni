# SPDX-License-Identifier: Apache-2.0 AND LicenseRef-SentiPulse-NC-1.0
# Inference recipe adapted from SentiAvatar/SentiAvatar (SentiPulse Non-Commercial Source License v1.0, see LICENSE).
"""The LLM motion planner: a prompt of the action label and audio tokens, keyframe codes back, served by an SGLang engine."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from sglang import Engine
from transformers import AutoTokenizer, PreTrainedTokenizerBase

from sglang_omni.scheduling.native_chat_scheduler import native_chat_server_kwargs

KEYFRAME_STEP = 4
NUM_QUANTIZERS = 4
PROMPT_TEMPLATE = "Human: {prompt}<|im_end|>\nAssistant:"
PLAN_SEPARATORS = ("[step_4]", "[step_1]")
CODE_PATTERN = re.compile(r"\[res([1-4])_(\d+)\]")
MAX_PLAN_TOKENS = 1024
# Note (Junnan Li): The release's vLLM server: max_model_len, max_num_seqs and gpu_memory_utilization.
CONTEXT_LENGTH = 1600
MAX_RUNNING_REQUESTS = 1
MEM_FRACTION_STATIC = 0.2


@dataclass(frozen=True, kw_only=True)
class PlannerSampling:
    temperature: float
    top_p: float


def plan_prompt(action_text: str, audio_tokens: list[int]) -> str:
    return PROMPT_TEMPLATE.format(
        prompt=action_text
        + "".join(f"[audio_{token}]" for token in audio_tokens[::KEYFRAME_STEP])
    )


def parse_plan(text: str) -> list[list[int]]:
    """Keyframes of four residual codes from the planner's text; layers are cut to the shortest one."""
    plan = text.replace("<unk>", "").replace(" ", "").replace("[res_", "[res")
    lowered = plan.lower()
    for separator in PLAN_SEPARATORS:
        if separator in lowered:
            plan = plan[lowered.rfind(separator) + len(separator) :]
            break
        else:
            pass
    layers: list[list[int]] = [[] for _ in range(NUM_QUANTIZERS)]
    for layer, code in CODE_PATTERN.findall(plan):
        layers[int(layer) - 1].append(int(code))
    return [list(keyframe) for keyframe in zip(*layers)]


class MotionPlanner:
    """One SGLang engine in this process, which plans one window at a time."""

    def __init__(
        self,
        llm_dir: Path,
        *,
        gpu_id: int,
        sampling: PlannerSampling,
        server_args_overrides: dict[str, object] | None,
        total_gpu_memory_fraction: float | None,
    ) -> None:
        self.tokenizer: PreTrainedTokenizerBase = AutoTokenizer.from_pretrained(llm_dir)
        self.sampling = sampling
        # Note (Junnan Li): The release stops at <|im_end|> and at the checkpoint's end-of-text.
        self.stop_token_ids = sorted(
            {
                self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                self.tokenizer.convert_tokens_to_ids("<|endoftext|>"),
            }
        )
        self.engine = Engine(
            **native_chat_server_kwargs(
                str(llm_dir),
                gpu_id,
                {
                    "skip_tokenizer_init": True,
                    "context_length": CONTEXT_LENGTH,
                    "max_running_requests": MAX_RUNNING_REQUESTS,
                    # Note (Junnan Li): Windows share no more than the label's tokens, and a prompt read from the cache can round to another plan than the same prompt computed whole.
                    "disable_radix_cache": True,
                    **(
                        {"mem_fraction_static": MEM_FRACTION_STATIC}
                        if total_gpu_memory_fraction is None
                        else {}
                    ),
                    **(server_args_overrides or {}),
                },
                total_gpu_memory_fraction=total_gpu_memory_fraction,
            )
        )

    def plan(
        self, action_text: str, audio_tokens: list[int], seed: int
    ) -> list[list[int]]:
        """The keyframes of a window; call it off the main thread only."""
        input_ids = self.tokenizer(
            plan_prompt(action_text, audio_tokens), add_special_tokens=False
        ).input_ids
        # Note (Junnan Li): A first request from the main thread would move SGLang's crash handler onto the engine's event loop, which runs only inside a request, so an engine that dies between chunks would go unseen.
        output = self.engine.generate(
            input_ids=input_ids,
            # Note (Junnan Li): Every field is set, as the release sets them: SGLang fills an unset one from generation_config.json, whose repetition penalty and top-k the release never applies.
            sampling_params={
                "temperature": self.sampling.temperature,
                "top_p": self.sampling.top_p,
                "top_k": -1,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "frequency_penalty": 0.0,
                "presence_penalty": 0.0,
                "max_new_tokens": MAX_PLAN_TOKENS,
                "stop_token_ids": self.stop_token_ids,
                "sampling_seed": seed,
            },
        )
        finish_reason = output["meta_info"]["finish_reason"]["type"]
        if finish_reason not in ("length", "stop"):
            raise RuntimeError(f"the motion plan did not complete: {finish_reason}")
        else:
            pass
        output_ids = [
            token for token in output["output_ids"] if token not in self.stop_token_ids
        ]
        return parse_plan(self.tokenizer.decode(output_ids, skip_special_tokens=False))

    def close(self) -> None:
        self.engine.shutdown()


__all__ = ["MotionPlanner", "PlannerSampling", "parse_plan", "plan_prompt"]
