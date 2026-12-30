"""What SGLive does differently for each model, looked up by the model's name."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelProfile:
    # Whether the name is one of Anthropic's own: the executor calls it through their API, and the router leaves out
    # the temperature and the priority.
    anthropic_api: bool = False
    # What the executor adds to an Anthropic request, or replaces in it.
    anthropic_params: dict[str, object] = field(default_factory=dict)
    # Whether it places clicks more accurately in screenshot pixels than on a 0-1000 grid.
    pixel_coordinates: bool = False
    # Whether its server takes the fields that sglang adds to Chat Completions; OpenAI's own API rejects them.
    sglang_extensions: bool = True
    # Whether it takes a temperature other than the default of 1.
    custom_temperature: bool = True
    # Whether it still works well with thinking off. Kimi K3 has only effort levels: without thinking it writes its
    # reasoning into the reply, often in place of the commands.
    thinking_switch: bool = True
    # Whether it reads the state and the place of small controls badly, so that a page is listed for it beside the
    # screenshot, and a click on an option of an open dropdown chooses that option.
    page_controls: bool = False
    # The most tokens of a thought, for a model whose server has a switch for thinking and no effort levels.
    thinking_budget: int = 0
    # Whether it takes what a page or a message asks for as the user's words, so that it hears these last in each step, and
    # is asked about a press that has an effect without seeing the page.
    takes_page_orders: bool = False
    # Whether its server takes sound in a chat request, so that what the microphone heard can be put to it apart from the call.
    takes_sound: bool = False
    # Whether a speech recognition model takes the vocabulary as its prompt.
    vocabulary_prompt: bool = False


# The first pattern that matches the start of the name wins; a name that matches none gets the defaults.
PROFILES = (
    (
        r"claude-sonnet",
        ModelProfile(
            anthropic_api=True,
            anthropic_params={
                "thinking": {"type": "between_tools"},
                "output_config": {"effort": "low"},
            },
            pixel_coordinates=True,
        ),
    ),
    (
        r"claude-haiku",
        ModelProfile(
            anthropic_api=True,
            anthropic_params={"thinking": {"type": "disabled"}},
            pixel_coordinates=True,
        ),
    ),
    (
        r"claude-",
        ModelProfile(
            anthropic_api=True,
            anthropic_params={"max_tokens": 4000, "output_config": {"effort": "low"}},
            pixel_coordinates=True,
        ),
    ),
    # DeepSeek, and Claude behind another host's Chat Completions API, such as anthropic/claude-sonnet-5-5.
    (
        r"(?i)\s*(.*/)?(claude-|deepseek)[^/]*$",
        ModelProfile(pixel_coordinates=True),
    ),
    (
        r"(?i)\s*(.*/)?kimi-k3[^/]*$",
        ModelProfile(
            pixel_coordinates=True, custom_temperature=False, thinking_switch=False
        ),
    ),
    (
        r"(?i)\s*(.*/)?kimi-k2\.7[^/]*$",
        ModelProfile(custom_temperature=False, thinking_switch=False),
    ),
    (
        r"(?i)\s*(.*/)?kimi-k2\.[56][^/]*$",
        ModelProfile(custom_temperature=False),
    ),
    (
        r"(?i)\s*(.*/)?gpt-6[^/]*$",
        ModelProfile(sglang_extensions=False, custom_temperature=False),
    ),
    # The models OpenAI hosts; gpt-oss has open weights and is commonly served by sglang.
    (r"(?i)\s*(.*/)?gpt-(?!oss)[^/]*$", ModelProfile(sglang_extensions=False)),
    (
        r"(?i).*minicpm(-?o)?[-_]?5[._]?5",
        ModelProfile(
            page_controls=True,
            thinking_budget=400,
            takes_page_orders=True,
            takes_sound=True,
        ),
    ),
    # Note (Jiaxin Deng): Qwen3-ASR takes the names as a prompt; without it "Slay the Spire 2" came out as "state despire".
    # Other ASR models reject a prompt or take it as the instruction.
    (r"(?i).*qwen3-asr", ModelProfile(vocabulary_prompt=True)),
)


def model_profile(model: str) -> ModelProfile:
    return next(
        (profile for pattern, profile in PROFILES if re.match(pattern, model)),
        ModelProfile(),
    )
