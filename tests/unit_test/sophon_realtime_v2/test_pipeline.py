# SPDX-License-Identifier: Apache-2.0
"""What the v2 session asks of the Sophon-Realtime speech pipeline: a thought in the think block, the six-option turn question, a said text, the talker's own words and speakers."""

from types import SimpleNamespace

from sglang_omni.models.sophon_realtime.request_builders import with_reasoning
from sglang_omni.models.sophon_realtime.routing import (
    DECODE,
    TALKER,
    VOCODER,
    preprocessing_next_stages,
    terminal_stages,
)
from sglang_omni.models.sophon_realtime.talker import SpokenTokens, built_in_speaker
from sglang_omni.models.sophon_realtime.turn_question import SIDE_TALK, turn_question
from sglang_omni.proto.request import OmniRequest, StagePayload


def payload(stage_params: dict, modalities: list[str]) -> StagePayload:
    request = OmniRequest(
        inputs={"messages": []},
        params={"stage_params": stage_params},
        metadata={"output_modalities": modalities},
    )
    return StagePayload(request_id="r", request=request, data={})


def test_the_speaker_continues_after_the_thought_and_the_thinker_inside_it() -> None:
    closed = with_reasoning(
        "<|im_start|>assistant\n<think>\n\n</think>\n\n", " The thought. ", True
    )
    assert closed == "<|im_start|>assistant\n<think>\nThe thought.\n</think>\n\n"
    opened = with_reasoning("<|im_start|>assistant\n<think>\n", "So far", False)
    assert opened == "<|im_start|>assistant\n<think>\nSo far"


def test_the_six_option_question_adds_side_talk() -> None:
    question, order = turn_question("en", "", 3)
    assert len(order) == 6 and "F." in question and "background voices" in question
    assert SIDE_TALK == 5
    question, order = turn_question("zh", "好的。", 1)
    assert len(order) == 4 and "D." in question and "E." not in question


def test_a_said_text_goes_to_the_talker_alone() -> None:
    said = payload({"talker": {"text": "Hello."}}, ["audio"])
    assert preprocessing_next_stages("r", said) == [TALKER]
    assert terminal_stages(said.request) == [VOCODER]
    spoken = payload({}, ["text", "audio"])
    assert preprocessing_next_stages("r", spoken) == ["thinker", TALKER]
    assert terminal_stages(spoken.request) == [DECODE, VOCODER]


class Characters:
    """One token per character, from its own code page, so the two vocabularies differ."""

    def __init__(self, base: int) -> None:
        self.base = base

    def decode(self, token_ids, skip_special_tokens):
        return "".join(chr(token_id - self.base) for token_id in token_ids)

    def __call__(self, text, add_special_tokens, return_offsets_mapping):
        return SimpleNamespace(
            input_ids=[ord(character) + self.base for character in text],
            offset_mapping=[(i, i + 1) for i in range(len(text))],
        )


def test_the_talker_speaks_the_thinker_text_in_its_own_vocabulary() -> None:
    thinker, talker = Characters(1000), Characters(0)
    spoken = SpokenTokens(tokenizer=thinker, talker_tokenizer=talker, im_end=7)
    reply = thinker("Hi.", False, True).input_ids
    assert spoken(reply, final=True) == [ord("H"), ord("i"), ord(".")]


def test_a_custom_voice_talker_uses_its_built_in_speakers() -> None:
    speakers = {"chelsie_en": 1, "chelsie_zh": 2, "brand": 3}
    assert built_in_speaker("Chelsie", "zh", speakers) == "chelsie_zh"
    assert built_in_speaker("brand", "en", speakers) == "brand"
    assert built_in_speaker("alice", "en", speakers) is None
    assert built_in_speaker("chelsie", "en", {}) is None
