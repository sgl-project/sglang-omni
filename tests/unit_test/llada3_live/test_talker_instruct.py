"""Delivery priority, legacy label compatibility and deterministic peer ties."""

import itertools
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from duplex_live.thinker_api import ATTRIBUTES
from duplex_live.talker_instruct import DIALECTS, EMOTIONS, STYLES, select_instruct

assert select_instruct(None) == select_instruct([]) == ""
for attribute in ATTRIBUTES:
    assert select_instruct([attribute]) == {**DIALECTS, **STYLES}.get(
        attribute, attribute
    )
for group in [DIALECTS.values(), EMOTIONS, STYLES.values()]:
    for left, right in itertools.permutations(group, 2):
        assert select_instruct([left, right]) == left
for dialect, emotion, style in itertools.product(DIALECTS, EMOTIONS, STYLES):
    for ordering in itertools.permutations([dialect, emotion, style]):
        original = list(ordering)
        assert select_instruct(original) == DIALECTS[dialect]
        assert original == list(ordering)  # Preserve the complete Thinker trace.
    assert select_instruct([style, emotion]) == emotion
assert select_instruct(["喜悦", "喜悦", "粤语", "音量大"]) == "粤语"
try:
    select_instruct(["unsupported"])
except ValueError:
    pass
else:
    raise AssertionError("Unknown instructions must fail explicitly")
print("TALKER_INSTRUCT_PASS")
