"""Cross-platform voice mode and global toggle hotkey parsing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Protocol

VoiceMode = Literal["vad", "toggle"]
HotkeyModifier = Literal["ctrl", "alt", "shift", "cmd"]

DEFAULT_VOICE_HOTKEY = "F9"
VOICE_HOTKEY_ERROR = (
    "voice_hotkey must be a function key (F1-F12) or a modifier combination "
    "using Ctrl, Alt, Shift, or Cmd with a key other than Esc"
)

MODIFIER_ALIASES: dict[str, HotkeyModifier] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "alt": "alt",
    "option": "alt",
    "shift": "shift",
    "cmd": "cmd",
    "command": "cmd",
    "meta": "cmd",
}
MODIFIER_ORDER: tuple[HotkeyModifier, ...] = ("ctrl", "alt", "shift", "cmd")
MODIFIER_LABELS: dict[HotkeyModifier, str] = {
    "ctrl": "Ctrl",
    "alt": "Alt",
    "shift": "Shift",
    "cmd": "Cmd",
}

WINDOWS_KEY_CODES: dict[str, int] = {
    **{f"f{number}": 0x6F + number for number in range(1, 13)},
    **{chr(code): ord(chr(code).upper()) for code in range(ord("a"), ord("z") + 1)},
    **{str(digit): 0x30 + digit for digit in range(10)},
    "space": 0x20,
    "enter": 0x0D,
    "tab": 0x09,
    "backspace": 0x08,
    "delete": 0x2E,
    "home": 0x24,
    "end": 0x23,
    "pageup": 0x21,
    "pagedown": 0x22,
    "left": 0x25,
    "up": 0x26,
    "right": 0x27,
    "down": 0x28,
}

MACOS_KEY_CODES: dict[str, int] = {
    **dict(zip("asdfhgzxcv", range(10))),
    **dict(zip("bqweryt123465=97-80]ou[ip", range(11, 36))),
    **dict(zip("lj'k;\\,/nm.", range(37, 48))),
    "enter": 36,
    "tab": 48,
    "space": 49,
    "backspace": 51,
    "delete": 117,
    "home": 115,
    "pageup": 116,
    "end": 119,
    "pagedown": 121,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
    **{
        f"f{number}": code
        for number, code in enumerate(
            (122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111), 1
        )
    },
}

KEY_ALIASES: dict[str, str] = {
    "return": "enter",
    "arrowleft": "left",
    "arrowright": "right",
    "arrowup": "up",
    "arrowdown": "down",
    "forwarddelete": "delete",
}

KEY_LABELS: dict[str, str] = {
    **{f"f{number}": f"F{number}" for number in range(1, 13)},
    **{chr(code): chr(code).upper() for code in range(ord("a"), ord("z") + 1)},
    **{str(digit): str(digit) for digit in range(10)},
    "space": "Space",
    "enter": "Enter",
    "tab": "Tab",
    "backspace": "Backspace",
    "delete": "Delete",
    "home": "Home",
    "end": "End",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "left": "Left",
    "up": "Up",
    "right": "Right",
    "down": "Down",
}

FUNCTION_KEYS = frozenset(f"f{number}" for number in range(1, 13))


class HotkeyCallback(Protocol):
    """Zero-argument callback invoked when the toggle hotkey is pressed."""

    def __call__(self) -> None:
        pass


@dataclass(frozen=True, kw_only=True)
class VoiceHotkey:
    """Validated cross-platform binding for toggle-key voice input."""

    display_name: str
    modifiers: frozenset[HotkeyModifier]
    windows_vk_code: int
    macos_key_code: int


def parse_voice_hotkey(specification: object) -> VoiceHotkey:
    """Parse and validate a voice hotkey specification without echoing invalid input."""
    if not isinstance(specification, str):
        raise ValueError(VOICE_HOTKEY_ERROR)
    else:
        raw_text = specification.strip()
    if not raw_text:
        raise ValueError(VOICE_HOTKEY_ERROR)
    else:
        parts = [part.strip().casefold() for part in raw_text.split("+")]
    if any(not part for part in parts):
        raise ValueError(VOICE_HOTKEY_ERROR)
    else:
        modifiers: set[HotkeyModifier] = set()
        key_tokens: list[str] = []
    for part in parts:
        modifier = MODIFIER_ALIASES.get(part)
        if modifier is not None:
            modifiers.add(modifier)
        else:
            key_tokens.append(KEY_ALIASES.get(part, part))
    if len(key_tokens) != 1:
        raise ValueError(VOICE_HOTKEY_ERROR)
    else:
        key_name = key_tokens[0]
    if key_name in ("esc", "escape"):
        raise ValueError(VOICE_HOTKEY_ERROR)
    elif key_name not in WINDOWS_KEY_CODES or key_name not in MACOS_KEY_CODES:
        raise ValueError(VOICE_HOTKEY_ERROR)
    elif not modifiers and key_name not in FUNCTION_KEYS:
        raise ValueError(VOICE_HOTKEY_ERROR)
    else:
        pass
    ordered_modifiers = [name for name in MODIFIER_ORDER if name in modifiers]
    label_parts = [
        *(MODIFIER_LABELS[name] for name in ordered_modifiers),
        KEY_LABELS[key_name],
    ]
    return VoiceHotkey(
        display_name="+".join(label_parts),
        modifiers=frozenset(modifiers),
        windows_vk_code=WINDOWS_KEY_CODES[key_name],
        macos_key_code=MACOS_KEY_CODES[key_name],
    )
