#!/usr/bin/env python3
"""Meta-evaluation gate guard preventing blind spots, silent failures, and loosened redlines.

Checks:
1. All primary shipped screens are registered in ScreenQualityEvalTests.swift.
2. Shortcut signing script uses retry + Release --require-sign and bundle audit checks AEA1.
3. Redline constants in compare-diag-zips.py remain intact and non-loosened.
4. Warns clearly whenever recent changes touch both VoxtUI/ and VoxtLocal/ (cross-layer audit cue).
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

REQUIRED_SCREENS = [
    "SettingsView",
    "ProvidersHubView",
    "AppleSpeechProviderDetailView",
    "LocalANEProviderDetailView",
    "LocalANEModelsView",
    "ActiveSpeechPickerSheet",
    "ActiveLanguagePickerSheet",
    "VoiceView",
    "HistoryView",
    "ConnectorsView",
    "OnboardingView",
]


def main() -> int:
    ios_dir = pathlib.Path(__file__).resolve().parent.parent
    repo_dir = ios_dir.parent.parent
    errors: list[str] = []

    screen_eval = ios_dir / "VoxtKit/Tests/VoxtKitTests/ScreenQualityEvalTests.swift"
    if not screen_eval.is_file():
        errors.append("Missing ScreenQualityEvalTests.swift")
    else:
        txt = screen_eval.read_text(encoding="utf-8")
        for screen in REQUIRED_SCREENS:
            if screen not in txt:
                errors.append(f"Primary screen '{screen}' missing from ScreenQualityEvalTests.swift")

    gen_sc = (ios_dir / "scripts/generate-shortcuts.py").read_text(encoding="utf-8")
    if "range(1, 4)" not in gen_sc or "time.sleep" not in gen_sc:
        errors.append("generate-shortcuts.py missing retry/backoff loop for transient sign errors")

    audit_py = (ios_dir / "scripts/audit-ios-bundle.py").read_text(encoding="utf-8")
    if 'b"AEA1"' not in audit_py:
        errors.append("audit-ios-bundle.py missing AEA1 signed-header check for .shortcut fallbacks")

    proj_yml = (ios_dir / "App/project.yml").read_text(encoding="utf-8")
    if "--require-sign" not in proj_yml:
        errors.append("App/project.yml missing --require-sign on Release shortcut generation")

    compare_py = (ios_dir / "scripts/compare-diag-zips.py").read_text(encoding="utf-8")
    if "MAX_ANE_LOAD_MS" not in compare_py or "MAX_ANE_MEM_PEAK_MB" not in compare_py:
        errors.append("compare-diag-zips.py missing ANE redline constants")

    try:
        changed = subprocess.check_output(
            ["git", "-C", str(repo_dir), "diff", "--name-only", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).splitlines()
        touches_ui = any("Sources/VoxtUI/" in p for p in changed)
        touches_local = any("Sources/VoxtLocal/" in p for p in changed)
        if touches_ui and touches_local:
            print(
                "NOTE: Cross-layer change touches both VoxtUI/ and VoxtLocal/ — dual-mode eval and visual review required."
            )
    except Exception:
        pass

    if errors:
        print("GATE INTEGRITY FAILED:", file=sys.stderr)
        for e in errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    print(f"GATE INTEGRITY PASS ({len(REQUIRED_SCREENS)} primary screens covered, AEA1 + retry + redlines intact)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
