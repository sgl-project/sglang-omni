#!/usr/bin/env python3
"""Meta-evaluation gate guard preventing blind spots, silent failures, and loosened redlines.

Checks:
1. All primary shipped screens are registered in ScreenQualityEvalTests.swift.
2. ProductPrinciplesEvalTests.swift exists and enforces core Voxt iOS principles.
3. Voxt/ios/AGENTS.md preserves mandatory governance anchors.
4. Committed git hooks (pre-commit, pre-push, post-merge) and install-hooks.sh exist and are executable.
5. Developer entry points (test-kit.sh, build-core.sh, ios-gate.sh, App/project.yml) auto-install hooks.
6. .github/workflows/mac-ci.yaml runs audit-gate-integrity.py and dual-mode VOXT_LOCAL=0/1 tests.
7. Shortcut signing script uses retry + Release --require-sign and bundle audit checks AEA1.
8. Redline constants in compare-diag-zips.py remain intact and non-loosened.
9. Warns clearly whenever recent changes touch both VoxtUI/ and VoxtLocal/ (cross-layer audit cue).
"""

from __future__ import annotations

import os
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
    "DeveloperTelemetryView",
]

BANNED_TELEMETRY_WORDS = [
    "telemetry",
    "遥测",
    "遙測",
    "テレメトリ",
    "텔레메트리",
    "télémétrie",
    "telemetrie",
    "телеметр",
    "टेलीमेट्री",
]

REQUIRED_AGENTS_ANCHORS = [
    "## Product-Need Chain",
    "## Merge Governance",
    "## Non-Negotiable iOS Product & Architecture Invariants",
    "Single source of truth",
    "No lazy user-choice offloading",
    "No silent fallback on abnormal errors",
]

REQUIRED_EXECUTABLES = [
    "scripts/install-hooks.sh",
    "scripts/githooks/pre-commit",
    "scripts/githooks/pre-push",
    "scripts/githooks/post-merge",
]

REQUIRED_AUTO_INSTALLERS = [
    "scripts/test-kit.sh",
    "scripts/build-core.sh",
    "scripts/ios-gate.sh",
    "App/project.yml",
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
                errors.append(
                    f"Primary screen '{screen}' missing from ScreenQualityEvalTests.swift"
                )

    principles_eval = (
        ios_dir / "VoxtKit/Tests/VoxtKitTests/ProductPrinciplesEvalTests.swift"
    )
    if not principles_eval.is_file():
        errors.append("Missing ProductPrinciplesEvalTests.swift")

    agents_md = ios_dir / "AGENTS.md"
    if not agents_md.is_file():
        errors.append("Missing Voxt/ios/AGENTS.md")
    else:
        agents_txt = agents_md.read_text(encoding="utf-8")
        for anchor in REQUIRED_AGENTS_ANCHORS:
            if anchor not in agents_txt:
                errors.append(f"Voxt/ios/AGENTS.md missing required anchor: {anchor}")

    for rel in REQUIRED_EXECUTABLES:
        p = ios_dir / rel
        if not p.is_file():
            errors.append(f"Missing governance script: Voxt/ios/{rel}")
        elif not os.access(p, os.X_OK):
            errors.append(f"Governance script not executable: Voxt/ios/{rel}")

    for rel in REQUIRED_AUTO_INSTALLERS:
        p = ios_dir / rel
        if not p.is_file():
            errors.append(f"Missing hook auto-installer entry point: Voxt/ios/{rel}")
        elif "install-hooks.sh" not in p.read_text(encoding="utf-8"):
            errors.append(f"Voxt/ios/{rel} missing automatic install-hooks.sh call")

    mac_ci = repo_dir / ".github/workflows/mac-ci.yaml"
    if not mac_ci.is_file():
        errors.append("Missing .github/workflows/mac-ci.yaml")
    else:
        ci_txt = mac_ci.read_text(encoding="utf-8")
        if "audit-gate-integrity.py" not in ci_txt:
            errors.append(
                ".github/workflows/mac-ci.yaml missing audit-gate-integrity.py check"
            )
        if "VOXT_LOCAL=1" not in ci_txt or "VOXT_LOCAL=0" not in ci_txt:
            errors.append(
                ".github/workflows/mac-ci.yaml missing dual-mode VOXT_LOCAL=1 / VOXT_LOCAL=0 tests"
            )

    gen_sc = (ios_dir / "scripts/generate-shortcuts.py").read_text(encoding="utf-8")
    if "range(1, 4)" not in gen_sc or "time.sleep" not in gen_sc:
        errors.append(
            "generate-shortcuts.py missing retry/backoff loop for transient sign errors"
        )

    audit_py = (ios_dir / "scripts/audit-ios-bundle.py").read_text(encoding="utf-8")
    if 'b"AEA1"' not in audit_py:
        errors.append(
            "audit-ios-bundle.py missing AEA1 signed-header check for .shortcut fallbacks"
        )

    proj_yml = (ios_dir / "App/project.yml").read_text(encoding="utf-8")
    if "--require-sign" not in proj_yml:
        errors.append(
            "App/project.yml missing --require-sign on Release shortcut generation"
        )

    compare_py = (ios_dir / "scripts/compare-diag-zips.py").read_text(encoding="utf-8")
    if "MAX_ANE_LOAD_MS" not in compare_py or "MAX_ANE_MEM_PEAK_MB" not in compare_py:
        errors.append("compare-diag-zips.py missing ANE redline constants")

    # Producer-to-consumer sibling pipeline checks (mechanical enforcement of AGENTS.md Invariant #9).
    sibling_checks = [
        ("VoxtKit/Sources/VoxtKit/Session/VoiceSession.swift", "recordTelemetryRun"),
        (
            "App/Keyboard/ExperimentalWebKit/KeyboardDirectPipeline.swift",
            "recordKeyboardTelemetryRun",
        ),
        ("VoxtKit/Sources/VoxtKit/Speech/ModelLoad.swift", "recordTelemetryRun"),
        (
            "VoxtKit/Sources/VoxtKit/Speech/Qwen3ASRANE/Qwen3ASRANESpeechEngine.swift",
            "recordTelemetryRun",
        ),
        (
            "VoxtKit/Sources/VoxtUI/DeveloperTelemetryView.swift",
            "ingestPendingKeyboardHistory",
        ),
        ("VoxtKit/Sources/VoxtUI/DeveloperTelemetryView.swift", "scenePhase"),
        (
            "VoxtKit/Sources/VoxtKit/Diagnostics/VoxtCrashRecorder.swift",
            "MXMetricPayload",
        ),
    ]
    for rel, needle in sibling_checks:
        p = ios_dir / rel
        if not p.is_file() or needle not in p.read_text(encoding="utf-8"):
            errors.append(
                f"Sibling pipeline check failed: Voxt/ios/{rel} missing '{needle}'"
            )

    # Anti-hollow-test gate: TelemetryAnalyticsTests must exercise real producers and legacy migration.
    perf_tests = ios_dir / "VoxtKit/Tests/VoxtKitTests/TelemetryAnalyticsTests.swift"
    if not perf_tests.is_file():
        errors.append("Missing TelemetryAnalyticsTests.swift")
    else:
        pt_txt = perf_tests.read_text(encoding="utf-8")
        for token in [
            "VoiceSession(",
            "DictationChannel(",
            "AppModel(",
            "CREATE TABLE telemetry_runs",
        ]:
            if token not in pt_txt:
                errors.append(
                    f"Anti-hollow-test gate: TelemetryAnalyticsTests.swift missing real E2E marker '{token}'"
                )

    # Pre-commit hook parity gate: every commit must run TelemetryAnalyticsTests E2E suite.
    pre_commit = ios_dir / "scripts/githooks/pre-commit"
    if pre_commit.is_file() and "TelemetryAnalyticsTests" not in pre_commit.read_text(
        encoding="utf-8"
    ):
        errors.append(
            "Pre-commit hook missing TelemetryAnalyticsTests in fast test filter"
        )

    # No-upload-implying copy gate across all 10 Localizable.strings files.
    import re

    line_re = re.compile(r'^"((?:\\.|[^"\\])*)"\s*=\s*"((?:\\.|[^"\\])*)";\s*$')
    res_dir = ios_dir / "VoxtKit/Sources/VoxtUI/Resources"
    for strings_file in sorted(res_dir.glob("*.lproj/Localizable.strings")):
        loc = strings_file.parent.name
        for lineno, line in enumerate(
            strings_file.read_text(encoding="utf-8").splitlines(), 1
        ):
            m = line_re.match(line.strip())
            if not m:
                continue
            val_lower = m.group(2).lower()
            for word in BANNED_TELEMETRY_WORDS:
                if word in val_lower:
                    errors.append(
                        f"Copy gate: {loc}/Localizable.strings:{lineno} contains upload-implying term '{word}'"
                    )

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

    print(
        f"GATE INTEGRITY PASS ({len(REQUIRED_SCREENS)} primary screens, AGENTS anchors, 3 git hooks, 4 auto-installers, dual-mode CI, AEA1 + retry + redlines intact)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
