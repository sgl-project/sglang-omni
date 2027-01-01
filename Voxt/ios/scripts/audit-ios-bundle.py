#!/usr/bin/env python3
"""
Compiled iOS App Bundle Auditor for Voxt Mobile (headless — zero Simulator GUI).

Verifies real compiled build artifacts inside `Voxt.app` so regressions in
AppIntents metadata, Siri/Spotlight navigation protocols, extension localization,
background audio modes, or Shortcuts assets are caught mechanically before
TestFlight archive or push.

Usage:
  python3 Voxt/ios/scripts/audit-ios-bundle.py <path/to/Voxt.app>
  python3 Voxt/ios/scripts/audit-ios-bundle.py --release <path/to/Voxt.app>
  python3 Voxt/ios/scripts/audit-ios-bundle.py --require-icloud-links <path/to/Voxt.app>
"""

from __future__ import annotations

import argparse
import json
import plistlib
import re
import shutil
import subprocess
import sys
from pathlib import Path

ICLOUD_SHORTCUT_URL_RE = re.compile(
    r"^https://www\.icloud\.com/shortcuts/[A-Za-z0-9_-]+/?$"
)

AUDIO_INTENTS = (
    "StartVoxtRecordingIntent",
    "ToggleVoxtRecordingIntent",
    "StartVoxtRecordingWithModeIntent",
)

OPEN_ENTITY_INTENTS = (
    "OpenVoxtSummaryIntent",
    "OpenVoxtRecordingIntent",
)

REQUIRED_EXTENSIONS = (
    "VoxtKeyboardExtension.appex",
    "VoxtLiveActivityExtension.appex",
)

REQUIRED_LPROJS = ("en.lproj", "zh-Hans.lproj")


def load_plist_or_strings(path: Path) -> tuple[dict | None, str | None]:
    """Validate and parse a `.plist` or `.strings` file (binary, XML, or OpenStep)."""
    plutil = shutil.which("plutil")
    if plutil:
        lint = subprocess.run(
            [plutil, "-lint", "-s", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if lint.returncode != 0:
            msg = (lint.stderr or lint.stdout).strip() or "plutil -lint failed"
            return None, f"{path.name}: invalid plist/strings ({msg})"

        conv = subprocess.run(
            [plutil, "-convert", "json", "-o", "-", str(path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        if conv.returncode != 0:
            msg = (conv.stderr or conv.stdout).strip() or "plutil -convert json failed"
            return None, f"{path.name}: could not convert to JSON ({msg})"
        try:
            data = json.loads(conv.stdout)
        except json.JSONDecodeError as exc:
            return None, f"{path.name}: JSON decode error after plutil ({exc})"
        if not isinstance(data, dict):
            return (
                None,
                f"{path.name}: expected top-level dictionary, got {type(data).__name__}",
            )
        return data, None

    try:
        with path.open("rb") as f:
            data = plistlib.load(f)
    except Exception as exc:
        return None, f"{path.name}: plistlib parse error ({exc})"
    if not isinstance(data, dict):
        return (
            None,
            f"{path.name}: expected top-level dictionary, got {type(data).__name__}",
        )
    return data, None


def find_lproj_dirs(container: Path, lproj_name: str) -> list[Path]:
    """Find `<lproj_name>` directly in `container` or inside `*.bundle/` within `container`."""
    found: list[Path] = []
    direct = container / lproj_name
    if direct.is_dir():
        found.append(direct)
    for child in sorted(container.iterdir()):
        if child.is_dir() and child.name.endswith(".bundle"):
            nested = child / lproj_name
            if nested.is_dir():
                found.append(nested)
    return found


def has_localization_payload(lproj_dir: Path) -> bool:
    for item in lproj_dir.iterdir():
        if item.is_file() and item.suffix in (".strings", ".stringsdict", ".loctable"):
            if item.stat().st_size > 0:
                return True
    return False


def audit_bundle(
    app_path: Path, release: bool = False, require_icloud_links: bool = False
) -> dict:
    failures: list[str] = []
    checks: list[dict] = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            failures.append(f"[{name}] {detail}")

    if not app_path.is_dir():
        record("bundle", False, f"App bundle directory does not exist: {app_path}")
        return {"app": str(app_path), "checks": checks, "failures": failures}

    # 1. Info.plist & UIBackgroundModes
    info_path = app_path / "Info.plist"
    if not info_path.is_file():
        record("info_plist", False, "Missing Info.plist in app bundle")
    else:
        info, err = load_plist_or_strings(info_path)
        if err or info is None:
            record("info_plist", False, err or "Failed to load Info.plist")
        else:
            bg_modes = info.get("UIBackgroundModes")
            if isinstance(bg_modes, list) and "audio" in bg_modes:
                record("background_audio", True, f"UIBackgroundModes={bg_modes}")
            else:
                record(
                    "background_audio",
                    False,
                    f"Info.plist UIBackgroundModes missing 'audio' (got {bg_modes!r})",
                )

            if release:
                short_ver = str(info.get("CFBundleShortVersionString") or "").strip()
                build_ver = str(info.get("CFBundleVersion") or "").strip()
                exe_name = str(info.get("CFBundleExecutable") or "").strip()
                exe_ok = (
                    bool(exe_name)
                    and (app_path / exe_name).is_file()
                    and (app_path / exe_name).stat().st_size > 0
                )
                ver_ok = bool(short_ver) and build_ver.isdigit() and int(build_ver) > 0
                record(
                    "release_metadata",
                    ver_ok and exe_ok,
                    f"version={short_ver} ({build_ver}), executable={exe_name} (present={exe_ok})",
                )

    # 2. AppIntents metadata (Metadata.appintents/extract.actionsdata)
    actions_path = app_path / "Metadata.appintents" / "extract.actionsdata"
    actions: dict = {}
    if not actions_path.is_file():
        record(
            "appintents_metadata",
            False,
            "Missing Metadata.appintents/extract.actionsdata",
        )
    else:
        try:
            raw_actions = json.loads(actions_path.read_text(encoding="utf-8"))
            actions = (
                raw_actions.get("actions") if isinstance(raw_actions, dict) else {}
            )
            if not isinstance(actions, dict) or not actions:
                record(
                    "appintents_metadata",
                    False,
                    "extract.actionsdata has empty/invalid 'actions' dictionary",
                )
                actions = {}
            else:
                record(
                    "appintents_metadata",
                    True,
                    f"Loaded {len(actions)} extracted AppIntents actions",
                )
        except Exception as exc:
            record(
                "appintents_metadata",
                False,
                f"Failed to parse extract.actionsdata JSON: {exc}",
            )

    if actions:
        # 2a. Audio recording intents must not emit ProvidesDialog (outputFlags == 0) and must have valid supportedModes.
        for intent_name in AUDIO_INTENTS:
            action = actions.get(intent_name)
            if not isinstance(action, dict):
                record(
                    f"intent:{intent_name}",
                    False,
                    f"Missing {intent_name} in extract.actionsdata",
                )
                continue
            out_flags = action.get("outputFlags")
            modes = action.get("supportedModes")
            protos = action.get("systemProtocols") or []
            issues: list[str] = []
            if out_flags != 0:
                issues.append(
                    f"outputFlags={out_flags!r} (expected 0; non-zero ProvidesDialog interrupts Siri)"
                )
            # IntentModes bitmask: bit 0 (1) = .background, bit 3 (8) = .foreground(.dynamic) -> 9.
            if not isinstance(modes, int) or (modes & 1) == 0 or (modes & 8) == 0:
                issues.append(
                    f"supportedModes={modes!r} (expected bitmask with background(1) & foreground.dynamic(8), e.g. 9)"
                )
            if not any(
                isinstance(p, str) and p.endswith(".AudioRecording") for p in protos
            ):
                issues.append(
                    f"systemProtocols={protos!r} missing AudioRecording protocol"
                )
            record(
                f"intent:{intent_name}",
                not issues,
                (
                    "outputFlags=0, supportedModes=%r, AudioRecording=ok" % (modes,)
                    if not issues
                    else "; ".join(issues)
                ),
            )

        # 2b. OpenEntity intents for Siri / Spotlight tap-to-open.
        for intent_name in OPEN_ENTITY_INTENTS:
            action = actions.get(intent_name)
            if not isinstance(action, dict):
                record(
                    f"intent:{intent_name}",
                    False,
                    f"Missing {intent_name} in extract.actionsdata",
                )
                continue
            protos = action.get("systemProtocols") or []
            has_open_entity = any(
                isinstance(p, str) and p.endswith(".OpenEntity") for p in protos
            )
            record(
                f"intent:{intent_name}",
                has_open_entity,
                (
                    f"systemProtocols={protos}"
                    if has_open_entity
                    else f"Missing OpenEntity protocol in systemProtocols={protos!r}"
                ),
            )

    # 3. Main app zh-Hans localization & AppIntents title coverage
    zh_dir = app_path / "zh-Hans.lproj"
    loc_path = zh_dir / "Localizable.strings"
    sc_path = zh_dir / "AppShortcuts.strings"

    zh_loc: dict | None = None
    if not loc_path.is_file():
        record(
            "l10n:zh-Hans:Localizable",
            False,
            "Missing zh-Hans.lproj/Localizable.strings",
        )
    else:
        zh_loc, err = load_plist_or_strings(loc_path)
        if err or zh_loc is None:
            record(
                "l10n:zh-Hans:Localizable",
                False,
                err or "Failed to load zh-Hans Localizable.strings",
            )
        else:
            record(
                "l10n:zh-Hans:Localizable",
                len(zh_loc) > 0,
                f"Valid strings file ({len(zh_loc)} keys)",
            )

    if not sc_path.is_file():
        record(
            "l10n:zh-Hans:AppShortcuts",
            False,
            "Missing zh-Hans.lproj/AppShortcuts.strings",
        )
    else:
        zh_sc, err = load_plist_or_strings(sc_path)
        if err or zh_sc is None:
            record(
                "l10n:zh-Hans:AppShortcuts",
                False,
                err or "Failed to load zh-Hans AppShortcuts.strings",
            )
        elif not zh_sc:
            record(
                "l10n:zh-Hans:AppShortcuts",
                False,
                "zh-Hans.lproj/AppShortcuts.strings has 0 entries",
            )
        else:
            record(
                "l10n:zh-Hans:AppShortcuts",
                True,
                f"Valid AppShortcuts.strings ({len(zh_sc)} phrases)",
            )

    if actions and zh_loc is not None:
        missing_titles: list[str] = []
        checked_titles = 0
        for intent_name, action in sorted(actions.items()):
            if not isinstance(action, dict):
                continue
            title_obj = action.get("title")
            title_key = title_obj.get("key") if isinstance(title_obj, dict) else None
            if not isinstance(title_key, str) or not title_key.strip():
                continue
            checked_titles += 1
            translated = zh_loc.get(title_key)
            if not isinstance(translated, str) or not translated.strip():
                missing_titles.append(f"{intent_name}:'{title_key}'")
        if missing_titles:
            preview = ", ".join(missing_titles[:10])
            suffix = (
                f" (+{len(missing_titles) - 10} more)"
                if len(missing_titles) > 10
                else ""
            )
            record(
                "l10n:zh-Hans:appintents_titles",
                False,
                f"{len(missing_titles)}/{checked_titles} AppIntents action titles missing from zh-Hans Localizable.strings: {preview}{suffix}",
            )
        else:
            record(
                "l10n:zh-Hans:appintents_titles",
                True,
                f"All {checked_titles} AppIntents action titles covered in zh-Hans Localizable.strings",
            )

    # 4. PlugIns extensions & .lproj bundles
    plugins_dir = app_path / "PlugIns"
    for ext_name in REQUIRED_EXTENSIONS:
        ext_path = plugins_dir / ext_name
        if not ext_path.is_dir():
            record(f"extension:{ext_name}", False, f"Missing PlugIns/{ext_name}")
            continue
        missing_lprojs: list[str] = []
        invalid_strings: list[str] = []
        located: list[str] = []
        for lproj_name in REQUIRED_LPROJS:
            matches = find_lproj_dirs(ext_path, lproj_name)
            valid_matches = [m for m in matches if has_localization_payload(m)]
            if not valid_matches:
                missing_lprojs.append(lproj_name)
            else:
                rel = valid_matches[0].relative_to(ext_path)
                located.append(str(rel))
                for sfile in valid_matches[0].glob("*.strings"):
                    _, serr = load_plist_or_strings(sfile)
                    if serr:
                        invalid_strings.append(f"{rel}/{sfile.name}: {serr}")
        if missing_lprojs or invalid_strings:
            parts: list[str] = []
            if missing_lprojs:
                parts.append(f"missing populated {', '.join(missing_lprojs)}")
            if invalid_strings:
                parts.append("; ".join(invalid_strings))
            record(f"extension:{ext_name}", False, "; ".join(parts))
        else:
            record(f"extension:{ext_name}", True, f"shipped {', '.join(located)}")

        # Guard against duplicate discoverable StartVoxtRecordingIntent in LiveActivity extension
        if ext_name == "VoxtLiveActivityExtension.appex":
            ext_actions_path = ext_path / "Metadata.appintents" / "extract.actionsdata"
            if ext_actions_path.is_file():
                try:
                    ext_data = json.loads(ext_actions_path.read_text(encoding="utf-8"))
                    ext_actions = (
                        ext_data.get("actions") if isinstance(ext_data, dict) else {}
                    )
                    start_intent = (
                        ext_actions.get("StartVoxtRecordingIntent")
                        if isinstance(ext_actions, dict)
                        else None
                    )
                    if (
                        isinstance(start_intent, dict)
                        and start_intent.get("isDiscoverable") is not False
                    ):
                        record(
                            "extension:liveactivity_no_dup_intent",
                            False,
                            f"LiveActivity StartVoxtRecordingIntent has isDiscoverable={start_intent.get('isDiscoverable')!r} (must be False)",
                        )
                    else:
                        record(
                            "extension:liveactivity_no_dup_intent",
                            True,
                            "LiveActivity StartVoxtRecordingIntent is non-discoverable",
                        )
                except Exception as exc:
                    record(
                        "extension:liveactivity_no_dup_intent",
                        False,
                        f"Invalid LiveActivity extract.actionsdata: {exc}",
                    )

    # 5. Shortcuts assets (ShortcutLinks.json & ShortcutTemplates/*.shortcut)
    links_path = app_path / "ShortcutLinks.json"
    templates_dir = app_path / "ShortcutTemplates"
    if not links_path.is_file():
        record("shortcuts:links_json", False, "Missing ShortcutLinks.json in Voxt.app")
    else:
        try:
            links_doc = json.loads(links_path.read_text(encoding="utf-8"))
        except Exception as exc:
            record("shortcuts:links_json", False, f"Invalid ShortcutLinks.json: {exc}")
            links_doc = None

        if isinstance(links_doc, dict):
            links = links_doc.get("links")
            if not isinstance(links, dict) or not links:
                record(
                    "shortcuts:links_json",
                    False,
                    "ShortcutLinks.json missing non-empty 'links' object",
                )
            else:
                sc_errors: list[str] = []
                icloud_count = 0
                fallback_count = 0
                for template_id, locale_map in sorted(links.items()):
                    if not isinstance(locale_map, dict) or not locale_map:
                        sc_errors.append(
                            f"{template_id}: expected non-empty locale map"
                        )
                        continue
                    for locale, raw_url in sorted(locale_map.items()):
                        if not isinstance(raw_url, str):
                            sc_errors.append(
                                f"{template_id}.{locale}: URL must be a string, got {type(raw_url).__name__}"
                            )
                            continue
                        url = raw_url.strip()
                        if url:
                            if not ICLOUD_SHORTCUT_URL_RE.match(url):
                                sc_errors.append(
                                    f"{template_id}.{locale}: invalid iCloud Shortcut URL {url!r} "
                                    "(must match https://www.icloud.com/shortcuts/<id>)"
                                )
                            else:
                                icloud_count += 1
                        else:
                            if require_icloud_links:
                                sc_errors.append(
                                    f"{template_id}.{locale}: empty iCloud URL (--require-icloud-links set)"
                                )
                            else:
                                fallback = (
                                    templates_dir / f"{template_id}.{locale}.shortcut"
                                )
                                if (
                                    not fallback.is_file()
                                    or fallback.stat().st_size == 0
                                ):
                                    sc_errors.append(
                                        f"{template_id}.{locale}: URL is empty and fallback ShortcutTemplates/{fallback.name} is missing or empty"
                                    )
                                elif fallback.read_bytes()[:4] != b"AEA1":
                                    sc_errors.append(
                                        f"{template_id}.{locale}: fallback ShortcutTemplates/{fallback.name} is missing AEA1 Apple-signed header"
                                    )
                                else:
                                    fallback_count += 1
                if sc_errors:
                    record("shortcuts:assets", False, "; ".join(sc_errors))
                else:
                    record(
                        "shortcuts:assets",
                        True,
                        f"Validated {len(links)} templates ({icloud_count} iCloud URLs, {fallback_count} local .shortcut fallbacks)",
                    )
        elif links_doc is not None:
            record(
                "shortcuts:links_json",
                False,
                "ShortcutLinks.json top-level value must be a JSON object",
            )

    # 6. Privacy manifests (ITMS-91053): main app + both app extensions must bundle a valid PrivacyInfo.xcprivacy.
    privacy_targets = [
        ("privacy:main", app_path / "PrivacyInfo.xcprivacy"),
        (
            "privacy:keyboard",
            app_path
            / "PlugIns"
            / "VoxtKeyboardExtension.appex"
            / "PrivacyInfo.xcprivacy",
        ),
        (
            "privacy:liveactivity",
            app_path
            / "PlugIns"
            / "VoxtLiveActivityExtension.appex"
            / "PrivacyInfo.xcprivacy",
        ),
    ]
    for check_name, manifest_path in privacy_targets:
        if not manifest_path.is_file():
            record(check_name, False, f"Missing {manifest_path.relative_to(app_path)}")
            continue
        doc, err = load_plist_or_strings(manifest_path)
        if err or not isinstance(doc, dict):
            record(
                check_name,
                False,
                err or f"Invalid plist at {manifest_path.relative_to(app_path)}",
            )
            continue
        tracking = doc.get("NSPrivacyTracking")
        api_types = doc.get("NSPrivacyAccessedAPITypes")
        ok = (tracking is False) and isinstance(api_types, list) and len(api_types) > 0
        record(
            check_name,
            ok,
            (
                f"Valid manifest (tracking=False, {len(api_types)} API categories)"
                if ok
                else f"Expected NSPrivacyTracking=False and non-empty NSPrivacyAccessedAPITypes (got tracking={tracking!r}, apis={len(api_types) if isinstance(api_types, list) else type(api_types).__name__})"
            ),
        )

    return {"app": str(app_path), "checks": checks, "failures": failures}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Audit compiled Voxt.app iOS bundle metadata, extensions, and assets"
    )
    parser.add_argument("app_path", help="Path to compiled Voxt.app bundle")
    parser.add_argument(
        "--release", action="store_true", help="Enforce Release bundle metadata checks"
    )
    parser.add_argument(
        "--require-icloud-links",
        action="store_true",
        help="Fail if any ShortcutLinks.json URL is empty (disallows .shortcut template fallback)",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON audit report")
    args = parser.parse_args()

    result = audit_bundle(
        Path(args.app_path),
        release=args.release,
        require_icloud_links=args.require_icloud_links,
    )

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(f"=== iOS Bundle Audit: {result['app']} ===")
        for chk in result["checks"]:
            tag = "PASS" if chk["ok"] else "FAIL"
            print(f"  [{tag}] {chk['name']}: {chk['detail']}")
        if result["failures"]:
            print(f"AUDIT FAILED ({len(result['failures'])} issue(s))", file=sys.stderr)
        else:
            print(f"AUDIT PASS ({len(result['checks'])} checks clean)")

    return 0 if not result["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
