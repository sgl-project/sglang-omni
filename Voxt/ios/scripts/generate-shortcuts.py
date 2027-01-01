#!/usr/bin/env python3
"""Generate and Apple-sign ready-to-import `.shortcut` templates for Voxt iOS.

Each template embeds the builder's own `PRODUCT_BUNDLE_IDENTIFIER` and
`DEVELOPMENT_TEAM` inside `AppIntentDescriptor`, then signs with
`/usr/bin/shortcuts sign --mode anyone` so forks and different developer teams
ship working 1-tap shortcuts pointed at their own app binary.
"""

from __future__ import annotations

import argparse
import hashlib
import plistlib
import shutil
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path
from typing import Any


def deterministic_uuid(name: str) -> str:
    return str(
        uuid.uuid5(uuid.NAMESPACE_URL, f"https://voxt.app/shortcuts/{name}")
    ).upper()


def voxt_action(
    bundle_id: str,
    team_id: str,
    intent_id: str,
    action_uuid: str,
    params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    action_params: dict[str, Any] = {
        "UUID": action_uuid,
        "AppIntentDescriptor": {
            "AppIntentIdentifier": intent_id,
            "BundleIdentifier": bundle_id,
            "Name": "Voxt",
            "TeamIdentifier": team_id,
        },
    }
    if params:
        action_params.update(params)
    return {
        "WFWorkflowActionIdentifier": f"{bundle_id}.{intent_id}",
        "WFWorkflowActionParameters": action_params,
    }


def action_output_token(
    output_uuid: str,
    output_name: str,
    aggrandizements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    ref: dict[str, Any] = {
        "OutputName": output_name,
        "OutputUUID": output_uuid,
        "Type": "ActionOutput",
    }
    if aggrandizements:
        ref["Aggrandizements"] = aggrandizements
    return {
        "Value": {
            "attachmentsByRange": {"{0, 1}": ref},
            "string": "\ufffc",
        },
        "WFSerializationType": "WFTextTokenString",
    }


def action_output_attachment(
    output_uuid: str,
    output_name: str,
    aggrandizements: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    val: dict[str, Any] = {
        "OutputName": output_name,
        "OutputUUID": output_uuid,
        "Type": "ActionOutput",
    }
    if aggrandizements:
        val["Aggrandizements"] = aggrandizements
    return {
        "Value": val,
        "WFSerializationType": "WFTextTokenAttachment",
    }


def repeat_var_token(var_name: str) -> dict[str, Any]:
    return {
        "Value": {
            "attachmentsByRange": {
                "{0, 1}": {
                    "Type": "Variable",
                    "VariableName": var_name,
                }
            },
            "string": "\ufffc",
        },
        "WFSerializationType": "WFTextTokenString",
    }


def wrap_workflow(actions: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "WFWorkflowMinimumClientVersionString": "1113",
        "WFWorkflowMinimumClientVersion": 1113,
        "WFWorkflowIcon": {
            "WFWorkflowIconStartColor": 4282601983,  # neutral dark/slate
            "WFWorkflowIconGlyphNumber": 59511,
        },
        "WFWorkflowClientVersion": "2605.0.5",
        "WFWorkflowOutputContentItemClasses": [],
        "WFWorkflowHasOutputFallback": False,
        "WFWorkflowActions": actions,
        "WFWorkflowInputContentItemClasses": [],
        "WFWorkflowImportQuestions": [],
        "WFWorkflowTypes": [],
        "WFWorkflowHasShortcutInputVariables": False,
    }


PROMPTS = {
    "en": {
        "morning_question": "What did I promise yesterday and what is still open? Answer in 3 short sentences.",
        "weekly_instruction": "Summarize highlights, risks, and next week's priorities.",
        "voice_instruction": "Turn this voice note into a concise task spec with clear acceptance criteria.",
    },
    "zh-Hans": {
        "morning_question": "我昨天答应了哪些事、还有哪些未决问题？用 3 句口语告诉我。",
        "weekly_instruction": "汇总本周重点进展、风险和下周优先事项。",
        "voice_instruction": "把这段口述整理成简洁的任务说明，并列出清晰的验收标准。",
    },
}


def build_templates(
    bundle_id: str, team_id: str, lang: str
) -> dict[str, dict[str, Any]]:
    p = PROMPTS[lang]

    # 1. daily_digest: Summarize Today's Voxt Recordings -> Repeat with Each (Action Items) -> Add New Reminder
    dd_sum = deterministic_uuid(f"daily_digest.{lang}.sum")
    dd_group = deterministic_uuid(f"daily_digest.{lang}.loop")
    dd_rem = deterministic_uuid(f"daily_digest.{lang}.rem")
    daily_digest = wrap_workflow(
        [
            voxt_action(bundle_id, team_id, "SummarizeTodayRecordingsIntent", dd_sum),
            {
                "WFWorkflowActionIdentifier": "is.workflow.actions.repeat.each",
                "WFWorkflowActionParameters": {
                    "GroupingIdentifier": dd_group,
                    "WFControlFlowMode": 0,
                    "WFInput": action_output_attachment(
                        dd_sum,
                        "Voxt Summary",
                        aggrandizements=[
                            {
                                "PropertyName": "Action Items",
                                "PropertyUserInfo": "todos",
                                "Type": "WFPropertyVariableAggrandizement",
                            }
                        ],
                    ),
                },
            },
            {
                "WFWorkflowActionIdentifier": "is.workflow.actions.addnewreminder",
                "WFWorkflowActionParameters": {
                    "UUID": dd_rem,
                    "WFCalendarItemTitle": repeat_var_token("Repeat Item"),
                },
            },
            {
                "WFWorkflowActionIdentifier": "is.workflow.actions.repeat.each",
                "WFWorkflowActionParameters": {
                    "GroupingIdentifier": dd_group,
                    "WFControlFlowMode": 2,
                    "UUID": deterministic_uuid(f"daily_digest.{lang}.endloop"),
                },
            },
        ]
    )

    # 2. morning_memory_brief: Ask Recent Voxt Voice Memory -> Speak Text
    mb_ask = deterministic_uuid(f"morning_memory_brief.{lang}.ask")
    morning_memory_brief = wrap_workflow(
        [
            voxt_action(
                bundle_id,
                team_id,
                "AskRecentVoiceMemoryIntent",
                mb_ask,
                {
                    "window": "last24Hours",
                    "question": p["morning_question"],
                },
            ),
            {
                "WFWorkflowActionIdentifier": "is.workflow.actions.speaktext",
                "WFWorkflowActionParameters": {
                    "WFText": action_output_token(mb_ask, "Answer"),
                },
            },
        ]
    )

    # 3. weekly_mcp_rollup: Find Voxt Summaries (This Week) -> Combine Voxt Summaries -> Send Summary to Voxt Connector
    wr_find = deterministic_uuid(f"weekly_mcp_rollup.{lang}.find")
    wr_comb = deterministic_uuid(f"weekly_mcp_rollup.{lang}.combine")
    wr_send = deterministic_uuid(f"weekly_mcp_rollup.{lang}.send")
    weekly_mcp_rollup = wrap_workflow(
        [
            voxt_action(
                bundle_id,
                team_id,
                "FindVoxtSummariesIntent",
                wr_find,
                {
                    "window": "last7Days",
                    "limit": 20,
                },
            ),
            voxt_action(
                bundle_id,
                team_id,
                "CombineVoxtSummariesIntent",
                wr_comb,
                {
                    "summaries": action_output_attachment(wr_find, "Voxt Summaries"),
                    "instruction": p["weekly_instruction"],
                },
            ),
            voxt_action(
                bundle_id,
                team_id,
                "SendSummaryToVoxtConnectorIntent",
                wr_send,
                {
                    "summary": action_output_attachment(wr_comb, "Combined Summary"),
                },
            ),
        ]
    )

    # 4. voice_to_custom_mcp: Get Latest Transcript -> Process Text with Voxt -> Copy to Clipboard -> Show Result
    vm_get = deterministic_uuid(f"voice_to_custom_mcp.{lang}.get")
    vm_proc = deterministic_uuid(f"voice_to_custom_mcp.{lang}.proc")
    vm_clip = deterministic_uuid(f"voice_to_custom_mcp.{lang}.clip")
    voice_to_custom_mcp = wrap_workflow(
        [
            voxt_action(bundle_id, team_id, "GetLatestTranscriptIntent", vm_get),
            voxt_action(
                bundle_id,
                team_id,
                "ProcessTextWithVoxtIntent",
                vm_proc,
                {
                    "text": action_output_token(vm_get, "Transcript"),
                    "mode": "custom",
                    "instruction": p["voice_instruction"],
                },
            ),
            {
                "WFWorkflowActionIdentifier": "is.workflow.actions.setclipboard",
                "WFWorkflowActionParameters": {
                    "UUID": vm_clip,
                    "WFInput": action_output_attachment(vm_proc, "Processed Text"),
                },
            },
            {
                "WFWorkflowActionIdentifier": "is.workflow.actions.showresult",
                "WFWorkflowActionParameters": {
                    "Text": action_output_token(vm_proc, "Processed Text"),
                },
            },
        ]
    )

    # 5. meeting_focus_autopilot: Toggle Voxt Recording (bindable to Meeting Focus / Action Button / Back Tap)
    mf_toggle = deterministic_uuid(f"meeting_focus_autopilot.{lang}.toggle")
    meeting_focus_autopilot = wrap_workflow(
        [
            voxt_action(bundle_id, team_id, "ToggleVoxtRecordingIntent", mf_toggle),
        ]
    )

    return {
        "daily_digest": daily_digest,
        "morning_memory_brief": morning_memory_brief,
        "weekly_mcp_rollup": weekly_mcp_rollup,
        "voice_to_custom_mcp": voice_to_custom_mcp,
        "meeting_focus_autopilot": meeting_focus_autopilot,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate and sign Voxt Apple Shortcuts templates."
    )
    parser.add_argument("--bundle-id", required=True)
    parser.add_argument("--team-id", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--require-sign", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    bundle_id = args.bundle_id.strip() or "dev.hehehai.voxtnew.ios"
    team_id = args.team_id.strip() or "0000000000"

    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16]
    stamp_value = f"{script_hash}|{bundle_id}|{team_id}\n"
    stamp_file = out_dir / ".stamp"

    expected_files = [
        out_dir / f"{tid}.{lang}.shortcut"
        for lang in ("en", "zh-Hans")
        for tid in (
            "daily_digest",
            "morning_memory_brief",
            "weekly_mcp_rollup",
            "voice_to_custom_mcp",
            "meeting_focus_autopilot",
        )
    ]

    if stamp_file.exists() and stamp_file.read_text(encoding="utf-8") == stamp_value:
        if all(p.exists() and p.read_bytes()[:4] == b"AEA1" for p in expected_files):
            print(
                f"[generate-shortcuts] up-to-date ({len(expected_files)} signed templates for {bundle_id} / {team_id})"
            )
            return 0

    shortcuts_bin = shutil.which("shortcuts")
    if not shortcuts_bin:
        msg = "[generate-shortcuts] warning: /usr/bin/shortcuts not found; skipping signing"
        if args.require_sign:
            print(msg, file=sys.stderr)
            return 1
        print(msg)
        return 0

    with tempfile.TemporaryDirectory(prefix="voxt-shortcuts-") as tmp:
        tmp_dir = Path(tmp)
        for lang in ("en", "zh-Hans"):
            templates = build_templates(bundle_id, team_id, lang)
            for tid, payload in templates.items():
                raw_path = tmp_dir / f"{tid}.{lang}.raw.shortcut"
                tmp_signed_path = tmp_dir / f"{tid}.{lang}.signed.shortcut"
                signed_path = out_dir / f"{tid}.{lang}.shortcut"
                with raw_path.open("wb") as f:
                    plistlib.dump(payload, f, fmt=plistlib.FMT_BINARY)
                proc = subprocess.run(
                    [
                        shortcuts_bin,
                        "sign",
                        "--mode",
                        "anyone",
                        "--input",
                        str(raw_path),
                        "--output",
                        str(tmp_signed_path),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                if proc.returncode != 0:
                    err = (proc.stderr or proc.stdout).strip()
                    msg = f"[generate-shortcuts] sign failed for {tid}.{lang}: {err}"
                    if args.require_sign:
                        print(msg, file=sys.stderr)
                        return 1
                    # Developers and CI builders are not always signed into iCloud.
                    # Keep the app bundle usable in that case: the bundle audit accepts
                    # a readable local fallback, while --require-sign above still
                    # refuses to produce a distribution build without Apple signatures.
                    shutil.copy2(raw_path, signed_path)
                    print(msg + "; wrote an unsigned local fallback")
                    continue
                header = tmp_signed_path.read_bytes()[:4]
                if header != b"AEA1":
                    msg = f"[generate-shortcuts] invalid signed header for {tid}.{lang}: {header!r}"
                    if args.require_sign:
                        print(msg, file=sys.stderr)
                        return 1
                    print(msg)
                    return 0
                shutil.copy2(tmp_signed_path, signed_path)

    stamp_file.write_text(stamp_value, encoding="utf-8")
    print(
        f"[generate-shortcuts] generated and signed {len(expected_files)} templates in {out_dir}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
