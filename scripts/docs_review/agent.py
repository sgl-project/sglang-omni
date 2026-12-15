# SPDX-License-Identifier: Apache-2.0
"""Tool-using documentation reviewer: read-only git tools on the reviewed commit."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field, ValidationError

from scripts.docs_review.collect import (
    DOCUMENTATION_SUFFIXES as DOCUMENTATION_SUFFIX_SET,
)
from scripts.docs_review.collect import run_git
from scripts.docs_review.developer_reference import render_developer_reference_summary
from scripts.docs_review.models import DeveloperReferenceChanges, Finding
from scripts.docs_review.transport import (
    ChatMessage,
    ChatSender,
    ReviewerError,
    ToolDefinition,
    ToolFunctionDefinition,
)

PROMPT_PATHS = tuple(
    Path(__file__).with_name(name) for name in ("skill.md", "memory.md")
)
DOCUMENTATION_SUFFIXES = tuple(sorted(DOCUMENTATION_SUFFIX_SET))
SUBMIT_TOOL_NAME = "submit_findings"
MAX_TOOL_RESULT_CHARACTERS = 6000
DEFAULT_READ_LINE_COUNT = 200
MAX_PULL_REQUEST_TEXT_CHARACTERS = 4000
MAX_DOCUMENTATION_DIFF_CHARACTERS = 60000
MAX_CODE_DIFF_CHARACTERS = 15000
REMINDER_ROUNDS_BEFORE_LIMIT = 2
REMINDER_TEXT = "Two turns left: finish verifying, then call submit_findings."
LAST_ROUND_TEXT = "Turn limit reached: call submit_findings now."
SUBMISSION_REQUEST_TEXT = (
    "Call submit_findings with your verified findings (or an empty list)."
)

TOOL_DEFINITIONS = [
    ToolDefinition(
        function=ToolFunctionDefinition(
            name="read_file",
            description="Read lines of a file at the reviewed commit (1-based, inclusive).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        )
    ),
    ToolDefinition(
        function=ToolFunctionDefinition(
            name="grep",
            description="git grep -n -E at the reviewed commit. Optional path limits the search (dir or glob).",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "ignore_case": {"type": "boolean"},
                },
                "required": ["pattern"],
            },
        )
    ),
    ToolDefinition(
        function=ToolFunctionDefinition(
            name="list_dir",
            description="List entries of a directory at the reviewed commit.",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    ),
    ToolDefinition(
        function=ToolFunctionDefinition(
            name=SUBMIT_TOOL_NAME,
            description="Submit the final verified findings (call once).",
            parameters={
                "type": "object",
                "properties": {
                    "findings": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file_path": {"type": "string"},
                                "line_start": {"type": "integer"},
                                "line_end": {"type": "integer"},
                                "rule_id": {"type": "string"},
                                "quote": {"type": "string"},
                                "claim": {"type": "string"},
                                "evidence_file_path": {"type": "string"},
                                "evidence_line_start": {"type": "integer"},
                                "evidence_line_end": {"type": "integer"},
                                "evidence_quote": {"type": "string"},
                                "impact": {"type": "string"},
                                "certainty": {
                                    "type": "string",
                                    "enum": ["high", "medium", "low"],
                                },
                                "needs_reviewer_check": {"type": "boolean"},
                                "check_command": {"type": "string"},
                                "suggested_fix": {"type": "string"},
                                "parameter_absence_from_search": {"type": "boolean"},
                                "parameter_name": {"type": "string"},
                            },
                            "required": [
                                "file_path",
                                "line_start",
                                "line_end",
                                "rule_id",
                                "quote",
                                "claim",
                                "evidence_file_path",
                                "evidence_line_start",
                                "evidence_line_end",
                                "evidence_quote",
                            ],
                        },
                    }
                },
                "required": ["findings"],
            },
        )
    ),
]


class ReadFileArguments(BaseModel):
    path: str
    start_line: int | None = None
    end_line: int | None = None


class GrepArguments(BaseModel):
    pattern: str
    path: str = ""
    ignore_case: bool = False


class ListDirectoryArguments(BaseModel):
    path: str


class SubmittedFinding(BaseModel):
    """A finding as the tool loop submits it, before it becomes a report Finding."""

    file_path: str
    line_start: int = Field(ge=1)
    line_end: int = Field(ge=1)
    rule_id: str
    quote: str
    claim: str
    evidence_file_path: str | None = None
    evidence_line_start: int | None = None
    evidence_line_end: int | None = None
    evidence_quote: str | None = None
    impact: str = ""
    certainty: str = ""
    needs_reviewer_check: bool = False
    check_command: str = ""
    suggested_fix: str = ""
    parameter_absence_from_search: bool = False
    parameter_name: str = ""


class SubmitArguments(BaseModel):
    findings: list[SubmittedFinding] = Field(default_factory=list)


def read_tool_prompt() -> str:
    return "\n\n".join(path.read_text(encoding="utf-8") for path in PROMPT_PATHS)


def agent_fingerprint() -> str:
    """Everything the model sees besides the prompt and the review input, for the cache key."""
    return json.dumps(
        {
            "tools": [tool.model_dump() for tool in TOOL_DEFINITIONS],
            "limits": [
                MAX_TOOL_RESULT_CHARACTERS,
                DEFAULT_READ_LINE_COUNT,
                MAX_PULL_REQUEST_TEXT_CHARACTERS,
                MAX_DOCUMENTATION_DIFF_CHARACTERS,
                MAX_CODE_DIFF_CHARACTERS,
                REMINDER_ROUNDS_BEFORE_LIMIT,
            ],
            "texts": [REMINDER_TEXT, LAST_ROUND_TEXT, SUBMISSION_REQUEST_TEXT],
        },
        sort_keys=True,
    )


def git_output(
    repository: Path, arguments: list[str], is_no_match_allowed: bool = False
) -> str:
    """Run a read-only git command; exit status 1 is accepted only for git grep's no match."""
    completed = run_git(repository, arguments)
    if completed.returncode == 0 or (is_no_match_allowed and completed.returncode == 1):
        return completed.stdout
    else:
        raise RuntimeError(completed.stderr.strip()[:500])


def clip(text: str, character_limit: int) -> str:
    if len(text) <= character_limit:
        return text
    else:
        return (
            text[:character_limit]
            + f"\n... [truncated {len(text) - character_limit} chars]"
        )


@dataclass(kw_only=True)
class RepositoryTools:
    """Read-only views of one commit. Nothing is checked out or executed."""

    repository: Path
    commit_sha: str

    def run(self, tool_name: str, arguments_json: str) -> str:
        try:
            if tool_name == "read_file":
                result = self.read_file(
                    ReadFileArguments.model_validate_json(arguments_json)
                )
            elif tool_name == "grep":
                result = self.grep(GrepArguments.model_validate_json(arguments_json))
            elif tool_name == "list_dir":
                result = self.list_directory(
                    ListDirectoryArguments.model_validate_json(arguments_json)
                )
            else:
                result = f"error: unknown tool {tool_name}"
        except (ValidationError, RuntimeError) as error:
            return f"error: {error}"
        else:
            return clip(result, MAX_TOOL_RESULT_CHARACTERS)

    def read_file(self, arguments: ReadFileArguments) -> str:
        lines = git_output(
            self.repository,
            ["show", f"{self.commit_sha}:{arguments.path.removeprefix('./')}"],
        ).splitlines()
        start_line = max(1, arguments.start_line or 1)
        end_line = min(
            len(lines), arguments.end_line or start_line + DEFAULT_READ_LINE_COUNT - 1
        )
        numbered = "\n".join(
            f"{number}\t{lines[number - 1]}"
            for number in range(start_line, end_line + 1)
        )
        return f"{arguments.path} ({len(lines)} lines), showing {start_line}-{end_line}\n{numbered}"

    def grep(self, arguments: GrepArguments) -> str:
        command = [
            "grep",
            "-n",
            "-E",
            "-I",
            *(["-i"] if arguments.ignore_case else []),
            "-e",
            arguments.pattern,
            self.commit_sha,
        ]
        if arguments.path:
            command += ["--", arguments.path]
        else:
            pass
        matches = git_output(
            self.repository, command, is_no_match_allowed=True
        ).replace(f"{self.commit_sha}:", "")
        if not matches:
            return "(no matches)"
        else:
            pass
        matched_paths = {
            line.split(":", 1)[0] for line in matches.splitlines() if ":" in line
        }
        documentation_paths = sorted(
            path for path in matched_paths if path.endswith(DOCUMENTATION_SUFFIXES)
        )
        code_paths = sorted(
            path for path in matched_paths if not path.endswith(DOCUMENTATION_SUFFIXES)
        )
        if documentation_paths and code_paths:
            return (
                f"[hits in docs ({', '.join(documentation_paths[:4])}) and code ({', '.join(code_paths[:4])}): "
                "compare what the doc states with the code definition before searching further]\n"
                + matches
            )
        else:
            return matches

    def list_directory(self, arguments: ListDirectoryArguments) -> str:
        directory = arguments.path.removeprefix("./").strip("/")
        if directory in ("", "."):
            target = f"{self.commit_sha}:"
        else:
            target = f"{self.commit_sha}:{directory}"
        return (
            git_output(self.repository, ["ls-tree", "--name-only", target])
            or "(empty or missing)"
        )


def render_review_input(
    repository: Path,
    base_commit_sha: str,
    head_commit_sha: str,
    pull_request_number: int,
    pull_request_title: str,
    pull_request_text: str,
    developer_reference: DeveloperReferenceChanges | None = None,
) -> str:
    """First user message in tool mode: the PR's own changes from the merge base."""
    commit_range = f"{base_commit_sha}...{head_commit_sha}"
    changed_paths = [
        path
        for path in git_output(
            repository, ["diff", "--name-only", commit_range]
        ).splitlines()
        if path
    ]
    documentation_paths = [
        path for path in changed_paths if path.endswith(DOCUMENTATION_SUFFIXES)
    ]
    code_paths = [
        path for path in changed_paths if not path.endswith(DOCUMENTATION_SUFFIXES)
    ]
    if documentation_paths:
        documentation_diff = git_output(
            repository, ["diff", "-U3", commit_range, "--", *documentation_paths]
        )
    else:
        documentation_diff = ""
    if code_paths:
        code_diff = git_output(
            repository, ["diff", "-U2", commit_range, "--", *code_paths]
        )
    else:
        code_diff = ""
    sections = [
        f"# PR #{pull_request_number}: {pull_request_title}",
        "## PR description\n"
        + clip(pull_request_text, MAX_PULL_REQUEST_TEXT_CHARACTERS),
        "## Changed documentation files\n"
        + ("\n".join(documentation_paths) or "(none)"),
        "## Changed code files\n" + ("\n".join(code_paths) or "(none)"),
    ]
    if developer_reference is not None:
        developer_reference_summary = render_developer_reference_summary(
            developer_reference
        )
        if developer_reference_summary:
            sections.append(developer_reference_summary)
        else:
            pass
    else:
        pass
    sections.extend(
        [
            "## Documentation diff\n```diff\n"
            + clip(documentation_diff, MAX_DOCUMENTATION_DIFF_CHARACTERS)
            + "\n```",
            "## Code diff (truncated)\n```diff\n"
            + clip(code_diff, MAX_CODE_DIFF_CHARACTERS)
            + "\n```",
            "Review the documentation changes following the skill. Use the tools to verify, then call submit_findings.",
        ]
    )
    return "\n\n".join(sections)


def report_finding(submitted: SubmittedFinding) -> Finding:
    """Map a submitted finding onto the report schema without dropping it."""
    if submitted.suggested_fix and submitted.check_command:
        suggested_fix = (
            f"{submitted.suggested_fix} (verify with: {submitted.check_command})"
        )
    else:
        suggested_fix = submitted.suggested_fix or submitted.check_command
    return Finding(
        rule_id=submitted.rule_id,
        file_path=submitted.file_path,
        line_start=submitted.line_start,
        line_end=max(submitted.line_start, submitted.line_end),
        quote=submitted.quote,
        claim=submitted.claim,
        evidence_file_path=submitted.evidence_file_path or submitted.file_path,
        evidence_line_start=max(
            1, submitted.evidence_line_start or submitted.line_start
        ),
        evidence_line_end=max(
            1,
            submitted.evidence_line_end
            or submitted.evidence_line_start
            or submitted.line_end,
        ),
        evidence_quote=submitted.evidence_quote or "",
        impact=submitted.impact,
        suggested_fix=suggested_fix,
        change_relation="undetermined",
        certainty=(
            "uncertain"
            if submitted.certainty == "low" or submitted.needs_reviewer_check
            else "supported"
        ),
        parameter_name=submitted.parameter_name,
        parameter_absence_from_text_search=submitted.parameter_absence_from_search,
    )


class ToolUsingReviewer:
    """Runs the review as a bounded tool loop and returns the submitted findings as JSON."""

    def __init__(
        self,
        prompt_text: str,
        tools: RepositoryTools,
        chat_sender: ChatSender,
        max_tool_rounds: int,
    ) -> None:
        assert max_tool_rounds > 0
        self.prompt_text = prompt_text
        self.tools = tools
        self.chat_sender = chat_sender
        self.max_tool_rounds = max_tool_rounds
        self.request_count = 0

    def review(self, review_input: str) -> str:
        """Return the submitted findings as a JSON list in the report schema."""
        messages = [
            ChatMessage(role="system", content=self.prompt_text),
            ChatMessage(role="user", content=review_input),
        ]
        has_asked_for_submission = False
        for round_number in range(1, self.max_tool_rounds + 1):
            is_last_round = round_number == self.max_tool_rounds
            if round_number == self.max_tool_rounds - REMINDER_ROUNDS_BEFORE_LIMIT:
                messages.append(ChatMessage(role="user", content=REMINDER_TEXT))
            else:
                pass
            if is_last_round:
                messages.append(ChatMessage(role="user", content=LAST_ROUND_TEXT))
            else:
                pass
            turn = self.chat_sender.send(
                messages, TOOL_DEFINITIONS, SUBMIT_TOOL_NAME if is_last_round else None
            )
            self.request_count += turn.billed_request_count
            if not turn.tool_calls:
                messages.append(ChatMessage(role="assistant", content=turn.content))
                if has_asked_for_submission:
                    raise ReviewerError("model answered twice without calling a tool")
                else:
                    has_asked_for_submission = True
                    messages.append(
                        ChatMessage(role="user", content=SUBMISSION_REQUEST_TEXT)
                    )
                    continue
            else:
                messages.append(
                    ChatMessage(
                        role="assistant",
                        content=turn.content,
                        tool_calls=turn.tool_calls,
                    )
                )
            submitted_findings: list[SubmittedFinding] | None = None
            for call in turn.tool_calls:
                if call.function.name == SUBMIT_TOOL_NAME:
                    try:
                        submitted_findings = SubmitArguments.model_validate_json(
                            call.function.arguments or "{}"
                        ).findings
                    except ValidationError:
                        result = "error: arguments were not valid JSON"
                    else:
                        result = "submitted"
                else:
                    result = self.tools.run(
                        call.function.name, call.function.arguments or "{}"
                    )
                messages.append(
                    ChatMessage(role="tool", tool_call_id=call.id, content=result)
                )
            if submitted_findings is not None:
                return json.dumps(
                    [
                        report_finding(finding).model_dump()
                        for finding in submitted_findings
                    ]
                )
            else:
                pass
        raise ReviewerError("model did not submit findings within the round limit")
