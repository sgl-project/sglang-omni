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
MIN_USEFUL_TOOL_RESULT_BYTES = 512
DEFAULT_READ_LINE_COUNT = 200
MAX_GREP_PREVIEW_CHARACTERS = 240
DEFAULT_GREP_MATCH_LIMIT = 25
MAX_GREP_MATCH_LIMIT = 100
MAX_GREP_SUMMARY_FILE_COUNT = 10
MAX_PULL_REQUEST_TEXT_CHARACTERS = 4000
MAX_DOCUMENTATION_DIFF_CHARACTERS = 60000
MAX_CODE_DIFF_CHARACTERS = 15000
REMINDER_ROUNDS_BEFORE_LIMIT = 2
REMINDER_TEXT = "Two turns left: finish verifying, then call submit_findings."
LAST_ROUND_TEXT = "Turn limit reached: call submit_findings now."
READ_BUDGET_REACHED_TEXT = (
    "Read budget reached: call submit_findings now with your verified findings "
    "(or an empty list)."
)
READ_BUDGET_EXHAUSTED_TOOL_TEXT = (
    "[read budget exhausted; no further reads allowed, call submit_findings next]"
)
READ_BUDGET_TRUNCATION_MARKER = "\n[truncated by read budget]"
SUBMISSION_REQUEST_TEXT = (
    "Call submit_findings with your verified findings (or an empty list)."
)

TOOL_DEFINITIONS = [
    ToolDefinition(
        function=ToolFunctionDefinition(
            name="read_file",
            description=(
                "Read lines of a file at the reviewed commit "
                "(1-based, inclusive; up to 200 lines by default). "
                "Use 1-based start_column to resume a partial first line."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                    "start_column": {"type": "integer", "minimum": 1},
                },
                "required": ["path"],
            },
        )
    ),
    ToolDefinition(
        function=ToolFunctionDefinition(
            name="grep",
            description=(
                "git grep -n -E at the reviewed commit. Returns up to limit matches "
                "(default 25) plus per-file counts when truncated. Use path, "
                "files_only, or offset to narrow or paginate. "
                "Use read_file for full lines ending in …."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "ignore_case": {"type": "boolean"},
                    "files_only": {"type": "boolean"},
                    "offset": {"type": "integer", "minimum": 0},
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_GREP_MATCH_LIMIT,
                    },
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


SUBMIT_TOOL_DEFINITIONS = [
    tool for tool in TOOL_DEFINITIONS if tool.function.name == SUBMIT_TOOL_NAME
]


class ReadFileArguments(BaseModel):
    path: str
    start_line: int | None = None
    end_line: int | None = None
    start_column: int = Field(default=1, ge=1)


class GrepArguments(BaseModel):
    pattern: str
    path: str = ""
    ignore_case: bool = False
    files_only: bool = False
    offset: int = Field(default=0, ge=0)
    limit: int = Field(default=DEFAULT_GREP_MATCH_LIMIT, ge=1, le=MAX_GREP_MATCH_LIMIT)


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
                MIN_USEFUL_TOOL_RESULT_BYTES,
                DEFAULT_READ_LINE_COUNT,
                DEFAULT_GREP_MATCH_LIMIT,
                MAX_GREP_MATCH_LIMIT,
                MAX_GREP_SUMMARY_FILE_COUNT,
                MAX_PULL_REQUEST_TEXT_CHARACTERS,
                MAX_DOCUMENTATION_DIFF_CHARACTERS,
                MAX_CODE_DIFF_CHARACTERS,
                REMINDER_ROUNDS_BEFORE_LIMIT,
            ],
            "texts": [
                REMINDER_TEXT,
                LAST_ROUND_TEXT,
                READ_BUDGET_REACHED_TEXT,
                READ_BUDGET_EXHAUSTED_TOOL_TEXT,
                READ_BUDGET_TRUNCATION_MARKER,
                SUBMISSION_REQUEST_TEXT,
            ],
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
        total_line_count = len(lines)
        if total_line_count == 0:
            return f"{arguments.path} (0 lines)"
        else:
            pass
        start_line = max(1, arguments.start_line or 1)
        if start_line > total_line_count:
            return (
                f"{arguments.path} ({total_line_count} lines); "
                f"start_line {start_line} is past the end"
            )
        else:
            pass
        requested_end_line = (
            arguments.end_line
            if arguments.end_line is not None
            else start_line + DEFAULT_READ_LINE_COUNT - 1
        )
        end_line = min(total_line_count, max(start_line, requested_end_line))
        prefix = f"{arguments.path} ({total_line_count} lines), showing {start_line}-"
        numbered_lines: list[str] = []
        body_length = 0
        for number in range(start_line, end_line + 1):
            line = lines[number - 1]
            if number == start_line:
                line = line[arguments.start_column - 1 :]
            else:
                pass
            numbered_line = f"{number}\t{line}"
            header = f"{prefix}{number}"
            if number < total_line_count:
                header += f" (call read_file with start_line={number + 1} for more)"
            else:
                pass
            body_length += len(numbered_line) + 1
            if len(header) + body_length <= MAX_TOOL_RESULT_CHARACTERS:
                page_header = header
                numbered_lines.append(numbered_line)
            elif numbered_lines:
                break
            else:
                # Reserve space for the widest possible continuation column.
                continuation = f"{prefix}{number} (partial line; call read_file with start_line={number}, start_column="
                available = MAX_TOOL_RESULT_CHARACTERS - len(
                    f"{continuation}{len(lines[number - 1]) + 1})\n{number}\t"
                )
                if available <= 0:
                    return "error: path too long for read_file"
                else:
                    return (
                        f"{continuation}{arguments.start_column + available})\n"
                        f"{number}\t{line[:available]}"
                    )
        return "\n".join([page_header, *numbered_lines])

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
        raw_output = git_output(self.repository, command, is_no_match_allowed=True)
        if not raw_output:
            return "(no matches)"
        else:
            pass
        commit_prefix = f"{self.commit_sha}:"
        match_lines = [
            line.removeprefix(commit_prefix) for line in raw_output.split("\n") if line
        ]
        if not match_lines:
            return "(no matches)"
        else:
            pass
        file_match_counts: dict[str, int] = {}
        for match_line in match_lines:
            if ":" in match_line:
                file_path = match_line.split(":", 1)[0]
                file_match_counts[file_path] = file_match_counts.get(file_path, 0) + 1
            else:
                pass
        documentation_paths = sorted(
            path for path in file_match_counts if path.endswith(DOCUMENTATION_SUFFIXES)
        )
        code_paths = sorted(
            path
            for path in file_match_counts
            if not path.endswith(DOCUMENTATION_SUFFIXES)
        )
        headers: list[str] = []
        if documentation_paths and code_paths:
            headers.append(
                f"[hits in docs ({', '.join(documentation_paths[:4])}) and code ({', '.join(code_paths[:4])}): "
                "compare what the doc states with the code definition before searching further]"
            )
        else:
            pass
        ranked_files = sorted(
            file_match_counts.items(),
            key=lambda entry: (-entry[1], entry[0]),
        )
        total_match_count = len(match_lines)
        total_file_count = len(ranked_files)
        page = slice(arguments.offset, arguments.offset + arguments.limit)
        if arguments.files_only:
            total_count = total_file_count
            page_lines = [
                f"{file_path} ({match_count} matches)"
                for file_path, match_count in ranked_files[page]
            ]
        else:
            total_count = total_match_count
            page_lines = []
            for match_line in match_lines[page]:
                file_path, line_number, content = match_line.split(":", 2)
                if len(content) > MAX_GREP_PREVIEW_CHARACTERS:
                    content = content[: MAX_GREP_PREVIEW_CHARACTERS - 1] + "…"
                    match_line = f"{file_path}:{line_number}:{content}"
                else:
                    pass
                page_lines.append(match_line)
        if not page_lines:
            mode = "files_only: " if arguments.files_only else ""
            headers.append(
                f"[{mode}{total_match_count} matches across {total_file_count} files; "
                f"offset {arguments.offset} is past the end]"
            )
            return "\n".join(headers)
        else:
            pass

        summary_entries = [
            f"{file_path} ({match_count})"
            for file_path, match_count in ranked_files[:MAX_GREP_SUMMARY_FILE_COUNT]
        ]
        hidden_file_count = total_file_count - len(summary_entries)
        if hidden_file_count > 0:
            summary_entries.append(f"+{hidden_file_count} more files")
        else:
            pass
        start_index = arguments.offset + 1
        while True:
            end_index = arguments.offset + len(page_lines)
            if arguments.files_only:
                header = (
                    f"[files_only: showing files {start_index}-{end_index} of {total_file_count} "
                    f"({total_match_count} total matches)"
                )
                if end_index < total_count:
                    header += f"; call grep with offset={end_index} for more]"
                else:
                    header += "]"
            elif len(page_lines) < total_count:
                header = (
                    f"[showing matches {start_index}-{end_index} of {total_match_count} "
                    f"across {total_file_count} files: {', '.join(summary_entries)}; "
                    "narrow with path or pattern, set files_only=true"
                )
                if end_index < total_count:
                    header += f", or pass offset={end_index}]"
                else:
                    header += "]"
            else:
                header = ""
            result = "\n".join(filter(None, [*headers, header, *page_lines]))
            if len(result) <= MAX_TOOL_RESULT_CHARACTERS:
                return result
            elif len(page_lines) > 1:
                page_lines.pop()
            elif headers:
                headers.clear()
            elif summary_entries:
                summary_entries.clear()
            else:
                return "error: path too long for grep"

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
        max_tool_result_bytes: int | None = None,
    ) -> None:
        assert max_tool_rounds > 0
        if max_tool_result_bytes is not None:
            assert max_tool_result_bytes >= MIN_USEFUL_TOOL_RESULT_BYTES
        else:
            pass
        self.prompt_text = prompt_text
        self.tools = tools
        self.chat_sender = chat_sender
        self.max_tool_rounds = max_tool_rounds
        self.max_tool_result_bytes = max_tool_result_bytes
        self.request_count = 0

    def run_read_tool(
        self,
        tool_name: str,
        arguments_json: str,
        round_number: int,
        remaining_tool_result_bytes: int | None,
    ) -> tuple[str, int | None]:
        if remaining_tool_result_bytes is None:
            result = self.tools.run(tool_name, arguments_json)
            updated_remaining_bytes: int | None = None
        elif remaining_tool_result_bytes < MIN_USEFUL_TOOL_RESULT_BYTES:
            result = READ_BUDGET_EXHAUSTED_TOOL_TEXT
            updated_remaining_bytes = remaining_tool_result_bytes
        else:
            raw_result = self.tools.run(tool_name, arguments_json)
            encoded_result = raw_result.encode("utf-8")
            if len(encoded_result) > remaining_tool_result_bytes:
                marker_bytes = READ_BUDGET_TRUNCATION_MARKER.encode("utf-8")
                prefix = encoded_result[
                    : remaining_tool_result_bytes - len(marker_bytes)
                ].decode("utf-8", errors="ignore")
                result = prefix + READ_BUDGET_TRUNCATION_MARKER
            else:
                result = raw_result
            updated_remaining_bytes = max(
                0, remaining_tool_result_bytes - len(result.encode("utf-8"))
            )
        if (
            updated_remaining_bytes is not None
            and self.max_tool_result_bytes is not None
        ):
            remaining_kilobytes = updated_remaining_bytes / 1000
            if self.max_tool_result_bytes % 1000 == 0:
                total_label = f"{self.max_tool_result_bytes // 1000}KB"
            else:
                total_label = f"{self.max_tool_result_bytes / 1000:.1f}KB"
            status_line = (
                f"[turn {round_number}/{self.max_tool_rounds} | "
                f"read budget: {remaining_kilobytes:.1f}KB/{total_label} left]"
            )
        else:
            status_line = f"[turn {round_number}/{self.max_tool_rounds}]"
        return f"{result}\n{status_line}", updated_remaining_bytes

    def review(self, review_input: str) -> str:
        """Return the submitted findings as a JSON list in the report schema."""
        messages = [
            ChatMessage(role="system", content=self.prompt_text),
            ChatMessage(role="user", content=review_input),
        ]
        remaining_tool_result_bytes = self.max_tool_result_bytes
        has_asked_for_submission = False
        has_notified_read_budget = False
        for round_number in range(1, self.max_tool_rounds + 1):
            is_last_round = round_number == self.max_tool_rounds
            is_read_budget_exhausted = (
                remaining_tool_result_bytes is not None
                and remaining_tool_result_bytes < MIN_USEFUL_TOOL_RESULT_BYTES
            )
            is_submit_only = is_last_round or is_read_budget_exhausted
            if is_last_round:
                if not has_asked_for_submission:
                    messages.append(ChatMessage(role="user", content=LAST_ROUND_TEXT))
                else:
                    pass
            elif is_read_budget_exhausted:
                if not has_notified_read_budget and not has_asked_for_submission:
                    messages.append(
                        ChatMessage(role="user", content=READ_BUDGET_REACHED_TEXT)
                    )
                    has_notified_read_budget = True
                else:
                    pass
            elif (
                round_number == self.max_tool_rounds - REMINDER_ROUNDS_BEFORE_LIMIT
                and round_number > 1
            ):
                messages.append(ChatMessage(role="user", content=REMINDER_TEXT))
            else:
                pass
            offered_tools = (
                SUBMIT_TOOL_DEFINITIONS if is_submit_only else TOOL_DEFINITIONS
            )
            forced_tool_name = SUBMIT_TOOL_NAME if is_submit_only else None
            turn = self.chat_sender.send(messages, offered_tools, forced_tool_name)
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
                has_asked_for_submission = False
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
                    result, remaining_tool_result_bytes = self.run_read_tool(
                        call.function.name,
                        call.function.arguments or "{}",
                        round_number,
                        remaining_tool_result_bytes,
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
