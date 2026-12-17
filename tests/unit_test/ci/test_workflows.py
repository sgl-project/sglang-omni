# SPDX-License-Identifier: Apache-2.0
"""Check workflow triggers, job dependencies and non-PR execution."""

from __future__ import annotations

import re
from graphlib import TopologicalSorter
from pathlib import Path
from typing import Any

import yaml

GITHUB_DIRECTORY = Path(__file__).resolve().parents[3] / ".github"
POLICY: dict[str, list[str]] = yaml.safe_load(
    (GITHUB_DIRECTORY / "workflow-policy.yaml").read_text(encoding="utf-8")
)
REVIEWED_EVENTS = frozenset({"pull_request_target", "workflow_run", "merge_group"})
NON_PR_EVENTS = frozenset({"workflow_dispatch", "schedule"})
LOCAL_WORKFLOW_PREFIX = "./.github/workflows/"
SECBOT_GATE_WORKFLOW = "./.github/workflows/_secbot-gate.yml"
STATUS_FUNCTIONS = frozenset({"always", "success", "failure", "cancelled"})
TOKEN_PATTERN = re.compile(
    r"\s*(?:(\|\||&&|==|!=|[()!,])|'([^']*)'|([A-Za-z0-9_.*-]+))"
)

WORKFLOWS: dict[str, dict[str, Any]] = {
    path.name: yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    for pattern in ("*.yaml", "*.yml")
    for path in sorted((GITHUB_DIRECTORY / "workflows").glob(pattern))
}


def read_workflow_events(workflow: dict[str, Any]) -> set[str]:
    triggers = workflow["on"]
    if isinstance(triggers, str):
        return {triggers}
    elif isinstance(triggers, list):
        return set(triggers)
    else:
        return set(triggers)


def propagate_workflow_events(
    workflows: dict[str, dict[str, Any]],
) -> dict[str, set[str]]:
    """Propagate caller trigger events across local workflow_call edges."""
    effective = {
        filename: read_workflow_events(workflow)
        for filename, workflow in workflows.items()
    }
    edges: list[tuple[str, str]] = []
    for caller, workflow in workflows.items():
        for job in workflow.get("jobs", {}).values():
            uses = str(job.get("uses", ""))
            if uses.startswith(LOCAL_WORKFLOW_PREFIX):
                callee = uses.removeprefix(LOCAL_WORKFLOW_PREFIX)
                if callee in effective and "workflow_call" in effective[callee]:
                    edges.append((caller, callee))
                else:
                    pass
            else:
                pass

    changed = True
    while changed:
        changed = False
        for caller, callee in edges:
            propagated = effective[caller] - {"workflow_call"}
            if not propagated.issubset(effective[callee]):
                effective[callee].update(propagated)
                changed = True
            else:
                pass
    return effective


def tokenize_expression(expression: str) -> list[tuple[str, str]]:
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(expression):
        match = TOKEN_PATTERN.match(expression, position)
        if match is None:
            raise ValueError(
                f"Unsupported Actions expression token at {position}: {expression!r}"
            )
        else:
            pass
        operator, string_literal, identifier = match.groups()
        if operator is not None:
            tokens.append(("op", operator))
        elif string_literal is not None:
            tokens.append(("str", string_literal))
        else:
            tokens.append(("id", identifier))
        position = match.end()
    return tokens


class ActionsExpressionEvaluator:
    """Minimal boolean evaluator for GitHub Actions job if expressions."""

    def __init__(
        self,
        tokens: list[tuple[str, str]],
        *,
        event_name: str,
        dep_results: dict[str, str],
        success_status: bool,
        failure_status: bool,
        cancelled_status: bool,
    ) -> None:
        self.tokens = tokens
        self.index = 0
        self.event_name = event_name
        self.dep_results = dep_results
        self.success_status = success_status
        self.failure_status = failure_status
        self.cancelled_status = cancelled_status

    def peek(self) -> tuple[str, str] | None:
        if self.index < len(self.tokens):
            return self.tokens[self.index]
        else:
            return None

    def consume(self) -> tuple[str, str]:
        token = self.tokens[self.index]
        self.index += 1
        return token

    def parse_or(self) -> Any:
        left = self.parse_and()
        while self.peek() == ("op", "||"):
            self.consume()
            right = self.parse_and()
            left = bool(left) or bool(right)
        return left

    def parse_and(self) -> Any:
        left = self.parse_not()
        while self.peek() == ("op", "&&"):
            self.consume()
            right = self.parse_not()
            left = bool(left) and bool(right)
        return left

    def parse_not(self) -> Any:
        if self.peek() == ("op", "!"):
            self.consume()
            return not bool(self.parse_not())
        else:
            return self.parse_comparison()

    def parse_comparison(self) -> Any:
        left = self.parse_primary()
        token = self.peek()
        if token in (("op", "=="), ("op", "!=")):
            _, operator = self.consume()
            right = self.parse_primary()
            if operator == "==":
                return left == right
            else:
                return left != right
        else:
            return left

    def parse_primary(self) -> Any:
        token = self.consume()
        kind, value = token
        if kind == "op" and value == "(":
            result = self.parse_or()
            assert self.consume() == ("op", ")")
            return result
        elif kind == "str":
            return value
        elif kind == "id":
            if self.peek() == ("op", "("):
                return self.parse_call(value.lower())
            else:
                return self.resolve_identifier(value)
        else:
            raise ValueError(f"Unexpected token {token!r}")

    def parse_call(self, function_name: str) -> Any:
        assert self.consume() == ("op", "(")
        arguments: list[Any] = []
        if self.peek() != ("op", ")"):
            arguments.append(self.parse_or())
            while self.peek() == ("op", ","):
                self.consume()
                arguments.append(self.parse_or())
        else:
            pass
        assert self.consume() == ("op", ")")
        if function_name == "always":
            return True
        elif function_name == "success":
            return self.success_status
        elif function_name == "failure":
            return self.failure_status
        elif function_name == "cancelled":
            return self.cancelled_status
        elif function_name == "contains" and len(arguments) == 2:
            haystack, needle = arguments
            if isinstance(haystack, (list, set, tuple)):
                return needle in haystack
            else:
                return str(needle).lower() in str(haystack).lower()
        else:
            raise ValueError(f"Unsupported Actions function: {function_name}")

    def resolve_identifier(self, identifier: str) -> Any:
        lowered = identifier.lower()
        if lowered == "true":
            return True
        elif lowered == "false":
            return False
        elif lowered == "github.event_name":
            return self.event_name
        elif lowered == "needs.*.result":
            return list(self.dep_results.values())
        elif lowered.startswith("needs.") and lowered.endswith(".result"):
            dep_name = identifier[len("needs.") : -len(".result")]
            return self.dep_results.get(dep_name, "success")
        elif lowered.startswith("needs.") and ".outputs." in lowered:
            return "true"
        else:
            return identifier


def normalize_job_if(raw_condition: str | None) -> str:
    if raw_condition is None or not str(raw_condition).strip():
        return "success()"
    else:
        pass
    expression = str(raw_condition).strip()
    if expression.startswith("${{") and expression.endswith("}}"):
        expression = expression[3:-2].strip()
    else:
        pass
    tokens = tokenize_expression(expression)
    has_status_function = any(
        kind == "id"
        and value.lower() in STATUS_FUNCTIONS
        and index + 1 < len(tokens)
        and tokens[index + 1] == ("op", "(")
        for index, (kind, value) in enumerate(tokens)
    )
    if has_status_function:
        return expression
    else:
        return f"success() && ({expression})"


def evaluate_job_if(
    raw_condition: str | None,
    *,
    event_name: str,
    dep_results: dict[str, str],
    success_status: bool,
    failure_status: bool = False,
    cancelled_status: bool = False,
) -> bool:
    expression = normalize_job_if(raw_condition)
    tokens = tokenize_expression(expression)
    evaluator = ActionsExpressionEvaluator(
        tokens,
        event_name=event_name,
        dep_results=dep_results,
        success_status=success_status,
        failure_status=failure_status,
        cancelled_status=cancelled_status,
    )
    result = bool(evaluator.parse_or())
    assert evaluator.peek() is None, f"Unparsed tokens left in {expression!r}"
    return result


def is_summary_job(job: dict[str, Any]) -> bool:
    """Summary jobs inspect upstream needs.*.result inside steps to report status."""
    for step in job.get("steps", []):
        serialized = yaml.safe_dump(step)
        if "needs." in serialized and ".result" in serialized:
            return True
        else:
            pass
    return False


def find_secbot_gate_regressions(
    workflows: dict[str, dict[str, Any]],
) -> dict[str, list[str]]:
    effective_events = propagate_workflow_events(workflows)
    regressions: dict[str, list[str]] = {}
    for filename, workflow in workflows.items():
        jobs = workflow.get("jobs", {})
        dependencies: dict[str, set[str]] = {}
        for job_name, job in jobs.items():
            needs = job.get("needs", [])
            if isinstance(needs, str):
                dependencies[job_name] = {needs}
            else:
                dependencies[job_name] = set(needs)

        gate_jobs = {
            job_name
            for job_name, job in jobs.items()
            if str(job.get("uses", "")) == SECBOT_GATE_WORKFLOW
        }
        non_pr_events = sorted(effective_events[filename] & NON_PR_EVENTS)
        if not gate_jobs or not non_pr_events:
            continue
        else:
            pass

        gated = set(gate_jobs)
        issues: list[str] = []
        for job_name in TopologicalSorter(dependencies).static_order():
            assert job_name in jobs, f"{filename} needs unknown job: {job_name}"
            if job_name in gate_jobs or dependencies[job_name].isdisjoint(gated):
                continue
            else:
                gated.add(job_name)

            job = jobs[job_name]
            condition = job.get("if")
            non_gate_deps = dependencies[job_name] - gate_jobs
            for event in non_pr_events:
                happy_results = {
                    dep: ("skipped" if dep in gate_jobs else "success")
                    for dep in dependencies[job_name]
                }
                if not evaluate_job_if(
                    condition,
                    event_name=event,
                    dep_results=happy_results,
                    success_status=False,
                ):
                    issues.append(f"{job_name} skipped on {event}")
                else:
                    pass

                if non_gate_deps and not is_summary_job(job):
                    failed_results = {
                        dep: ("skipped" if dep in gate_jobs else "failure")
                        for dep in dependencies[job_name]
                    }
                    if evaluate_job_if(
                        condition,
                        event_name=event,
                        dep_results=failed_results,
                        success_status=False,
                        failure_status=True,
                    ):
                        issues.append(f"{job_name} ignores upstream failure on {event}")
                    else:
                        pass
                else:
                    pass

        if issues:
            regressions[filename] = sorted(issues)
        else:
            pass
    return regressions


def check_workflow_policy(
    workflows: dict[str, dict[str, Any]],
    policy: dict[str, list[str]],
) -> list[str]:
    issues: list[str] = []
    missing_workflows = sorted(set(workflows) - set(policy))
    stale_workflows = sorted(set(policy) - set(workflows))
    if missing_workflows:
        issues.append(f"Unlisted workflows: {missing_workflows}")
    else:
        pass
    if stale_workflows:
        issues.append(f"Stale workflow-policy entries: {stale_workflows}")
    else:
        pass

    for filename in sorted(set(workflows) & set(policy)):
        actual = read_workflow_events(workflows[filename]) & REVIEWED_EVENTS
        listed = set(policy[filename])
        unlisted_events = sorted(actual - listed)
        stale_events = sorted(listed - actual)
        if unlisted_events:
            issues.append(f"{filename} unlisted triggers: {unlisted_events}")
        else:
            pass
        if stale_events:
            issues.append(f"{filename} stale policy triggers: {stale_events}")
        else:
            pass
    return issues


def test_lint_runs_on_pull_requests_and_merge_groups() -> None:
    required = {"pull_request", "merge_group"}
    missing = required - read_workflow_events(WORKFLOWS["lint.yaml"])
    assert not missing, f"lint.yaml missing triggers: {sorted(missing)}"


def test_workflow_matches_actions_policy() -> None:
    issues = check_workflow_policy(WORKFLOWS, POLICY)
    assert not issues, "; ".join(issues)


def test_workflow_dependencies_allow_a_skipped_secbot_gate() -> None:
    """Implicit success() skips even indirect dependents when the PR-only gate skips."""
    regressions = find_secbot_gate_regressions(WORKFLOWS)
    assert not regressions, f"Workflow secbot-gate regressions: {regressions}"


def test_secbot_gate_guard_catches_expression_and_workflow_call_holes() -> None:
    synthetic_workflows: dict[str, dict[str, Any]] = {
        "caller.yaml": {
            "on": {"schedule": [{"cron": "0 0 * * *"}]},
            "jobs": {
                "invoke": {"uses": "./.github/workflows/callee.yaml"},
            },
        },
        "callee.yaml": {
            "on": {
                "pull_request_target": {},
                "workflow_call": {},
                "workflow_dispatch": {},
            },
            "jobs": {
                "custom-gate": {"uses": SECBOT_GATE_WORKFLOW},
                "preflight": {
                    "needs": ["custom-gate"],
                    "if": "always() && needs.custom-gate.result != 'cancelled'",
                },
                "missed-schedule": {
                    "needs": ["preflight"],
                    "if": "(success() || (github.event_name == 'workflow_dispatch' && !cancelled())) && needs.preflight.result == 'success'",
                },
                "top-level-success": {
                    "needs": ["preflight"],
                    "if": "success() && (github.event_name == 'workflow_dispatch' || github.event_name == 'schedule') && !cancelled() && needs.preflight.result == 'success'",
                },
                "always-and-success": {
                    "needs": ["preflight"],
                    "if": "always() && success() && needs.preflight.result == 'success'",
                },
                "ignores-preflight-failure": {
                    "needs": ["preflight"],
                    "if": "!cancelled()",
                },
                "valid-non-pr-guard": {
                    "needs": ["preflight"],
                    "if": "!cancelled() && github.event_name != 'pull_request_target' && needs.preflight.result == 'success'",
                },
            },
        },
    }

    regressions = find_secbot_gate_regressions(synthetic_workflows)
    assert regressions == {
        "callee.yaml": [
            "always-and-success skipped on schedule",
            "always-and-success skipped on workflow_dispatch",
            "ignores-preflight-failure ignores upstream failure on schedule",
            "ignores-preflight-failure ignores upstream failure on workflow_dispatch",
            "missed-schedule skipped on schedule",
            "top-level-success skipped on schedule",
            "top-level-success skipped on workflow_dispatch",
        ]
    }


def test_workflow_policy_check_is_bidirectional() -> None:
    workflows = {
        "kept.yaml": {"on": {"pull_request": {}}},
        "new.yaml": {"on": {"pull_request_target": {}}},
    }
    policy = {
        "kept.yaml": ["pull_request_target"],
        "deleted.yaml": [],
    }
    issues = check_workflow_policy(workflows, policy)
    assert issues == [
        "Unlisted workflows: ['new.yaml']",
        "Stale workflow-policy entries: ['deleted.yaml']",
        "kept.yaml stale policy triggers: ['pull_request_target']",
    ]
