# SPDX-License-Identifier: Apache-2.0
"""Check repository-specific workflow contracts not covered by actionlint."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from pathlib import Path

import yaml

WorkflowMapping = Mapping[str, object]

WORKFLOWS_DIRECTORY = Path(__file__).resolve().parents[3] / ".github" / "workflows"
WORKFLOW_POLICY_PATH = (
    Path(__file__).resolve().parents[3] / ".github" / "workflow-policy.yaml"
)
NON_PR_EVENTS = frozenset({"workflow_dispatch", "schedule"})
UNRESTRICTED_WORKFLOW_EVENTS = frozenset(
    {
        "issue_comment",
        "push",
        "release",
        "schedule",
        "workflow_call",
        "workflow_dispatch",
    }
)
REQUIRED_PULL_REQUEST_TYPES = frozenset({"opened", "synchronize", "reopened"})
VALID_CONCURRENCY_QUEUES = frozenset({"single", "max"})
LOCAL_WORKFLOW_PREFIX = "./.github/workflows/"
SECBOT_GATE_WORKFLOW = "./.github/workflows/_secbot-gate.yml"
PRIVILEGED_REVIEW_EVENTS = frozenset(
    {"pull_request_review", "pull_request_review_comment"}
)
TRUSTED_PRIVILEGED_CHECKOUT_REFS = frozenset(
    {
        "main",
        "${{ github.event.repository.default_branch }}",
        "gh-pages",
    }
)
STATUS_FUNCTIONS = frozenset({"always", "success", "failure", "cancelled"})
# note (0xtoward): Omni CI stages run in parallel after setup even when pr-test fails,
# and cleanup reclaims the ephemeral run directory even when test stages fail.
# note (onedaydayy): the CPU coverage check also runs after a failed shard, because a passing shard can still be missing tests.
ALLOWED_FAILED_DEPENDENCIES: Mapping[tuple[str, str], frozenset[str]] = {
    ("omni-ci.yaml", "unit-test-cpu-coverage"): frozenset({"unit-test-cpu"}),
    ("omni-ci.yaml", "asr-ci"): frozenset({"pr-test"}),
    ("omni-ci.yaml", "tts-ci"): frozenset({"pr-test"}),
    ("omni-ci.yaml", "mps-ci"): frozenset({"pr-test"}),
    ("omni-ci.yaml", "qwen3-omni-ci"): frozenset({"pr-test"}),
    ("omni-ci.yaml", "duplex-ci"): frozenset({"pr-test"}),
    ("omni-ci.yaml", "cleanup"): frozenset(
        {"pr-test", "asr-ci", "tts-ci", "mps-ci", "qwen3-omni-ci", "duplex-ci"}
    ),
}
# note (0xtoward): PR-only failure hint jobs intentionally skip on non-PR events
# and only run on pull_request_target when an upstream test job fails.
PR_ONLY_FAILURE_HINT_JOBS: frozenset[tuple[str, str]] = frozenset(
    {("omni-ci.yaml", "stale-branch-hint")}
)

TOKEN_PATTERN = re.compile(
    r"""
    \s*(?:
        (?P<operator>&&|\|\||==|!=|<=|>=|[!(),<>]) |
        (?P<single_string>'(?:''|[^'])*') |
        (?P<double_string>"(?:\\.|[^"])*") |
        (?P<number>\d+(?:\.\d+)?) |
        (?P<identifier>[A-Za-z_][A-Za-z0-9_.-]*)
    )
    """,
    re.VERBOSE,
)

WORKFLOWS: dict[str, WorkflowMapping] = {
    path.name: yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    for pattern in ("*.yaml", "*.yml")
    for path in sorted(WORKFLOWS_DIRECTORY.glob(pattern))
}


class UnknownOutputSentinel:
    """Placeholder for runtime workflow values such as job outputs and inputs."""


ANY_OUTPUT = UnknownOutputSentinel()
ExpressionValue = bool | float | str | UnknownOutputSentinel


@dataclass(frozen=True)
class ConditionContext:
    event_name: str
    needs_results: Mapping[str, str]
    success: bool
    failure: bool
    cancelled: bool


def as_mapping(value: object) -> WorkflowMapping:
    if isinstance(value, Mapping):
        return value
    else:
        return {}


def kleene_not(value: ExpressionValue) -> bool | UnknownOutputSentinel:
    if isinstance(value, UnknownOutputSentinel):
        return ANY_OUTPUT
    else:
        return not bool(value)


def kleene_and(
    left: ExpressionValue, right: ExpressionValue
) -> bool | UnknownOutputSentinel:
    left_is_false = not isinstance(left, UnknownOutputSentinel) and not bool(left)
    right_is_false = not isinstance(right, UnknownOutputSentinel) and not bool(right)
    if left_is_false or right_is_false:
        return False
    elif isinstance(left, UnknownOutputSentinel) or isinstance(
        right, UnknownOutputSentinel
    ):
        return ANY_OUTPUT
    else:
        return True


def kleene_or(
    left: ExpressionValue, right: ExpressionValue
) -> bool | UnknownOutputSentinel:
    left_is_true = not isinstance(left, UnknownOutputSentinel) and bool(left)
    right_is_true = not isinstance(right, UnknownOutputSentinel) and bool(right)
    if left_is_true or right_is_true:
        return True
    elif isinstance(left, UnknownOutputSentinel) or isinstance(
        right, UnknownOutputSentinel
    ):
        return ANY_OUTPUT
    else:
        return False


def normalize_comparable(value: bool | float | str) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    else:
        return str(value).lower()


def compare_values(
    operator: str, left: ExpressionValue, right: ExpressionValue
) -> bool | UnknownOutputSentinel:
    if isinstance(left, UnknownOutputSentinel) or isinstance(
        right, UnknownOutputSentinel
    ):
        return ANY_OUTPUT
    else:
        pass
    if operator == "==":
        return normalize_comparable(left) == normalize_comparable(right)
    elif operator == "!=":
        return normalize_comparable(left) != normalize_comparable(right)
    else:
        pass
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        lhs: float | str = float(left)
        rhs: float | str = float(right)
    else:
        lhs = normalize_comparable(left)
        rhs = normalize_comparable(right)
    if operator == "<":
        return lhs < rhs
    elif operator == "<=":
        return lhs <= rhs
    elif operator == ">":
        return lhs > rhs
    else:
        return lhs >= rhs


def tokenize_condition(condition: str) -> list[tuple[str, str]]:
    text = condition.strip()
    if text.startswith("${{") and text.endswith("}}"):
        text = text[3:-2].strip()
    else:
        pass
    tokens: list[tuple[str, str]] = []
    position = 0
    while position < len(text):
        match = TOKEN_PATTERN.match(text, position)
        if match is None:
            if text[position:].strip() == "":
                break
            else:
                raise ValueError(
                    f"Unexpected character in workflow condition at {position}: {text[position:]!r}"
                )
        else:
            pass
        kind = match.lastgroup
        assert kind is not None
        tokens.append((kind, match.group(kind)))
        position = match.end()
    return tokens


class ConditionEvaluator:
    """Evaluate GitHub Actions job if expressions with 3-valued runtime outputs."""

    def __init__(
        self, tokens: list[tuple[str, str]], context: ConditionContext
    ) -> None:
        self.tokens = tokens
        self.context = context
        self.index = 0
        self.status_functions: set[str] = set()

    def peek(self) -> tuple[str, str] | None:
        if self.index < len(self.tokens):
            return self.tokens[self.index]
        else:
            return None

    def consume(self) -> tuple[str, str]:
        token = self.tokens[self.index]
        self.index += 1
        return token

    def evaluate(self) -> bool | UnknownOutputSentinel:
        result = self.parse_or()
        if self.peek() is not None:
            raise ValueError(f"Unexpected trailing token: {self.peek()!r}")
        else:
            pass
        if isinstance(result, UnknownOutputSentinel):
            coerced: bool | UnknownOutputSentinel = ANY_OUTPUT
        else:
            coerced = bool(result)
        if not self.status_functions:
            return kleene_and(self.context.success, coerced)
        else:
            return coerced

    def parse_or(self) -> ExpressionValue:
        left = self.parse_and()
        while self.peek() == ("operator", "||"):
            self.consume()
            left = kleene_or(left, self.parse_and())
        return left

    def parse_and(self) -> ExpressionValue:
        left = self.parse_comparison()
        while self.peek() == ("operator", "&&"):
            self.consume()
            left = kleene_and(left, self.parse_comparison())
        return left

    def parse_comparison(self) -> ExpressionValue:
        left = self.parse_unary()
        next_token = self.peek()
        if (
            next_token is not None
            and next_token[0] == "operator"
            and next_token[1]
            in {
                "==",
                "!=",
                "<",
                "<=",
                ">",
                ">=",
            }
        ):
            operator = self.consume()[1]
            return compare_values(operator, left, self.parse_unary())
        else:
            return left

    def parse_unary(self) -> ExpressionValue:
        if self.peek() == ("operator", "!"):
            self.consume()
            return kleene_not(self.parse_unary())
        else:
            return self.parse_primary()

    def parse_primary(self) -> ExpressionValue:
        token = self.peek()
        if token is None:
            raise ValueError("Unexpected end of workflow condition")
        else:
            pass
        kind, value = self.consume()
        if kind == "operator" and value == "(":
            inner = self.parse_or()
            closing = self.peek()
            if closing != ("operator", ")"):
                raise ValueError(f"Expected ')' in workflow condition, got {closing!r}")
            else:
                self.consume()
                return inner
        elif kind == "single_string":
            return value[1:-1].replace("''", "'")
        elif kind == "double_string":
            return value[1:-1]
        elif kind == "number":
            return float(value)
        elif kind == "identifier":
            if self.peek() == ("operator", "("):
                return self.parse_call(value)
            else:
                return self.resolve_identifier(value)
        else:
            raise ValueError(
                f"Unexpected token in workflow condition: {(kind, value)!r}"
            )

    def parse_call(self, name: str) -> ExpressionValue:
        self.consume()
        arguments: list[ExpressionValue] = []
        if self.peek() != ("operator", ")"):
            arguments.append(self.parse_or())
            while self.peek() == ("operator", ","):
                self.consume()
                arguments.append(self.parse_or())
        else:
            pass
        closing = self.peek()
        if closing != ("operator", ")"):
            raise ValueError(f"Expected ')' after {name}(...), got {closing!r}")
        else:
            self.consume()
        lowered = name.lower()
        if lowered in STATUS_FUNCTIONS:
            self.status_functions.add(lowered)
            if lowered == "always":
                return True
            elif lowered == "success":
                return self.context.success
            elif lowered == "failure":
                return self.context.failure
            else:
                return self.context.cancelled
        elif lowered == "contains" and len(arguments) == 2:
            haystack, needle = arguments
            if isinstance(haystack, str) and isinstance(needle, str):
                return needle.lower() in haystack.lower()
            else:
                return ANY_OUTPUT
        else:
            return ANY_OUTPUT

    def resolve_identifier(self, name: str) -> ExpressionValue:
        lowered = name.lower()
        if lowered == "true":
            return True
        elif lowered == "false":
            return False
        elif lowered == "null":
            return ""
        elif lowered == "github.event_name":
            return self.context.event_name
        else:
            pass
        parts = name.split(".")
        if len(parts) == 3 and parts[0] == "needs" and parts[2] == "result":
            return self.context.needs_results.get(parts[1], "success")
        else:
            return ANY_OUTPUT


def evaluate_condition(
    condition: str, context: ConditionContext
) -> bool | UnknownOutputSentinel:
    if not condition:
        return context.success
    else:
        evaluator = ConditionEvaluator(tokenize_condition(condition), context)
        return evaluator.evaluate()


def read_workflow_events(workflow: WorkflowMapping) -> set[str]:
    triggers = workflow["on"]
    if isinstance(triggers, str):
        return {triggers}
    elif isinstance(triggers, (list, Mapping)):
        return {str(event) for event in triggers}
    else:
        raise TypeError(f"Unsupported workflow trigger definition: {triggers!r}")


def read_workflow_jobs(workflow: WorkflowMapping) -> dict[str, WorkflowMapping]:
    raw_jobs = as_mapping(workflow.get("jobs"))
    return {str(name): as_mapping(job) for name, job in raw_jobs.items()}


def propagate_workflow_events(
    workflows: Mapping[str, WorkflowMapping],
) -> dict[str, set[str]]:
    """Propagate caller trigger events across local workflow_call edges."""
    effective = {
        filename: read_workflow_events(workflow)
        for filename, workflow in workflows.items()
    }
    edges: list[tuple[str, str]] = []
    for caller, workflow in workflows.items():
        for job in read_workflow_jobs(workflow).values():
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


def is_summary_job(
    job_name: str,
    job: WorkflowMapping,
    dependencies: Mapping[str, set[str]],
    gate_jobs: set[str],
) -> bool:
    """Terminal jobs that inspect upstream needs results and fail on errors."""
    if any(job_name in deps for deps in dependencies.values()):
        return False
    else:
        pass
    non_gate_deps = dependencies[job_name] - gate_jobs
    raw_steps = job.get("steps")
    if not non_gate_deps or not isinstance(raw_steps, list):
        return False
    else:
        pass
    serialized = yaml.safe_dump(raw_steps)
    inspects_results = "needs.*.result" in serialized or any(
        f"needs.{dep}.result" in serialized for dep in non_gate_deps
    )
    enforces_failure = "exit 1" in serialized or "setFailed" in serialized
    return inspects_results and enforces_failure


def find_secbot_non_pr_regressions(
    workflows: Mapping[str, WorkflowMapping],
) -> dict[str, list[str]]:
    """Verify jobs downstream of secbot-gate cannot silently skip on non-PR runs."""
    effective_events = propagate_workflow_events(workflows)
    regressions: dict[str, list[str]] = {}
    for filename, workflow in workflows.items():
        jobs = read_workflow_jobs(workflow)
        dependencies: dict[str, set[str]] = {}
        for job_name, job in jobs.items():
            needs = job.get("needs", [])
            if isinstance(needs, str):
                dependencies[job_name] = {needs}
            elif isinstance(needs, list):
                dependencies[job_name] = {str(dep) for dep in needs}
            else:
                dependencies[job_name] = set()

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

        ordered_jobs = list(TopologicalSorter(dependencies).static_order())
        ancestors: dict[str, set[str]] = {}
        for job_name in ordered_jobs:
            node_ancestors = set(dependencies[job_name])
            for dep in dependencies[job_name]:
                node_ancestors.update(ancestors.get(dep, set()))
            ancestors[job_name] = node_ancestors

        gated = set(gate_jobs)
        issues: list[str] = []
        for job_name in ordered_jobs:
            if job_name in gate_jobs or dependencies[job_name].isdisjoint(gated):
                continue
            else:
                gated.add(job_name)

            job = jobs[job_name]
            condition = str(job.get("if") or "").strip()
            direct_gates = sorted(dependencies[job_name] & gate_jobs)
            non_gate_deps = sorted(dependencies[job_name] - gate_jobs)
            summary_job = is_summary_job(job_name, job, dependencies, gate_jobs)

            base_results = {gate: "skipped" for gate in gate_jobs}
            for dep in non_gate_deps:
                base_results[dep] = "success"

            if (filename, job_name) in PR_ONLY_FAILURE_HINT_JOBS:
                test_deps = [dep for dep in non_gate_deps if dep != "preflight"]
                failed_results = (
                    {**base_results, test_deps[0]: "failure"}
                    if test_deps
                    else dict(base_results)
                )
                for event in non_pr_events:
                    if (
                        evaluate_condition(
                            condition,
                            ConditionContext(event, failed_results, False, True, False),
                        )
                        is not False
                    ):
                        issues.append(f"{job_name} must skip on non-PR event {event}")
                    else:
                        pass
                if (
                    evaluate_condition(
                        condition,
                        ConditionContext(
                            "pull_request_target", failed_results, False, True, True
                        ),
                    )
                    is not False
                ):
                    issues.append(
                        f"{job_name} runs while cancelled on pull_request_target"
                    )
                else:
                    pass
                if (
                    evaluate_condition(
                        condition,
                        ConditionContext(
                            "pull_request_target", failed_results, False, True, False
                        ),
                    )
                    is False
                ):
                    issues.append(f"{job_name} skips on failed pull_request_target run")
                else:
                    pass
                if (
                    evaluate_condition(
                        condition,
                        ConditionContext(
                            "pull_request_target", base_results, True, False, False
                        ),
                    )
                    is not False
                ):
                    issues.append(f"{job_name} runs on green pull_request_target run")
                else:
                    pass
                continue
            else:
                pass

            for event in non_pr_events:
                value = evaluate_condition(
                    condition,
                    ConditionContext(
                        event_name=event,
                        needs_results=base_results,
                        success=False,
                        failure=False,
                        cancelled=False,
                    ),
                )
                if value is False:
                    issues.append(f"{job_name} skips on {event} when gate is skipped")
                else:
                    pass

            if summary_job:
                continue
            else:
                pass

            for event in non_pr_events:
                cancelled_value = evaluate_condition(
                    condition,
                    ConditionContext(
                        event_name=event,
                        needs_results=base_results,
                        success=False,
                        failure=False,
                        cancelled=True,
                    ),
                )
                if cancelled_value is not False:
                    issues.append(f"{job_name} runs while cancelled on {event}")
                else:
                    pass

            for gate in direct_gates:
                gate_cancelled_results = dict(base_results)
                gate_cancelled_results[gate] = "cancelled"
                for event in non_pr_events:
                    gate_value = evaluate_condition(
                        condition,
                        ConditionContext(
                            event_name=event,
                            needs_results=gate_cancelled_results,
                            success=False,
                            failure=False,
                            cancelled=False,
                        ),
                    )
                    if gate_value is not False:
                        issues.append(f"{job_name} ignores cancelled {gate} on {event}")
                    else:
                        pass

            allowed_failed = ALLOWED_FAILED_DEPENDENCIES.get(
                (filename, job_name), frozenset()
            )
            required_deps = [dep for dep in non_gate_deps if dep not in allowed_failed]
            non_redundant_deps = [
                dep
                for dep in required_deps
                if not any(
                    dep in ancestors[other] for other in required_deps if other != dep
                )
            ]
            for dep in non_redundant_deps:
                single_failed_results = dict(base_results)
                single_failed_results[dep] = "failure"
                for event in non_pr_events:
                    single_value = evaluate_condition(
                        condition,
                        ConditionContext(
                            event_name=event,
                            needs_results=single_failed_results,
                            success=False,
                            failure=True,
                            cancelled=False,
                        ),
                    )
                    if single_value is not False:
                        issues.append(f"{job_name} runs when {dep} fails on {event}")
                    else:
                        pass

        if issues:
            regressions[filename] = sorted(issues)
        else:
            pass
    return regressions


def find_lint_trigger_regressions(workflow: WorkflowMapping) -> list[str]:
    issues: list[str] = []
    events = read_workflow_events(workflow)
    if "merge_group" not in events:
        issues.append("lint.yaml must run on merge_group")
    else:
        pass
    if "pull_request" not in events:
        issues.append("lint.yaml must run on pull_request")
        return issues
    else:
        pass
    triggers = workflow["on"]
    if isinstance(triggers, Mapping):
        pr_config = as_mapping(triggers["pull_request"])
        if "paths" in pr_config:
            issues.append("lint.yaml must not filter pull_request paths")
        else:
            pass
        if "paths-ignore" in pr_config:
            issues.append("lint.yaml must not ignore pull_request paths")
        else:
            pass
        if "types" in pr_config:
            raw_types = pr_config["types"]
            if isinstance(raw_types, str):
                configured_types = {raw_types}
            elif isinstance(raw_types, list):
                configured_types = {str(item) for item in raw_types}
            else:
                configured_types = set()
            if not REQUIRED_PULL_REQUEST_TYPES.issubset(configured_types):
                issues.append(
                    "lint.yaml pull_request types must include opened, synchronize, and reopened"
                )
            else:
                pass
        else:
            pass
    else:
        pass
    return issues


def find_concurrency_queue_regressions(
    workflows: Mapping[str, WorkflowMapping],
) -> dict[str, list[str]]:
    """Validate concurrency.queue entries ignored by actionlint schema lag."""
    regressions: dict[str, list[str]] = {}
    for filename, workflow in workflows.items():
        issues: list[str] = []
        scopes: list[tuple[str, WorkflowMapping]] = [
            ("workflow", as_mapping(workflow.get("concurrency")))
        ]
        for job_name, job in read_workflow_jobs(workflow).items():
            scopes.append((job_name, as_mapping(job.get("concurrency"))))
        for scope, concurrency in scopes:
            if "queue" not in concurrency:
                continue
            else:
                pass
            queue_value = str(concurrency["queue"]).strip()
            if queue_value not in VALID_CONCURRENCY_QUEUES:
                issues.append(f"{scope} has invalid concurrency.queue: {queue_value}")
            else:
                pass
            cancel_value = (
                str(concurrency.get("cancel-in-progress", "false")).strip().lower()
            )
            if queue_value == "max" and cancel_value == "true":
                issues.append(
                    f"{scope} combines concurrency.queue=max with cancel-in-progress=true"
                )
            else:
                pass
        if issues:
            regressions[filename] = sorted(issues)
        else:
            pass
    return regressions


def read_workflow_policy(path: Path = WORKFLOW_POLICY_PATH) -> Mapping[str, object]:
    loaded = yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)
    if isinstance(loaded, Mapping):
        return loaded
    else:
        raise TypeError(f"Unsupported workflow policy definition: {loaded!r}")


def find_workflow_policy_regressions(
    workflows: Mapping[str, WorkflowMapping],
    policy: Mapping[str, object],
) -> list[str]:
    """Compare policy-restricted workflow triggers against workflow-policy.yaml."""
    actual_restricted: dict[str, set[str]] = {}
    for filename, workflow in workflows.items():
        restricted = read_workflow_events(workflow) - UNRESTRICTED_WORKFLOW_EVENTS
        if restricted:
            actual_restricted[filename] = restricted
        else:
            pass

    issues: list[str] = []
    listed_workflows = set(policy)
    stale_workflows = sorted(listed_workflows - set(actual_restricted))
    for filename in stale_workflows:
        issues.append(
            f"{filename} has no restricted events and must be removed from workflow-policy.yaml"
        )

    missing_workflows = sorted(set(actual_restricted) - listed_workflows)
    for filename in missing_workflows:
        events = sorted(actual_restricted[filename])
        issues.append(
            f"{filename} declares restricted events {events} missing from workflow-policy.yaml"
        )

    for filename in sorted(set(actual_restricted) & listed_workflows):
        raw_events = policy[filename]
        if not isinstance(raw_events, list) or not raw_events:
            issues.append(
                f"{filename} policy entry must be a non-empty list, got {raw_events!r}"
            )
            continue
        else:
            pass
        listed_events = {str(event) for event in raw_events}
        unlisted = sorted(actual_restricted[filename] - listed_events)
        stale_events = sorted(listed_events - actual_restricted[filename])
        if unlisted:
            issues.append(f"{filename} declares unlisted restricted events: {unlisted}")
        else:
            pass
        if stale_events:
            issues.append(
                f"{filename} has stale or unrestricted events in workflow-policy.yaml: {stale_events}"
            )
        else:
            pass

    return sorted(issues)


def has_write_permissions(permissions_value: object) -> list[str]:
    """Return sorted write scopes from a workflow or job permissions block."""
    if isinstance(permissions_value, str):
        if permissions_value.strip().lower() == "write-all":
            return ["write-all"]
        else:
            return []
    elif isinstance(permissions_value, Mapping):
        scopes = [
            str(scope)
            for scope, level in permissions_value.items()
            if str(level).strip().lower() == "write"
        ]
        return sorted(scopes)
    else:
        return []


def find_privileged_review_trigger_regressions(
    workflows: Mapping[str, WorkflowMapping],
) -> dict[str, list[str]]:
    """Block write perms on pull_request_review triggers and unpinned privileged checkouts."""
    regressions: dict[str, list[str]] = {}
    for filename, workflow in workflows.items():
        events = read_workflow_events(workflow)
        review_events = sorted(events & PRIVILEGED_REVIEW_EVENTS)
        has_workflow_run = "workflow_run" in events
        if not review_events and not has_workflow_run:
            continue
        else:
            pass

        issues: list[str] = []
        workflow_writes = has_write_permissions(workflow.get("permissions"))
        jobs = read_workflow_jobs(workflow)

        if review_events:
            if workflow_writes:
                issues.append(
                    f"workflow triggers on {review_events} with top-level write permissions {workflow_writes}"
                )
            else:
                pass
            for job_name, job in jobs.items():
                job_writes = has_write_permissions(job.get("permissions"))
                if job_writes:
                    issues.append(
                        f"{job_name} triggers on {review_events} with job write permissions {job_writes}"
                    )
                else:
                    pass

        for job_name, job in jobs.items():
            job_writes = has_write_permissions(job.get("permissions"))
            is_privileged_job = bool(workflow_writes or job_writes)
            requires_explicit_ref = bool(review_events) or (
                has_workflow_run and is_privileged_job
            )
            if not requires_explicit_ref:
                continue
            else:
                raw_steps = job.get("steps")
            if not isinstance(raw_steps, list):
                continue
            else:
                pass
            for step in raw_steps:
                step_mapping = as_mapping(step)
                uses = str(step_mapping.get("uses", "")).strip()
                if not uses.startswith("actions/checkout@"):
                    continue
                else:
                    step_with = as_mapping(step_mapping.get("with"))
                ref_value = str(step_with.get("ref", "")).strip()
                if ref_value not in TRUSTED_PRIVILEGED_CHECKOUT_REFS:
                    issues.append(
                        f"{job_name} runs actions/checkout with untrusted with.ref {ref_value!r} under {sorted(events & (PRIVILEGED_REVIEW_EVENTS | {'workflow_run'}))}"
                    )
                else:
                    pass

        if issues:
            regressions[filename] = sorted(issues)
        else:
            pass
    return regressions


def test_workflow_policy_matches_restricted_workflow_triggers() -> None:
    issues = find_workflow_policy_regressions(WORKFLOWS, read_workflow_policy())
    assert not issues, f"Workflow policy regressions: {issues}"


def test_privileged_review_and_workflow_run_triggers_enforce_safe_boundaries() -> None:
    regressions = find_privileged_review_trigger_regressions(WORKFLOWS)
    assert not regressions, f"Privileged trigger regressions: {regressions}"


def test_privileged_review_trigger_guard_catches_write_perms_and_unpinned_checkout() -> (
    None
):
    synthetic: dict[str, WorkflowMapping] = {
        "unsafe-review.yaml": {
            "on": {"pull_request_review": {"types": ["submitted"]}},
            "permissions": {"contents": "write", "pull-requests": "write"},
            "jobs": {
                "merge": {
                    "steps": [
                        {
                            "uses": "actions/checkout@v4",
                            "with": {"persist-credentials": "false"},
                        }
                    ]
                }
            },
        },
        "unsafe-workflow-run.yaml": {
            "on": {"workflow_run": {"workflows": ["Lint"], "types": ["completed"]}},
            "permissions": {"contents": "write"},
            "jobs": {
                "run": {
                    "steps": [
                        {"uses": "actions/checkout@v4"},
                    ]
                }
            },
        },
        "hostile-workflow-run-head.yaml": {
            "on": {"workflow_run": {"workflows": ["Lint"], "types": ["completed"]}},
            "permissions": {"contents": "write"},
            "jobs": {
                "deploy": {
                    "steps": [
                        {
                            "uses": "actions/checkout@v4",
                            "with": {
                                "ref": "${{ github.event.workflow_run.head_sha }}"
                            },
                        },
                    ]
                }
            },
        },
        "safe-relay.yaml": {
            "on": {"pull_request_review": {"types": ["submitted"]}},
            "permissions": {},
            "jobs": {"relay": {"steps": [{"run": "echo ok"}]}},
        },
        "safe-workflow-run.yaml": {
            "on": {"workflow_run": {"workflows": ["Lint"], "types": ["completed"]}},
            "permissions": {"contents": "write"},
            "jobs": {
                "run": {
                    "steps": [
                        {
                            "uses": "actions/checkout@v4",
                            "with": {"ref": "main", "persist-credentials": "false"},
                        },
                        {
                            "uses": "actions/checkout@v4",
                            "with": {
                                "ref": "${{ github.event.repository.default_branch }}",
                                "persist-credentials": "false",
                            },
                        },
                        {
                            "uses": "actions/checkout@v4",
                            "with": {"ref": "gh-pages", "persist-credentials": "false"},
                        },
                    ]
                }
            },
        },
    }

    assert find_privileged_review_trigger_regressions(synthetic) == {
        "unsafe-review.yaml": [
            "merge runs actions/checkout with untrusted with.ref '' under ['pull_request_review']",
            "workflow triggers on ['pull_request_review'] with top-level write permissions ['contents', 'pull-requests']",
        ],
        "unsafe-workflow-run.yaml": [
            "run runs actions/checkout with untrusted with.ref '' under ['workflow_run']",
        ],
        "hostile-workflow-run-head.yaml": [
            "deploy runs actions/checkout with untrusted with.ref '${{ github.event.workflow_run.head_sha }}' under ['workflow_run']",
        ],
    }


def test_workflow_policy_guard_is_bidirectional_and_ignores_unrestricted_workflows() -> (
    None
):
    synthetic_workflows: dict[str, WorkflowMapping] = {
        "harmless-unlisted.yaml": {
            "on": [
                "issue_comment",
                "push",
                "release",
                "schedule",
                "workflow_call",
                "workflow_dispatch",
            ]
        },
        "harmless-listed.yaml": {"on": ["workflow_dispatch"]},
        "pr-ok.yaml": {"on": {"pull_request": {}, "workflow_dispatch": {}}},
        "pr-new.yaml": {"on": ["pull_request_target", "pull_request_review"]},
        "pr-drift.yaml": {"on": ["pull_request", "workflow_run"]},
        "pr-null.yaml": {"on": ["pull_request"]},
    }
    synthetic_policy: dict[str, object] = {
        "pr-ok.yaml": ["pull_request"],
        "pr-drift.yaml": ["pull_request", "merge_group"],
        "pr-null.yaml": None,
        "deleted.yaml": ["pull_request_target"],
        "harmless-listed.yaml": [],
    }

    assert find_workflow_policy_regressions(synthetic_workflows, synthetic_policy) == [
        "deleted.yaml has no restricted events and must be removed from workflow-policy.yaml",
        "harmless-listed.yaml has no restricted events and must be removed from workflow-policy.yaml",
        "pr-drift.yaml declares unlisted restricted events: ['workflow_run']",
        "pr-drift.yaml has stale or unrestricted events in workflow-policy.yaml: ['merge_group']",
        "pr-new.yaml declares restricted events ['pull_request_review', 'pull_request_target'] missing from workflow-policy.yaml",
        "pr-null.yaml policy entry must be a non-empty list, got None",
    ]


def test_lint_runs_on_all_pull_requests() -> None:
    issues = find_lint_trigger_regressions(WORKFLOWS["lint.yaml"])
    assert not issues, f"lint.yaml trigger regressions: {issues}"


def test_lint_trigger_guard_accepts_shorthand_and_rejects_filtered_pull_requests() -> (
    None
):
    assert find_lint_trigger_regressions({"on": ["pull_request", "merge_group"]}) == []
    assert find_lint_trigger_regressions({"on": "pull_request"}) == [
        "lint.yaml must run on merge_group"
    ]
    assert (
        find_lint_trigger_regressions(
            {
                "on": {
                    "pull_request": {"types": ["opened", "synchronize", "reopened"]},
                    "merge_group": None,
                }
            }
        )
        == []
    )
    assert find_lint_trigger_regressions(
        {"on": {"pull_request": {"types": ["closed"]}, "merge_group": None}}
    ) == ["lint.yaml pull_request types must include opened, synchronize, and reopened"]
    assert find_lint_trigger_regressions(
        {"on": {"pull_request": {"paths": ["sglang_omni/**"]}, "merge_group": None}}
    ) == ["lint.yaml must not filter pull_request paths"]


def test_workflow_concurrency_queues_are_valid() -> None:
    regressions = find_concurrency_queue_regressions(WORKFLOWS)
    assert not regressions, f"Workflow concurrency.queue regressions: {regressions}"


def test_concurrency_queue_guard_rejects_invalid_values_and_cancel_in_progress() -> (
    None
):
    synthetic: dict[str, WorkflowMapping] = {
        "bad.yaml": {
            "concurrency": {"group": "g", "queue": "nonsense"},
            "jobs": {
                "run": {
                    "concurrency": {
                        "group": "j",
                        "queue": "max",
                        "cancel-in-progress": "true",
                    }
                }
            },
        }
    }

    assert find_concurrency_queue_regressions(synthetic) == {
        "bad.yaml": [
            "run combines concurrency.queue=max with cancel-in-progress=true",
            "workflow has invalid concurrency.queue: nonsense",
        ]
    }


def test_secbot_workflows_guard_non_pr_jobs() -> None:
    regressions = find_secbot_non_pr_regressions(WORKFLOWS)
    assert not regressions, f"Workflow secbot-gate regressions: {regressions}"


def test_secbot_guard_catches_boolean_and_dependency_counterexamples() -> None:
    synthetic: dict[str, WorkflowMapping] = {
        "caller.yaml": {
            "on": {"schedule": [{"cron": "0 0 * * *"}]},
            "jobs": {"invoke": {"uses": "./.github/workflows/callee.yaml"}},
        },
        "callee.yaml": {
            "on": {
                "pull_request_target": {},
                "workflow_call": {},
                "workflow_dispatch": {},
            },
            "jobs": {
                "gate": {"uses": SECBOT_GATE_WORKFLOW},
                "preflight": {
                    "needs": ["gate"],
                    "if": "always() && !cancelled() && needs.gate.result != 'cancelled'",
                },
                "preflight-trailing-success": {
                    "needs": ["gate"],
                    "if": "always() && !cancelled() && needs.gate.result != 'cancelled' && success()",
                },
                "prefetch": {
                    "needs": ["preflight"],
                    "if": "(success() || ((github.event_name == 'workflow_dispatch' || github.event_name == 'schedule') && !cancelled())) && needs.preflight.result == 'SUCCESS' && needs.preflight.outputs.mode == 'nightly'",
                },
                "implicit-skip": {"needs": ["preflight"]},
                "top-level-success-and": {
                    "needs": ["preflight"],
                    "if": "(success() && ((github.event_name == 'workflow_dispatch' || github.event_name == 'schedule') && !cancelled())) && needs.preflight.result == 'success'",
                },
                "always-and-success": {
                    "needs": ["preflight"],
                    "if": "always() && success() && !cancelled() && needs.preflight.result == 'success'",
                },
                "negated-schedule": {
                    "needs": ["preflight"],
                    "if": "(success() || ((github.event_name == 'workflow_dispatch' || github.event_name != 'schedule') && !cancelled())) && needs.preflight.result == 'success'",
                },
                "bare-not-cancelled": {
                    "needs": ["preflight"],
                    "if": "!cancelled()",
                },
                "missing-prefetch-check": {
                    "needs": ["preflight", "prefetch"],
                    "if": "(success() || ((github.event_name == 'workflow_dispatch' || github.event_name == 'schedule') && !cancelled())) && needs.preflight.result == 'success'",
                },
                "always-missing-prefetch-check": {
                    "needs": ["preflight", "prefetch"],
                    "if": "always() && !cancelled() && needs.preflight.result == 'success'",
                },
                "dispatch-ignores-failed-preflight": {
                    "needs": ["preflight"],
                    "if": "(success() || ((github.event_name == 'workflow_dispatch' || (github.event_name == 'schedule' && needs.preflight.result == 'success')) && !cancelled()))",
                },
                "valid-non-pr-inequality": {
                    "needs": ["preflight"],
                    "if": "!cancelled() && github.event_name != 'pull_request_target' && needs.preflight.result == 'success'",
                },
                "broken-summary": {
                    "needs": ["preflight", "prefetch"],
                    "if": "success()",
                    "steps": [
                        {
                            "run": "if [ '${{ needs.prefetch.result }}' != 'success' ]; then exit 1; fi"
                        }
                    ],
                },
            },
        },
    }

    assert find_secbot_non_pr_regressions(synthetic) == {
        "callee.yaml": [
            "always-and-success skips on schedule when gate is skipped",
            "always-and-success skips on workflow_dispatch when gate is skipped",
            "always-missing-prefetch-check runs when prefetch fails on schedule",
            "always-missing-prefetch-check runs when prefetch fails on workflow_dispatch",
            "bare-not-cancelled runs when preflight fails on schedule",
            "bare-not-cancelled runs when preflight fails on workflow_dispatch",
            "broken-summary skips on schedule when gate is skipped",
            "broken-summary skips on workflow_dispatch when gate is skipped",
            "dispatch-ignores-failed-preflight runs when preflight fails on workflow_dispatch",
            "implicit-skip skips on schedule when gate is skipped",
            "implicit-skip skips on workflow_dispatch when gate is skipped",
            "missing-prefetch-check runs when prefetch fails on schedule",
            "missing-prefetch-check runs when prefetch fails on workflow_dispatch",
            "negated-schedule skips on schedule when gate is skipped",
            "preflight-trailing-success skips on schedule when gate is skipped",
            "preflight-trailing-success skips on workflow_dispatch when gate is skipped",
            "top-level-success-and skips on schedule when gate is skipped",
            "top-level-success-and skips on workflow_dispatch when gate is skipped",
        ]
    }
