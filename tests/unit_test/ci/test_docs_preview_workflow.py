"""Check the Docs Preview workflow: its wiring and its resolve step.

The repository's Actions execution-protection policy rejects the events the
workflow once declared, so ``docs-preview.yaml`` is a reusable workflow that
``pr-documentation-labeler.yml`` calls; the wiring tests read both files. The
resolve step is JavaScript inside ``docs-preview.yaml``, so the remaining tests
execute it with Node, as actions/github-script does, and stub the few GitHub
API calls it makes. Those skip when Node is not installed.
"""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
WORKFLOW_PATH = REPO_ROOT / ".github/workflows/docs-preview.yaml"
LABELER_PATH = REPO_ROOT / ".github/workflows/pr-documentation-labeler.yml"
NODE = shutil.which("node")

OWNER = "sgl-project"
REPO = "sglang-omni"
HEAD_SHA = "a" * 40
RUN_ID = 4242
DOCS_FILES = ({"filename": "docs/cookbook/topic.md"},)
DOCS_ARTIFACTS = ({"name": "docs-html", "expired": False},)

HARNESS = """
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const outputs = {};
const calls = [];
const messages = [];
const core = {
  info: (message) => { messages.push(message); },
  setOutput: (name, value) => { outputs[name] = value; },
};
const context = { repo: { owner: input.owner, repo: input.repo } };
// A stubbed list answers with the next element of its sequence and then
// repeats the last one, so a test can let a run finish or a head move.
const next = (sequence) => (sequence.length > 1 ? sequence.shift() : sequence[0]);
const github = {
  paginate: async (fn, params) => (await fn(params)).data,
  rest: {
    pulls: {
      get: async (params) => { calls.push(['pulls.get', params]); return { data: next(input.pulls) }; },
      listFiles: async (params) => { calls.push(['pulls.listFiles', params]); return { data: input.files }; },
    },
    actions: {
      listWorkflowRuns: async (params) => {
        calls.push(['actions.listWorkflowRuns', params]);
        return { data: { workflow_runs: next(input.docsCheckRuns) } };
      },
      listWorkflowRunArtifacts: async (params) => {
        calls.push(['actions.listWorkflowRunArtifacts', params]);
        return { data: { artifacts: input.artifacts } };
      },
    },
  },
};
Object.assign(process.env, input.env);
(async () => { SCRIPT })()
  .then(() => process.stdout.write(JSON.stringify({ outputs, calls, messages })))
  .catch((error) => { process.stderr.write(String(error.stack)); process.exit(1); });
"""


def load_workflow(path):
    workflow = yaml.safe_load(path.read_text(encoding="utf-8"))
    # PyYAML reads the bare key `on` as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    return workflow, triggers


def resolve_step():
    workflow, _ = load_workflow(WORKFLOW_PATH)
    steps = workflow["jobs"]["decide"]["steps"]
    (step,) = [s for s in steps if s.get("id") == "resolve"]
    return workflow["env"], step


def pull_request(
    number=7,
    head_sha=HEAD_SHA,
    labels=("documentation",),
    author_association="MEMBER",
    state="open",
):
    return {
        "number": number,
        "state": state,
        "labels": [{"name": name} for name in labels],
        "author_association": author_association,
        "head": {"sha": head_sha, "repo": {"full_name": f"forker/{REPO}"}},
        "base": {"repo": {"full_name": f"{OWNER}/{REPO}"}},
    }


def docs_check_run(status="completed", conclusion="success", run_id=RUN_ID):
    return {"id": run_id, "status": status, "conclusion": conclusion}


def run_resolve(
    trigger,
    pulls,
    label="",
    files=DOCS_FILES,
    docs_check_runs=((docs_check_run(),),),
    artifacts=DOCS_ARTIFACTS,
    wait_minutes=1,
):
    env, step = resolve_step()
    payload = {
        "owner": OWNER,
        "repo": REPO,
        "env": {
            "DOCS_LABEL": env["DOCS_LABEL"],
            "APPROVAL_LABEL": env["APPROVAL_LABEL"],
            "PR_NUMBER": str(pulls[0]["number"]),
            "TRIGGER": trigger,
            "LABEL": label,
            "DOCS_CHECK_WAIT_MINUTES": str(wait_minutes),
            "DOCS_CHECK_POLL_SECONDS": "0",
        },
        "pulls": list(pulls),
        "files": list(files),
        "docsCheckRuns": [list(runs) for runs in docs_check_runs],
        "artifacts": list(artifacts),
    }
    indented = step["with"]["script"].replace("\n", "\n  ")
    with tempfile.TemporaryDirectory() as directory:
        harness = Path(directory) / "resolve.js"
        harness.write_text(HARNESS.replace("SCRIPT", indented), encoding="utf-8")
        completed = subprocess.run(
            [NODE, str(harness)],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=False,
        )
    assert completed.returncode == 0, completed.stderr
    return json.loads(completed.stdout)


def calls_to(result, method):
    return [params for name, params in result["calls"] if name == method]


# --- wiring: the policy rejects the workflow's own events --------------------


def test_the_preview_workflow_declares_no_event_the_policy_rejects():
    _, triggers = load_workflow(WORKFLOW_PATH)

    assert list(triggers) == ["workflow_call"]
    assert list(triggers["workflow_call"]["inputs"]) == [
        "pr_number",
        "trigger",
        "label",
    ]


def test_the_labeler_calls_the_preview_on_the_events_it_receives():
    labeler, triggers = load_workflow(LABELER_PATH)
    _, preview_triggers = load_workflow(WORKFLOW_PATH)

    assert set(triggers["pull_request_target"]["types"]) >= {
        "opened",
        "reopened",
        "synchronize",
        "ready_for_review",
        "labeled",
        "unlabeled",
        "closed",
    }
    assert triggers["workflow_dispatch"]["inputs"]["preview_docs"]["type"] == "boolean"

    preview = labeler["jobs"]["docs-preview"]
    assert preview["uses"] == "./.github/workflows/docs-preview.yaml"
    assert preview["needs"] == "label"
    assert set(preview["with"]) == set(preview_triggers["workflow_call"]["inputs"])
    for trigger in ("manual", "closed", "labeled", "unlabeled", "update"):
        assert f"'{trigger}'" in preview["with"]["trigger"]
    assert "!cancelled()" in preview["if"]
    assert "inputs.preview_docs" in preview["if"]
    assert preview["permissions"] == {
        "actions": "read",
        "contents": "write",
        "pull-requests": "write",
    }


def test_the_label_job_ignores_the_events_added_for_the_preview():
    labeler, _ = load_workflow(LABELER_PATH)
    condition = labeler["jobs"]["label"]["if"]

    assert "!inputs.preview_docs" in condition
    for action in ("opened", "reopened", "synchronize", "ready_for_review", "edited"):
        assert f'"{action}"' in condition
    for action in ("labeled", "unlabeled", "closed"):
        assert f'"{action}"' not in condition


def test_the_resolve_step_reads_the_call_inputs():
    _, step = resolve_step()

    assert step["env"]["PR_NUMBER"] == "${{ inputs.pr_number }}"
    assert step["env"]["TRIGGER"] == "${{ inputs.trigger }}"
    assert step["env"]["LABEL"] == "${{ inputs.label }}"


# --- the resolve step ---------------------------------------------------------

node_required = pytest.mark.skipif(NODE is None, reason="Node is not installed")


@node_required
def test_a_documentation_pull_request_from_a_member_deploys_once_docs_check_finishes():
    result = run_resolve(
        "update",
        [pull_request()],
        docs_check_runs=[
            [docs_check_run(status="in_progress", conclusion=None)],
            [docs_check_run()],
        ],
    )

    assert result["outputs"] == {
        "candidate": "deploy",
        "number": "7",
        "head_sha": HEAD_SHA,
        "run_id": str(RUN_ID),
    }
    runs_calls = calls_to(result, "actions.listWorkflowRuns")
    assert len(runs_calls) >= 2
    assert runs_calls[0] == {
        "owner": OWNER,
        "repo": REPO,
        "workflow_id": "docs-check.yaml",
        "head_sha": HEAD_SHA,
        "event": "pull_request",
        "per_page": 10,
    }


@node_required
def test_a_pull_request_that_leaves_docs_unchanged_waits_for_nothing():
    result = run_resolve(
        "update", [pull_request()], files=[{"filename": "sglang_omni/x.py"}]
    )

    assert result["outputs"] == {
        "candidate": "none",
        "number": "7",
        "head_sha": HEAD_SHA,
    }
    assert calls_to(result, "actions.listWorkflowRuns") == []


@node_required
def test_an_unlabeled_untrusted_pull_request_is_not_deployed():
    result = run_resolve(
        "update", [pull_request(labels=(), author_association="CONTRIBUTOR")]
    )

    assert result["outputs"]["candidate"] == "none"
    assert calls_to(result, "pulls.listFiles") == []
    assert calls_to(result, "actions.listWorkflowRuns") == []


@node_required
def test_an_approved_label_defers_to_the_approval_check():
    result = run_resolve(
        "update",
        [pull_request(labels=("ci-approved",), author_association="CONTRIBUTOR")],
    )

    assert result["outputs"]["candidate"] == "deploy-if-approved"
    assert result["outputs"]["run_id"] == str(RUN_ID)


@node_required
def test_a_head_that_moves_during_the_wait_is_left_to_the_later_call():
    newer_head = "b" * 40
    result = run_resolve(
        "update",
        [pull_request(), pull_request(head_sha=newer_head)],
        docs_check_runs=[[docs_check_run(status="in_progress", conclusion=None)]],
    )

    assert result["outputs"]["candidate"] == "none"
    assert any("head moved" in message for message in result["messages"])


@node_required
def test_no_docs_check_run_within_the_wait_deploys_nothing():
    result = run_resolve(
        "update", [pull_request()], docs_check_runs=[[]], wait_minutes=0
    )

    assert result["outputs"]["candidate"] == "none"
    assert any("No Docs Check run" in message for message in result["messages"])


@node_required
def test_a_docs_check_that_does_not_finish_within_the_wait_deploys_nothing():
    result = run_resolve(
        "update",
        [pull_request()],
        docs_check_runs=[[docs_check_run(status="in_progress", conclusion=None)]],
        wait_minutes=0,
    )

    assert result["outputs"]["candidate"] == "none"
    assert any("has not finished" in message for message in result["messages"])


@node_required
@pytest.mark.parametrize(
    ("run", "artifacts"),
    [
        (docs_check_run(), []),
        (docs_check_run(conclusion="failure"), list(DOCS_ARTIFACTS)),
    ],
    ids=["no_docs_artifact", "failed_build"],
)
def test_a_finished_docs_check_without_a_usable_build_deploys_nothing(run, artifacts):
    result = run_resolve(
        "update", [pull_request()], docs_check_runs=[[run]], artifacts=artifacts
    )

    assert result["outputs"]["candidate"] == "none"
    assert "run_id" not in result["outputs"]


@node_required
def test_closing_the_pull_request_removes_the_preview():
    result = run_resolve("closed", [pull_request(state="closed")])

    assert result["outputs"] == {
        "candidate": "remove",
        "number": "7",
        "head_sha": HEAD_SHA,
    }
    assert [name for name, _ in result["calls"]] == ["pulls.get"]


@node_required
@pytest.mark.parametrize(
    ("label", "labels", "expected"),
    [
        ("documentation", (), "remove"),
        ("documentation", ("ci-approved",), "remove-unless-approved"),
        ("ci-approved", ("documentation",), "none"),
        ("bug", ("documentation",), "none"),
    ],
    ids=["docs_label_gone", "approval_remains", "still_qualifies", "other_label"],
)
def test_removing_a_label_removes_the_preview_unless_the_pull_request_still_qualifies(
    label, labels, expected
):
    result = run_resolve("unlabeled", [pull_request(labels=labels)], label=label)

    assert result["outputs"]["candidate"] == expected
    assert calls_to(result, "actions.listWorkflowRuns") == []


@node_required
def test_adding_a_qualifying_label_deploys_the_existing_build():
    result = run_resolve("labeled", [pull_request()], label="documentation")

    assert result["outputs"]["candidate"] == "deploy"
    assert result["outputs"]["run_id"] == str(RUN_ID)


@node_required
def test_adding_an_unrelated_label_deploys_nothing():
    result = run_resolve("labeled", [pull_request()], label="bug")

    assert result["outputs"]["candidate"] == "none"
    assert [name for name, _ in result["calls"]] == ["pulls.get"]


@node_required
def test_a_manual_request_deploys_regardless_of_labels():
    result = run_resolve(
        "manual", [pull_request(labels=(), author_association="CONTRIBUTOR")]
    )

    assert result["outputs"]["candidate"] == "deploy"
    assert result["outputs"]["run_id"] == str(RUN_ID)


@node_required
def test_a_closed_pull_request_gets_no_manual_deploy():
    result = run_resolve("manual", [pull_request(state="closed")])

    assert result["outputs"]["candidate"] == "none"
    assert [name for name, _ in result["calls"]] == ["pulls.get"]
