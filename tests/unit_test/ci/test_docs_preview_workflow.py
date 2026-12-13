"""Run the resolve step of the Docs Preview workflow against fake API data.

The step is JavaScript inside ``.github/workflows/docs-preview.yaml``, so these
tests execute it with Node, as actions/github-script does, and stub the few
GitHub API calls it makes. They skip when Node is not installed.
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
NODE = shutil.which("node")

OWNER = "sgl-project"
REPO = "sglang-omni"
HEAD_SHA = "a" * 40
RUN_ID = 4242

HARNESS = """
const input = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const outputs = {};
const calls = [];
const core = {
  info: () => {},
  setOutput: (name, value) => { outputs[name] = value; },
};
const context = {
  eventName: input.eventName,
  repo: { owner: input.owner, repo: input.repo },
  payload: input.payload,
};
const github = { rest: {
  // GitHub returns no pull requests for a commit that lives in a fork.
  repos: {
    listPullRequestsAssociatedWithCommit: async (params) => {
      calls.push(['repos.listPullRequestsAssociatedWithCommit', params]);
      return { data: [] };
    },
  },
  pulls: {
    list: async (params) => { calls.push(['pulls.list', params]); return { data: input.pulls }; },
  },
  actions: {
    listWorkflowRunArtifacts: async (params) => {
      calls.push(['actions.listWorkflowRunArtifacts', params]);
      return { data: { artifacts: input.artifacts } };
    },
  },
} };
process.env.DOCS_LABEL = input.docsLabel;
process.env.APPROVAL_LABEL = input.approvalLabel;
(async () => { SCRIPT })()
  .then(() => process.stdout.write(JSON.stringify({ outputs, calls })))
  .catch((error) => { process.stderr.write(String(error.stack)); process.exit(1); });
"""


def resolve_script():
    workflow = yaml.safe_load(WORKFLOW_PATH.read_text(encoding="utf-8"))
    env = workflow["env"]
    steps = workflow["jobs"]["decide"]["steps"]
    (step,) = [s for s in steps if s.get("id") == "resolve"]
    return step["with"]["script"], env["DOCS_LABEL"], env["APPROVAL_LABEL"]


def workflow_run(head_owner="forker", head_branch="docs/topic", head_sha=HEAD_SHA):
    return {
        "id": RUN_ID,
        "event": "pull_request",
        "conclusion": "success",
        "head_sha": head_sha,
        "head_branch": head_branch,
        "head_repository": {
            "full_name": f"{head_owner}/{REPO}",
            "owner": {"login": head_owner},
        },
    }


def pull_request(
    number=7,
    head_owner="forker",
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
        "head": {
            "sha": head_sha,
            "repo": {"full_name": f"{head_owner}/{REPO}"},
        },
        "base": {"repo": {"full_name": f"{OWNER}/{REPO}"}},
    }


def run_resolve(run, pulls, artifacts=({"name": "docs-html", "expired": False},)):
    script, docs_label, approval_label = resolve_script()
    payload = {
        "eventName": "workflow_run",
        "owner": OWNER,
        "repo": REPO,
        "docsLabel": docs_label,
        "approvalLabel": approval_label,
        "payload": {"workflow_run": run},
        "pulls": list(pulls),
        "artifacts": list(artifacts),
    }
    indented = script.replace("\n", "\n  ")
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


pytestmark = pytest.mark.skipif(NODE is None, reason="Node is not installed")


def test_a_fork_pull_request_is_found_by_its_head_branch():
    result = run_resolve(workflow_run(), [pull_request()])

    assert result["outputs"] == {
        "candidate": "deploy",
        "number": "7",
        "head_sha": HEAD_SHA,
        "run_id": str(RUN_ID),
    }
    (list_call,) = [c for c in result["calls"] if c[0] == "pulls.list"]
    assert list_call[1] == {
        "owner": OWNER,
        "repo": REPO,
        "state": "open",
        "head": "forker:docs/topic",
        "per_page": 100,
    }


def test_a_same_repository_pull_request_is_found_too():
    result = run_resolve(
        workflow_run(head_owner=OWNER, head_branch="ci/topic"),
        [pull_request(number=9, head_owner=OWNER)],
    )

    assert result["outputs"]["candidate"] == "deploy"
    assert result["outputs"]["number"] == "9"
    (list_call,) = [c for c in result["calls"] if c[0] == "pulls.list"]
    assert list_call[1]["head"] == f"{OWNER}:ci/topic"


def test_no_matching_open_pull_request_deploys_nothing():
    result = run_resolve(workflow_run(), [])

    assert result["outputs"] == {"candidate": "none"}
    assert all(c[0] != "actions.listWorkflowRunArtifacts" for c in result["calls"])


def test_a_run_for_a_superseded_head_deploys_nothing():
    newer_head = "b" * 40
    result = run_resolve(workflow_run(), [pull_request(head_sha=newer_head)])

    assert result["outputs"] == {"candidate": "none"}


def test_a_pull_request_from_another_fork_with_the_same_branch_is_not_matched():
    result = run_resolve(workflow_run(), [pull_request(head_owner="someone-else")])

    assert result["outputs"] == {"candidate": "none"}


def test_a_run_without_a_head_repository_skips_the_lookup():
    run = workflow_run()
    run["head_repository"] = None
    result = run_resolve(run, [pull_request()])

    assert result["outputs"] == {"candidate": "none"}
    assert result["calls"] == []


def test_an_unlabeled_untrusted_pull_request_is_found_but_not_deployed():
    result = run_resolve(
        workflow_run(),
        [pull_request(labels=(), author_association="CONTRIBUTOR")],
    )

    assert result["outputs"]["candidate"] == "none"
    assert result["outputs"]["number"] == "7"


def test_a_run_without_a_docs_artifact_deploys_nothing():
    result = run_resolve(workflow_run(), [pull_request()], artifacts=[])

    assert result["outputs"]["candidate"] == "none"
    assert result["outputs"]["number"] == "7"
    assert "run_id" not in result["outputs"]
