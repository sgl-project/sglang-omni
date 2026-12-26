# SPDX-License-Identifier: Apache-2.0
"""enforce: every pin a binding verdict needs is a precondition, checked against what views records."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from scripts.docs_review.gate import GateConfig
from scripts.docs_review.mine import write_cases
from scripts.docs_review.replay import (
    ReplayCase,
    dataset_fingerprint,
    freeze_dataset,
    labels_fingerprint,
    load_cases,
    manifest_path,
)
from scripts.review_docs import NEEDS_HUMAN_EXIT_CODE, main
from tests.unit_test.scripts.test_docs_review_gate import (
    ENFORCE_CONFIRMED,
    GUIDE,
    PERFORMANCE_LABEL,
    PORT_LABEL,
    replay_cases,
    write_replay_run,
)

# Synthetic limits for tests only: no threshold has been chosen for real use.
SYNTHETIC_THRESHOLDS = {
    "minimum_recall_gain": 0.05,
    "maximum_false_positive_rise_per_case": 0.1,
    "minimum_paired_coverage": 0.9,
}
RUNS = ("a1", "a2", "c1")
HEAD = "b" * 40


@dataclass(frozen=True)
class Scored:
    """Saved runs, their frozen cases and their views outputs, shared by the tests below."""

    root: Path
    cases: Path
    views: list[Path]


def views_into(root: Path, cases: Path, name: str, output: Path, *extra: str) -> Path:
    """views on the saved run root/name, scored evidence-v2 on these cases."""
    assert (
        main(
            [
                "views",
                "--cases",
                str(cases),
                "--run",
                str(root / name),
                "--scoring",
                "evidence-v2",
                *extra,
                "--output-directory",
                str(output),
            ]
        )
        == 0
    )
    return output


def score_every_run(root: Path, cases: Path, output: Path, *extra: str) -> list[Path]:
    return [views_into(root, cases, name, output / name, *extra) for name in RUNS]


@pytest.fixture(scope="module")
def scored(tmp_path_factory: pytest.TempPathFactory) -> Scored:
    """Two runs of the current version and a candidate that finds six more port defects, with nothing waiting for a person."""
    root = tmp_path_factory.mktemp("enforce")
    cases = replay_cases(root)
    write_replay_run(root, "a1", "p-a", set(), set(range(15)), set(range(8)))
    write_replay_run(root, "a2", "p-a", set(), set(range(15)), set(range(6)) | {8, 9})
    write_replay_run(root, "c1", "p-b", set(), set(range(15)), set(range(14)))
    return Scored(
        root=root, cases=cases, views=score_every_run(root, cases, root / "views")
    )


def pinned(cases: Path, **changed: object) -> dict[str, object]:
    """An enforce configuration that pins the formal view, these cases, held_out, evidence-v2, and no decisions or groups."""
    return {
        **ENFORCE_CONFIRMED,
        **SYNTHETIC_THRESHOLDS,
        "required_cases_sha256": dataset_fingerprint(load_cases(cases)),
        **changed,
    }


def gate(
    output: Path,
    runs: list[Path],
    config: dict[str, object] | str | None,
    *extra: str,
    cases: Path | None = None,
) -> int:
    """The gate command on these views outputs, the first two the current version, with this configuration and --cases."""
    arguments = ["gate"]
    for role, directory in zip(("baseline", "baseline", "candidate"), runs):
        arguments += [f"--{role}-run", str(directory)]
    if config is not None:
        config_file = output.parent / f"{output.name}-config.json"
        config_file.parent.mkdir(parents=True, exist_ok=True)
        config_file.write_text(
            config if isinstance(config, str) else json.dumps(config),
            encoding="utf-8",
        )
        arguments += ["--config", str(config_file)]
    else:
        pass
    if cases is not None:
        arguments += ["--cases", str(cases)]
    else:
        pass
    return main([*arguments, *extra, "--output-directory", str(output)])


def saved_gate(output: Path) -> dict[str, object]:
    return json.loads((output / "gate.json").read_text(encoding="utf-8"))


def recorded(directory: Path) -> dict[str, object]:
    views = json.loads((directory / "views.json").read_text(encoding="utf-8"))
    return views["run_configuration"]


def refrozen(
    source: Path,
    target: Path,
    change: Callable[[list[ReplayCase]], object] | None = None,
    manifest: bool = True,
) -> Path:
    """A copy of the cases, changed by change(cases) and frozen again under the source's version name, or left without a manifest."""
    cases = load_cases(source)
    if change is not None:
        change(cases)
    else:
        pass
    path = target / "replay_cases"
    write_cases(path, cases)
    if manifest:
        version = json.loads(manifest_path(source).read_text(encoding="utf-8"))
        freeze_dataset(path, version["version"], cases[0].review_cutoff_time)
    else:
        pass
    return path


def test_a_configuration_that_pins_what_views_recorded_binds(
    scored: Scored, tmp_path: Path
) -> None:
    """The control for every refusal below: enforce binds a pass when each pin names what the runs were scored with."""
    config = pinned(scored.cases)

    assert gate(tmp_path / "gate", scored.views, config, cases=scored.cases) == 0
    saved = saved_gate(tmp_path / "gate")
    cases = load_cases(scored.cases)
    assert (saved["verdict"], saved["binding"], saved["evaluation_view"]) == (
        "pass",
        True,
        "model_only",
    )
    assert saved["fingerprints"] == {
        "cases_sha256": dataset_fingerprint(cases),
        "labels_sha256": labels_fingerprint(cases),
        "match_decisions_sha256": None,
        "duplicate_groups_sha256": None,
    }
    assert {
        name: saved["config"][name]  # type: ignore[index]
        for name in (
            *SYNTHETIC_THRESHOLDS,
            "thresholds_confirmed_by",
            "thresholds_confirmed_on",
        )
    } == {
        **SYNTHETIC_THRESHOLDS,
        "thresholds_confirmed_by": "maintainer",
        "thresholds_confirmed_on": "2027-01-01",
    }


def other_note(cases: list[ReplayCase]) -> None:
    cases[3].labeled_defects[1].note = "The port in the launch command is wrong."


def other_pull_request(cases: list[ReplayCase]) -> None:
    cases[3].pull_request_number = 999


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        ("another dataset pinned", "not scored on the required cases and labels"),
        ("a label changed in the cases given", "not the cases given"),
        ("same ids, another pull request in the cases given", "not the cases given"),
        ("no cases given", "give the cases the runs were scored on (--cases)"),
        ("cases pin in capitals", "not scored on the required cases and labels"),
        ("cases pin shortened", "not scored on the required cases and labels"),
        ("cases pin with a prefix", "not scored on the required cases and labels"),
    ],
)
def test_enforce_refuses_cases_other_than_the_pinned_ones(
    scored: Scored,
    tmp_path: Path,
    change: str,
    refusal: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A binding verdict must rest on the cases and labels the configuration pins: the fingerprint is recomputed from the cases given and compared with every run, so the same case ids with other content, or a pin that is not a fingerprint, are refused before any verdict."""
    fingerprint = dataset_fingerprint(load_cases(scored.cases))
    changed = refrozen(scored.cases, tmp_path / "changed", other_note)
    moved = refrozen(scored.cases, tmp_path / "moved", other_pull_request)
    config, cases = pinned(scored.cases), scored.cases
    if change == "another dataset pinned":
        config["required_cases_sha256"] = dataset_fingerprint(load_cases(changed))
    elif change == "a label changed in the cases given":
        cases = changed
    elif change == "same ids, another pull request in the cases given":
        cases = moved
    elif change == "no cases given":
        cases = None  # type: ignore[assignment]
    elif change == "cases pin in capitals":
        config["required_cases_sha256"] = fingerprint.upper()
    elif change == "cases pin shortened":
        config["required_cases_sha256"] = fingerprint[:12]
    else:
        config["required_cases_sha256"] = f"sha256:{fingerprint}"
    capsys.readouterr()

    assert gate(tmp_path / "gate", scored.views, config, cases=cases) == 1
    assert refusal in capsys.readouterr().err
    assert not (tmp_path / "gate").exists()
    # Every case id is the same: only the content tells the datasets apart.
    assert [c.sample_id for c in load_cases(changed)] == [
        c.sample_id for c in load_cases(scored.cases)
    ]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("rule_id", "OTHER_RULE"),
        ("file_path", "docs/cookbook/other.md"),
        ("line_start", 4),
        ("line_end", 6),
        ("kind", "nit"),
        ("note", "The port in the launch command is wrong."),
    ],
)
def test_every_field_of_a_label_is_bound_by_the_dataset_fingerprint(
    field: str, value: object
) -> None:
    """The cases pin binds the ground truth: a change to any field of one label changes the dataset fingerprint and the labels fingerprint, also one to the note alone, which lines-v1 scoring never reads."""
    case = ReplayCase(
        sample_id="case-00",
        pull_request_number=200,
        base_commit_sha="a" * 40,
        head_commit_sha=HEAD,
        review_cutoff_time=datetime(2026, 12, 1, tzinfo=timezone.utc),
        labeled_defects=[PERFORMANCE_LABEL, PORT_LABEL],
    )
    changed = case.model_copy(
        update={
            "labeled_defects": [
                PERFORMANCE_LABEL,
                PORT_LABEL.model_copy(update={field: value}),
            ]
        }
    )

    assert dataset_fingerprint([changed]) != dataset_fingerprint([case])
    assert labels_fingerprint([changed]) != labels_fingerprint([case])


def test_runs_scored_on_changed_labels_bind_only_under_their_own_pin(
    scored: Scored, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A label whose note changed and was frozen again under the same version name keeps its id and the version name, so only the fingerprint tells the two ground truths apart: the pin of the earlier one refuses runs scored on it, with the new cases given or not, and only a pin of the new one binds."""
    changed = refrozen(scored.cases, tmp_path / "changed", other_note)
    runs = score_every_run(scored.root, changed, tmp_path / "views")
    before, after = recorded(scored.views[0])["dataset"], recorded(runs[0])["dataset"]
    assert before["version"] == after["version"]  # type: ignore[index]
    assert before["cases_sha256"] != after["cases_sha256"]  # type: ignore[index]
    assert before["labels_sha256"] != after["labels_sha256"]  # type: ignore[index]
    capsys.readouterr()

    assert gate(tmp_path / "old-pin", runs, pinned(scored.cases), cases=changed) == 1
    assert "not scored on the required cases and labels" in capsys.readouterr().err
    assert gate(tmp_path / "old-cases", runs, pinned(changed), cases=scored.cases) == 1
    assert "not the cases given" in capsys.readouterr().err
    # Under evidence-v2 the note is part of the match, so the new labels leave findings to a person.
    assert (
        gate(tmp_path / "new-pin", runs, pinned(changed), cases=changed)
        == NEEDS_HUMAN_EXIT_CODE
    )
    assert saved_gate(tmp_path / "new-pin")["binding"] is True


def saved_gate_of(scored: Scored, output: Path) -> dict[str, object]:
    """gate.json of the control: the shared runs under the configuration that pins them."""
    assert gate(output, scored.views, pinned(scored.cases), cases=scored.cases) == 0
    return saved_gate(output)


def test_reordering_the_labels_of_a_case_is_refused_never_bound(
    scored: Scored, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The dataset fingerprint follows the order of a case's labels while the labels fingerprint and every score do not, so the same ground truth in another order cannot bind under the earlier pin: the gate fails safe, and freezing and pinning the reordered cases is the remedy."""
    reordered = refrozen(
        scored.cases,
        tmp_path / "reordered",
        lambda cases: cases[3].labeled_defects.reverse(),
    )
    runs = score_every_run(scored.root, reordered, tmp_path / "views")
    before, after = recorded(scored.views[0])["dataset"], recorded(runs[0])["dataset"]
    assert before["labels_sha256"] == after["labels_sha256"]  # type: ignore[index]
    assert before["cases_sha256"] != after["cases_sha256"]  # type: ignore[index]
    capsys.readouterr()

    assert gate(tmp_path / "old-pin", runs, pinned(scored.cases), cases=reordered) == 1
    assert "not scored on the required cases and labels" in capsys.readouterr().err
    assert gate(tmp_path / "new-pin", runs, pinned(reordered), cases=reordered) == 0
    assert (
        saved_gate(tmp_path / "new-pin")["caught_defects"]
        == saved_gate_of(scored, tmp_path / "control")["caught_defects"]
    )


def test_a_binding_pass_needs_every_run_scored_on_a_frozen_version(
    scored: Scored, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The cases pin matches a copy of the frozen cases without its manifest, but such runs record no version: under enforce they never bind a pass, and a candidate scored on the copy while the current version was scored on the frozen cases is refused."""
    unversioned = refrozen(scored.cases, tmp_path / "copy", manifest=False)
    runs = score_every_run(scored.root, unversioned, tmp_path / "views")
    assert recorded(runs[0])["dataset"]["version"] == "unversioned"  # type: ignore[index]
    capsys.readouterr()

    assert (
        gate(tmp_path / "copy-gate", runs, pinned(scored.cases), cases=unversioned)
        == NEEDS_HUMAN_EXIT_CODE
    )
    saved = saved_gate(tmp_path / "copy-gate")
    assert (saved["verdict"], saved["binding"], saved["reasons"]) == (
        "needs_human",
        True,
        ["The cases are not a frozen version (unversioned)."],
    )
    mixed = [*scored.views[:2], runs[2]]
    assert (
        gate(tmp_path / "mixed", mixed, pinned(scored.cases), cases=scored.cases) == 1
    )
    assert "different versions of the same cases" in capsys.readouterr().err
    assert not (tmp_path / "mixed").exists()


def question(finding_id: str, decision: str) -> dict[str, object]:
    """One row of a decision file about the port finding of case-00."""
    return {
        "sample_id": "case-00",
        "head_commit_sha": HEAD,
        "finding_id": finding_id,
        "rule_id": "DOCS_MATCH_CODE",
        "file_path": GUIDE,
        "line_start": 5,
        "line_end": 5,
        "quote": "quoted text",
        "claim": "A claim.",
        "ambiguity": "lines_only",
        "labels": [],
        "decision": decision,
        "decided_by": "annotator-a" if decision else "",
    }


def group(status: str) -> dict[str, object]:
    return {
        "group_id": f"g-{status}",
        "sample_id": "case-01",
        "head_commit_sha": HEAD,
        "finding_ids": ["f-2", "f-3"],
        "status": status,
        "decided_by": "maintainer",
    }


@pytest.mark.parametrize(
    ("option", "content"),
    [
        ("--match-decisions", []),
        ("--match-decisions", [question("f-2", "")]),
        ("--duplicates", []),
        ("--duplicates", [group("candidate"), group("rejected")]),
    ],
    ids=[
        "decision file with no rows",
        "decision file nobody answered",
        "groups file with no groups",
        "groups nobody confirmed",
    ],
)
def test_an_empty_decisions_or_groups_input_binds_like_none_given(
    scored: Scored, tmp_path: Path, option: str, content: list[object]
) -> None:
    """A file that decides nothing or confirms no group changes no score, so runs scored with it record no fingerprint, exactly as runs scored without the file, and bind under the pin none."""
    given = tmp_path / "input.json"
    given.write_text(json.dumps(content), encoding="utf-8")
    runs = score_every_run(
        scored.root, scored.cases, tmp_path / "views", option, str(given)
    )
    for run, without in zip(runs, scored.views):
        assert recorded(run) == recorded(without)
    mixed = [*scored.views[:2], runs[2]]

    for name, compared in (("with-file", runs), ("mixed", mixed)):
        assert (
            gate(tmp_path / name, compared, pinned(scored.cases), cases=scored.cases)
            == 0
        )
        assert (
            saved_gate(tmp_path / name)["fingerprints"]
            == saved_gate_of(scored, tmp_path / f"control-{name}")["fingerprints"]
        )


@pytest.mark.parametrize(
    ("option", "content", "pin"),
    [
        ("--match-decisions", [question("f-2", "port")], "match_decisions"),
        ("--duplicates", [group("confirmed")], "duplicate_groups"),
    ],
    ids=["match decisions", "confirmed duplicate groups"],
)
def test_decisions_or_groups_given_to_every_run_bind_only_under_their_fingerprint(
    scored: Scored,
    tmp_path: Path,
    option: str,
    content: list[object],
    pin: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The decisions and groups pins name the fingerprint views records for the files given: none refuses runs scored with a file that decides something, their own fingerprint binds, and any other is refused."""
    given = tmp_path / "input.json"
    given.write_text(json.dumps(content), encoding="utf-8")
    runs = score_every_run(
        scored.root, scored.cases, tmp_path / "views", option, str(given)
    )
    fingerprint = recorded(runs[0])[f"{pin}_sha256"]
    assert isinstance(fingerprint, str) and len(fingerprint) == 64
    assert {recorded(run)[f"{pin}_sha256"] for run in runs} == {fingerprint}
    capsys.readouterr()

    assert gate(tmp_path / "none", runs, pinned(scored.cases), cases=scored.cases) == 1
    assert (
        f"the gate requires the {pin.replace('_', ' ')} none" in capsys.readouterr().err
    )
    own = pinned(scored.cases, **{f"required_{pin}_sha256": fingerprint})
    assert gate(tmp_path / "own", runs, own, cases=scored.cases) == 0
    saved = saved_gate(tmp_path / "own")
    assert (saved["verdict"], saved["binding"]) == ("pass", True)
    assert saved["fingerprints"][f"{pin}_sha256"] == fingerprint  # type: ignore[index]
    other = pinned(scored.cases, **{f"required_{pin}_sha256": "c" * 64})
    assert gate(tmp_path / "other", runs, other, cases=scored.cases) == 1
    # Runs scored without the file are refused under its fingerprint.
    assert gate(tmp_path / "absent", scored.views, own, cases=scored.cases) == 1
    assert not any((tmp_path / name).exists() for name in ("none", "other", "absent"))


def run_with(scored: Scored, root: Path, name: str, **changed: object) -> Path:
    """A copy of the saved run name whose baseline.json records other reviewer settings."""
    shutil.copytree(scored.root / name, root / name)
    baseline = json.loads((root / name / "baseline.json").read_text(encoding="utf-8"))
    (root / name / "baseline.json").write_text(
        json.dumps({**baseline, **changed}), encoding="utf-8"
    )
    return root


VARIED = {
    "prompt_versions": ["p-other"],
    "policy_versions": ["2027-01-01.1"],
    "model_config_sha256": "other-model",
    "reviewer_commit_sha": "other-commit",
}


def test_what_an_experiment_varies_need_not_match_between_the_two_sides(
    scored: Scored, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The prompt version covers the prompt, the memory and the tools; with the policy, the model settings and the reviewer commit they are what an experiment changes, so a candidate that differs in all of them still binds, while the runs of the current version must repeat one another in prompt, policy and model."""
    root = run_with(scored, tmp_path, "c1", **VARIED)
    candidate = views_into(root, scored.cases, "c1", tmp_path / "views" / "c1")
    assert {name: recorded(candidate)[name] for name in VARIED} == VARIED
    capsys.readouterr()

    runs = [*scored.views[:2], candidate]
    assert (
        gate(tmp_path / "varied", runs, pinned(scored.cases), cases=scored.cases) == 0
    )
    assert saved_gate(tmp_path / "varied")["binding"] is True
    # The settings that make two runs repeats of one version: prompt, policy and model.
    for name in ("prompt_versions", "policy_versions", "model_config_sha256"):
        run_with(scored, tmp_path / name, "a2", **{name: VARIED[name]})
        other = views_into(
            tmp_path / name, scored.cases, "a2", tmp_path / name / "views"
        )
        compared = [scored.views[0], other, scored.views[2]]
        assert (
            gate(
                tmp_path / name / "gate",
                compared,
                pinned(scored.cases),
                cases=scored.cases,
            )
            == 1
        )
        assert "the baseline runs are not repeats" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("record", "value", "refusal"),
    [
        ("labels_sha256", "f" * 64, "scored on different labels"),
        ("version", "synthetic-2", "different versions of the same cases"),
        ("matching", "evidence-v2: another rule", "different matching rules"),
    ],
)
def test_enforce_refuses_runs_whose_records_disagree(
    scored: Scored,
    tmp_path: Path,
    record: str,
    value: str,
    refusal: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The checks that the runs share their inputs hold in every mode: under enforce a candidate whose record names other labels, another version of the same cases or another matching rule is refused before any verdict, though every pin still matches."""
    candidate = tmp_path / "c1"
    shutil.copytree(scored.views[2], candidate)
    views = json.loads((candidate / "views.json").read_text(encoding="utf-8"))
    if record == "matching":
        views["run_configuration"]["matching"] = value
    else:
        views["run_configuration"]["dataset"][record] = value
    (candidate / "views.json").write_text(json.dumps(views), encoding="utf-8")
    capsys.readouterr()

    runs = [*scored.views[:2], candidate]
    assert gate(tmp_path / "gate", runs, pinned(scored.cases), cases=scored.cases) == 1
    assert refusal in capsys.readouterr().err
    assert not (tmp_path / "gate").exists()


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "{",
        "[]",
        '{"schema_version": "eval-gate-config/2"}',
        '{"mode": "binding"}',
    ],
    ids=[
        "missing file",
        "empty file",
        "not JSON",
        "a list",
        "another schema",
        "another mode",
    ],
)
def test_a_configuration_file_that_is_not_a_configuration_is_refused(
    scored: Scored, tmp_path: Path, text: str | None
) -> None:
    """A configuration the gate cannot read must stop it, never leave it to run as a dry run without the settings the file was meant to give."""
    config = tmp_path / "config.json"
    if text is not None:
        config.write_text(text, encoding="utf-8")
    else:
        pass
    arguments = ["gate", "--cases", str(scored.cases), "--config", str(config)]
    for role, directory in zip(("baseline", "baseline", "candidate"), scored.views):
        arguments += [f"--{role}-run", str(directory)]

    assert main([*arguments, "--output-directory", str(tmp_path / "gate")]) == 1
    assert not (tmp_path / "gate").exists()


def gate_with_config_text(scored: Scored, tmp_path: Path, text: str) -> int:
    """The gate command on the shared runs with a configuration file of exactly this text."""
    config = tmp_path / "config.json"
    config.write_text(text, encoding="utf-8")
    arguments = ["gate", "--cases", str(scored.cases), "--config", str(config)]
    for role, directory in zip(("baseline", "baseline", "candidate"), scored.views):
        arguments += [f"--{role}-run", str(directory)]
    return main([*arguments, "--output-directory", str(tmp_path / "gate")])


@pytest.mark.parametrize("value", ["true", "false", '"0.5"', '"1"'])
@pytest.mark.parametrize("setting", [*SYNTHETIC_THRESHOLDS, "noise_multiplier"])
@pytest.mark.parametrize("mode", ["dry_run", "enforce"])
def test_a_number_given_as_true_false_or_text_is_refused(
    scored: Scored,
    tmp_path: Path,
    mode: str,
    setting: str,
    value: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A threshold written as true, false or a quoted number was read as 1, 0 or that number, so a typo in a hand-written file set a limit nobody chose; every number of the configuration must be a JSON number."""
    settings = {**pinned(scored.cases), "mode": mode}
    settings.pop(setting, None)
    text = json.dumps(settings)[:-1] + f', "{setting}": {value}}}'
    capsys.readouterr()

    with pytest.raises(ValidationError, match=setting):
        GateConfig.model_validate_json(text)
    assert gate_with_config_text(scored, tmp_path, text) == 1
    assert setting in capsys.readouterr().err
    assert not (tmp_path / "gate").exists()


@pytest.mark.parametrize(
    "value",
    [
        "TBD",
        "2026-13-45",
        "2027-02-30",
        "01-01-2027",
        "2027/01/01",
        "20270101",
        "2027-01-01T10:00:00",
        " 2027-01-01",
    ],
)
@pytest.mark.parametrize("mode", ["dry_run", "enforce"])
def test_the_date_the_thresholds_were_confirmed_on_is_a_calendar_date(
    scored: Scored, tmp_path: Path, mode: str, value: str
) -> None:
    """thresholds_confirmed_on took any text, so a placeholder or an impossible date counted as a confirmation that let enforce bind."""
    settings = {**pinned(scored.cases), "mode": mode, "thresholds_confirmed_on": value}

    with pytest.raises(ValidationError, match="thresholds_confirmed_on"):
        GateConfig.model_validate(settings)
    assert gate_with_config_text(scored, tmp_path, json.dumps(settings)) == 1
    assert not (tmp_path / "gate").exists()


@pytest.mark.parametrize("value", ["?", "-", "...", "?? ", "—"])
@pytest.mark.parametrize("mode", ["dry_run", "enforce"])
def test_who_confirmed_the_thresholds_is_a_name(
    scored: Scored, tmp_path: Path, mode: str, value: str
) -> None:
    """thresholds_confirmed_by took any text that was not blank, so a question mark counted as the name of whoever confirmed the thresholds."""
    settings = {**pinned(scored.cases), "mode": mode, "thresholds_confirmed_by": value}

    with pytest.raises(ValidationError, match="thresholds_confirmed_by"):
        GateConfig.model_validate(settings)
    assert gate_with_config_text(scored, tmp_path, json.dumps(settings)) == 1
    assert not (tmp_path / "gate").exists()


@pytest.mark.parametrize(
    ("name", "date"),
    [
        ("maintainer", "2027-01-01"),
        ("A. Lee", "2024-02-29"),
        ("李华", "2027-12-31"),
        ("team-2", "2027-01-01"),
    ],
)
def test_a_confirmation_with_a_name_and_a_calendar_date_binds(
    scored: Scored, tmp_path: Path, name: str, date: str
) -> None:
    """The control for the two refusals above: any name with a letter or a digit, in any script, and any real date written as year-month-day are accepted."""
    settings = pinned(
        scored.cases, thresholds_confirmed_by=name, thresholds_confirmed_on=date
    )

    assert gate_with_config_text(scored, tmp_path, json.dumps(settings)) == 0
    saved = saved_gate(tmp_path / "gate")
    assert (saved["binding"], saved["config"]["thresholds_confirmed_on"]) == (  # type: ignore[index]
        True,
        date,
    )


@pytest.mark.parametrize(
    ("repeated", "later"),
    [
        ("mode", '"dry_run"'),
        ("minimum_recall_gain", "0"),
        ("required_cases_sha256", '"' + "f" * 64 + '"'),
    ],
)
def test_a_configuration_file_that_gives_a_setting_twice_is_refused(
    scored: Scored,
    tmp_path: Path,
    repeated: str,
    later: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A setting given twice in a configuration file kept only its last value, so a second mode of dry_run silently cancelled enforce and a second threshold replaced the one that was confirmed."""
    text = json.dumps(pinned(scored.cases))[:-1] + f', "{repeated}": {later}}}'
    capsys.readouterr()

    assert gate_with_config_text(scored, tmp_path, text) == 1
    assert f"{repeated} more than once" in capsys.readouterr().err
    assert not (tmp_path / "gate").exists()


def test_a_setting_given_twice_inside_a_value_is_refused_too(
    scored: Scored, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Keys are checked at every level of the file, before any setting is read."""
    text = (
        json.dumps(pinned(scored.cases))[:-1] + ', "required_view": {"a": 1, "a": 2}}'
    )
    capsys.readouterr()

    assert gate_with_config_text(scored, tmp_path, text) == 1
    assert "a more than once" in capsys.readouterr().err
