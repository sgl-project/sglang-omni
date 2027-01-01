# SPDX-License-Identifier: Apache-2.0
"""Regression tests for CLI examples in Markdown shell blocks."""

from pathlib import Path

import pytest

from scripts.check_doc_cli_flags import main


def test_removed_cli_option_caught_in_unchanged_docs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "sglang_omni"
    commands = package / "cli"
    commands.mkdir(parents=True)
    (commands / "__init__.py").write_text(
        """def load_subcommand(name: str):
    if name == "serve":
        subcommands.command(name, context_settings={
            "allow_extra_args": True, "ignore_unknown_options": True,
        })(import_string("sglang_omni.cli.server.start"))
""",
        encoding="utf-8",
    )
    models = package / "models"
    models.mkdir()
    (models / "example.py").write_text(
        "class Example(BaseConfig):\n    max_sessions: int\n"
        "class BaseConfig(PipelineConfig):\n    version: ClassVar[int]\n",
        encoding="utf-8",
    )
    document = tmp_path / "docs/guide.md"
    document.parent.mkdir()
    document.write_text(
        "~~~bash\nsgl-omni serve --max-sessions 4 \\\n  --legacy-mode\n~~~\n",
        encoding="utf-8",
    )
    (tmp_path / "docs/._guide.md").write_bytes(b"\x00\x05\x16\x07\xff")
    server = commands / "server.py"
    server.write_text(
        'def start(mode: bool = typer.Option(False, "--legacy-mode")): ...',
        encoding="utf-8",
    )
    assert main([], repository_root=tmp_path) == 0
    server.write_text("def start(): ...", encoding="utf-8")
    assert main([], repository_root=tmp_path) == 1
    assert capsys.readouterr().err.splitlines() == [
        "docs/guide.md:3: [unknown-cli-flag] unknown flag '--legacy-mode' for sgl-omni serve"
    ]


def test_valid_commands_and_ignored_contexts(tmp_path: Path) -> None:
    document = tmp_path / "guide.md"
    document.write_text(
        r"""Run `sgl-omni serve --prose`.
```text
sgl-omni serve --not-shell
```
```bash
# sgl-omni serve --comment
printf '%s' sgl-omni serve --not-a-command
./target/release/sgl-omni-router --config example.toml
CUDA_VISIBLE_DEVICES=0 sgl-omni serve \
  --model-path example --port=8000 --mps auto --weight-share on \
  --thinker.engine.mem_fraction_static 0.6 --thinker.env.MY-FLAG 1 \
  --services.tts.env.CUDA_VISIBLE_DEVICES 0 --duplex.language zh --enable_realtime
.venv/bin/sgl-omni serve --skip-server-warmup > server.log 2>&1
env -u PRELOAD OMP_NUM_THREADS=1 taskset -c "$CPUS" python3.12 -u -m sglang_omni.cli serve --config example.yaml -h
sgl-omni check-gpu --json --strict && sgl-omni --help
sgl-omni config view --model-path example
sgl-omni config export --model-path example --output-path out.yaml
sgl-omni config resolve --model-path example --thinker.tp_size 4 --show diff
sgl-omni config explain stages.thinker.tp_size --model-path example
sgl-omni serve --model-name -custom-name --<placeholder> ...
sgl-omni serve --port 8000 -- --passthrough
```
""",
        encoding="utf-8",
    )
    assert main([str(document)]) == 0


def test_unknown_commands_and_flags_report_physical_lines(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    document = tmp_path / "guide.md"
    document.write_text(
        r"""# Examples
```console
$ env -u TASK_QUEUE_ENABLE sgl-omni serve \
    --port --prott 8000 \
    --model-ptha=$MODEL \
    --weight-shrae on
setsid bash -c 'exec "$@"' _ python3.12 -u -m sglang_omni.cli launch
sgl-omni config \
    dump --model-path example
```
""",
        encoding="utf-8",
    )
    assert main([str(document)]) == 1
    diagnostics = capsys.readouterr().err.splitlines()
    assert len(diagnostics) == 5
    assert diagnostics[0].startswith(f"{document}:4: [unknown-cli-flag]")
    assert "--prott" in diagnostics[0] and "--port" in diagnostics[0]
    assert diagnostics[1].startswith(f"{document}:5: [unknown-cli-flag]")
    assert "--model-ptha" in diagnostics[1]
    assert diagnostics[2].startswith(f"{document}:6: [unknown-cli-flag]")
    assert "--weight-shrae" in diagnostics[2] and "--weight-share" in diagnostics[2]
    assert diagnostics[3].startswith(f"{document}:7: [unknown-cli-subcommand]")
    assert "launch" in diagnostics[3]
    assert diagnostics[4].startswith(f"{document}:9: [unknown-cli-subcommand]")
    assert "dump" in diagnostics[4] and "config" in diagnostics[4]


@pytest.mark.parametrize(
    "command",
    [
        "check-gpu --mps on",
        "config view --model-path foo --thinker.tp_size 2",
        "config explain --path foo",
        "serve --port -x",
        "serve --stages.thinker.tp_size 2",
        "serve --thinker.facotry.tp_size 2",
        "serve --thinker.tp-size 2",
        "serve --thinker.gpu.foo 1",
        "serve --thinker.env.MY-FLAG.sub 1",
        "serve --duplex.nonexistent_field 1",
        "serve --thinker.next other",
        "serve --entry-stage thinker",
        "serve --config-cls custom",
        "serve --services.tts.base_url http://x",
        "serve --session_nodes.thinker.inputs.audio.source x",
    ],
)
def test_unsupported_overrides_and_positional_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    document = tmp_path / "example.md"
    document.write_text(f"```sh\nsgl-omni {command}\n```\n", encoding="utf-8")
    assert main([str(document)]) == 1
    assert capsys.readouterr().err.startswith(f"{document}:2: [unknown-cli-flag]")


def test_real_docs_have_no_cli_flag_violations() -> None:
    assert main([]) == 0
