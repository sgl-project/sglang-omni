#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Check documented sgl-omni commands without importing Typer or model dependencies."""

from __future__ import annotations

import argparse
import ast
import difflib
import re
import shlex
import sys
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FENCE_PATTERN = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
SHELL_LANGUAGES = frozenset({"bash", "sh", "shell", "zsh", "console"})


class ShellWord(NamedTuple):
    text: str
    line_number: int


@dataclass(kw_only=True)
class Command:
    flags: set[str] = field(default_factory=lambda: {"--help"})
    valued_flags: set[str] = field(default_factory=set)
    subcommands: dict[str, Command] = field(default_factory=dict)
    allows_overrides: bool = False


def configuration_fields(package: Path) -> tuple[set[str], set[str]]:
    """Collect inherited fields independently of the order of source files."""
    classes = [
        node
        for directory in (package / "config", package / "models")
        for path in directory.rglob("*.py")
        if "class " in (source := path.read_text(encoding="utf-8"))
        and "Config" in source
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef)
    ]

    def fields(base_name: str) -> set[str]:
        names = {base_name}
        while True:
            subclasses = {
                node.name
                for node in classes
                if any(ast.unparse(base).split(".")[-1] in names for base in node.bases)
            }
            if subclasses <= names:
                break
            else:
                names.update(subclasses)
        return {
            statement.target.id
            for node in classes
            if node.name in names
            for statement in node.body
            if isinstance(statement, ast.AnnAssign)
            and isinstance(statement.target, ast.Name)
            and not statement.target.id.startswith("_")
            and "ClassVar" not in ast.unparse(statement.annotation)
        }

    return fields("PipelineConfig"), fields("StageConfig")


def command_options(function: ast.FunctionDef, registration: ast.Call) -> Command:
    keywords = {keyword.arg: keyword.value for keyword in registration.keywords}
    settings = ast.literal_eval(keywords.get("context_settings", "{}"))
    command = Command(
        flags=set(settings.get("help_option_names", ["--help"])),
        allows_overrides=bool(
            settings.get("allow_extra_args") and settings.get("ignore_unknown_options")
        ),
    )
    parameters = function.args
    defaults = dict(zip(reversed(parameters.args), reversed(parameters.defaults)))
    defaults.update(zip(parameters.kwonlyargs, parameters.kw_defaults))
    for parameter in parameters.args + parameters.kwonlyargs:
        annotation = ast.unparse(parameter.annotation) if parameter.annotation else ""
        marker = next(
            (node for node in ast.walk(parameter) if isinstance(node, ast.Call)),
            defaults.get(parameter),
        )
        if marker is None or annotation in {"Context", "typer.Context"}:
            continue
        elif isinstance(marker, ast.Call) and ast.unparse(marker.func).endswith(
            "Argument"
        ):
            continue
        else:
            declarations = marker.args if isinstance(marker, ast.Call) else []
        is_boolean = annotation == "bool" or annotation.startswith("Annotated[bool,")
        name = parameter.arg.replace("_", "-")
        flags = {
            flag.strip()
            for argument in declarations
            if isinstance(argument, ast.Constant) and isinstance(argument.value, str)
            for flag in argument.value.split("/")
            if flag.strip().startswith("-")
        } or ({f"--{name}", f"--no-{name}"} if is_boolean else {f"--{name}"})
        command.flags.update(flags)
        if not is_boolean:
            command.valued_flags.update(flags)
        else:
            pass
    return command


def load_commands(package: Path) -> Command:
    """Follow lazy command registrations and the decorators on each Typer group."""
    root = Command(flags={"--help", "--install-completion", "--show-completion"})
    tree = ast.parse((package / "cli/__init__.py").read_text(encoding="utf-8"))
    imports = {
        alias.asname or alias.name: f"{node.module}.{alias.name}"
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    branch_names: dict[ast.stmt, str] = {}
    for statement in ast.walk(tree):
        match statement:
            case ast.If(
                test=ast.Compare(
                    ops=[ast.Eq()], comparators=[ast.Constant(value=str(name))]
                )
            ):
                branch_names.update(dict.fromkeys(statement.body, name))
                continue
            case ast.Expr(value=ast.Call() as call):
                pass
            case _:
                continue
        match call.func:
            case ast.Call(func=ast.Attribute(attr="command")):
                registration = call.func
            case ast.Attribute(attr="add_typer"):
                registration = call
            case _:
                continue
        match call.args[0]:
            case ast.Call(func=ast.Name(id="import_string"), args=[target]):
                reference = ast.literal_eval(target)
            case ast.Name(id=alias):
                reference = imports[alias]
            case _:
                raise ValueError(f"Unsupported CLI registration: {ast.unparse(call)}")
        module, symbol = reference.rsplit(".", 1)
        path = package.parent.joinpath(*module.split("."))
        path = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        functions = {
            node.name: node
            for node in ast.parse(path.read_text(encoding="utf-8")).body
            if isinstance(node, ast.FunctionDef)
        }
        name = command_name(registration, branch_names.get(statement, symbol))
        if registration is not call:
            root.subcommands[name] = command_options(functions[symbol], registration)
        else:
            group = root.subcommands[name] = Command()
            for function in functions.values():
                for decorator in function.decorator_list:
                    if (
                        isinstance(decorator, ast.Call)
                        and ast.unparse(decorator.func) == f"{symbol}.command"
                    ):
                        child = command_name(decorator, function.name)
                        group.subcommands[child] = command_options(function, decorator)
                    else:
                        pass
    return root


def command_name(registration: ast.Call, fallback: str) -> str:
    keywords = {keyword.arg: keyword.value for keyword in registration.keywords}
    name = keywords.get("name") or next(iter(registration.args), None)
    if isinstance(name, ast.Constant) and isinstance(name.value, str):
        return name.value
    else:
        return fallback.replace("_", "-")


def shell_commands(source: str) -> Iterator[list[ShellWord]]:
    marker = ""
    is_shell = False
    words: list[ShellWord] = []
    for line_number, line in enumerate(source.splitlines(), 1):
        fence = FENCE_PATTERN.match(line)
        if not marker and fence:
            marker, language = fence.groups()
            is_shell = language.strip().lower().partition(" ")[0] in SHELL_LANGUAGES
        elif marker and fence and fence[1].startswith(marker) and not fence[2].strip():
            marker = ""
            is_shell = False
            yield words
            words = []
        elif is_shell:
            line = line.rstrip()
            continued = line.endswith("\\") and not line.endswith("\\\\")
            lexer = shlex.shlex(
                line[:-1] if continued else line, posix=True, punctuation_chars=";&|>"
            )
            lexer.whitespace_split = True
            try:
                for word in lexer:
                    if word in {";", "&&", "||", "|", "&"}:
                        yield words
                        words = []
                    else:
                        words.append(ShellWord(word, line_number))
            except ValueError:
                continued = False
            if not continued:
                yield words
                words = []
            else:
                pass
        else:
            pass
    yield words


def cli_arguments(words: list[ShellWord]) -> list[ShellWord]:
    tokens = [word for word, line_number in words]
    index = 0
    while index < len(tokens):
        word = tokens[index]
        executable = Path(word).name
        index += 1
        if executable == "sgl-omni":
            return words[index:]
        elif re.fullmatch(r"python(?:3(?:\.\d+)?)?", executable):
            while index < len(tokens) and tokens[index] in {"-u", "-B", "-O"}:
                index += 1
            return (
                words[index + 2 :]
                if tokens[index : index + 2] == ["-m", "sglang_omni.cli"]
                else []
            )
        elif word in {"$", "exec", "nohup", "time", "sudo"} or re.match(r"\w+=", word):
            continue
        elif word == "env":
            while tokens[index : index + 1] == ["-u"]:
                index += 2
        elif word == "timeout" or (
            word == "uv" and tokens[index : index + 1] == ["run"]
        ):
            index += 1
        elif word == "taskset" and tokens[index : index + 1] == ["-c"]:
            index += 2
        elif word == "setsid":
            while index < len(tokens) and not re.fullmatch(
                r"sgl-omni|python(?:3(?:\.\d+)?)?", Path(tokens[index]).name
            ):
                index += 1
        else:
            break
    return []


def check_source(
    source: str, root: Command, pipeline_fields: set[str], stage_fields: set[str]
) -> Iterator[str]:
    for words in shell_commands(source):
        command = root
        label = "sgl-omni"
        expects_value = False
        for word, line_number in cli_arguments(words):
            flag = word.partition("=")[0]
            if word == "--":
                break
            elif expects_value and not re.match(r"--|^-[a-zA-Z]$", word):
                expects_value = False
                continue
            elif re.search(r"[<>{}\[\]$*]|\.\.\.", flag):
                if command.subcommands:
                    break
                else:
                    continue
            elif not flag.startswith("-") and command.subcommands:
                if word not in command.subcommands:
                    yield f"{line_number}: [unknown-cli-subcommand] unknown subcommand {word!r} for {label}"
                    break
                else:
                    command = command.subcommands[word]
                    label += f" {word}"
                    continue
            elif not re.match(r"^--?[a-zA-Z_]", flag):
                continue
            else:
                expects_value = flag in command.valued_flags and "=" not in word
            first, *remaining = flag.removeprefix("--").replace("-", "_").split(".")
            if flag in command.flags:
                continue
            elif (
                command.allows_overrides
                and flag.startswith("--")
                and first != "stages"
                and all(remaining)
                and (
                    first in pipeline_fields
                    or (remaining and remaining[0] in stage_fields)
                )
            ):
                expects_value = "=" not in word
            else:
                candidates = (
                    command.flags
                    | {f"--{name.replace('_', '-')}" for name in pipeline_fields}
                    if command.allows_overrides
                    else command.flags
                )
                matches = difflib.get_close_matches(flag, sorted(candidates), n=1)
                suggestion = f" (did you mean {matches[0]}?)" if matches else ""
                yield f"{line_number}: [unknown-cli-flag] unknown flag {flag!r} for {label}{suggestion}"


def main(
    argv: list[str] | None = None, *, repository_root: Path = REPOSITORY_ROOT
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Markdown files in docs/")
    paths = parser.parse_args(argv).paths or [
        path
        for path in sorted((repository_root / "docs").rglob("*.md"))
        if not path.name.startswith("._")
    ]
    package = repository_root / "sglang_omni"
    root = load_commands(package)
    pipeline_fields, stage_fields = configuration_fields(package)
    failed = False
    for path in paths:
        source = path.read_text(encoding="utf-8")
        display = (
            path.relative_to(repository_root)
            if path.is_relative_to(repository_root)
            else path
        )
        for violation in check_source(source, root, pipeline_fields, stage_fields):
            print(f"{display}:{violation}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
