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
from collections.abc import Iterator, Sequence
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


@dataclass(kw_only=True)
class ModelSchema:
    fields: dict[str, list[ast.expr]] = field(default_factory=dict)
    allows_extra: bool = False


@dataclass(kw_only=True)
class ConfigSchema:
    models: dict[str, ModelSchema]
    internal_patterns: tuple[tuple[str, ...], ...]


def load_internal_patterns(path_module: Path) -> tuple[tuple[str, ...], ...]:
    """Read PathVisibility.INTERNAL patterns from sglang_omni/config/path.py."""
    if not path_module.is_file():
        return ()
    else:
        pass
    tree = ast.parse(path_module.read_text(encoding="utf-8"))
    patterns: list[tuple[str, ...]] = []
    for node in tree.body:
        match node:
            case ast.AnnAssign(target=ast.Name(id="_VISIBILITY_RULES"), value=value):
                pass
            case ast.Assign(targets=[ast.Name(id="_VISIBILITY_RULES")], value=value):
                pass
            case _:
                continue
        if isinstance(value, (ast.Tuple, ast.List)):
            for element in value.elts:
                if (
                    isinstance(element, ast.Tuple)
                    and len(element.elts) >= 2
                    and isinstance(element.elts[0], ast.Constant)
                    and isinstance(element.elts[0].value, str)
                    and "INTERNAL" in ast.unparse(element.elts[1])
                ):
                    patterns.append(tuple(element.elts[0].value.split(".")))
                else:
                    pass
        else:
            pass
    return tuple(patterns)


def load_config_schema(package: Path) -> ConfigSchema:
    """Collect config model field schemas and internal visibility rules via AST."""
    class_nodes: dict[str, list[ast.ClassDef]] = {}
    for directory in (package / "config", package / "models"):
        if not directory.is_dir():
            continue
        else:
            pass
        for path in sorted(directory.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            if "class " not in source or not any(
                token in source for token in ("BaseModel", "Config", "Args", "Options")
            ):
                continue
            else:
                pass
            for node in ast.parse(source).body:
                if isinstance(node, ast.ClassDef):
                    class_nodes.setdefault(node.name, []).append(node)
                else:
                    pass

    bases_by_name: dict[str, set[str]] = {}
    direct_fields: dict[str, dict[str, list[ast.expr]]] = {}
    direct_extra: dict[str, bool] = {}
    for name, nodes in class_nodes.items():
        bases: set[str] = set()
        fields: dict[str, list[ast.expr]] = {}
        allows_extra = False
        for node in nodes:
            bases.update(ast.unparse(base).split(".")[-1] for base in node.bases)
            for statement in node.body:
                if (
                    isinstance(statement, ast.AnnAssign)
                    and isinstance(statement.target, ast.Name)
                    and not statement.target.id.startswith("_")
                    and "ClassVar" not in ast.unparse(statement.annotation)
                ):
                    fields.setdefault(statement.target.id, []).append(
                        statement.annotation
                    )
                elif isinstance(statement, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == "model_config"
                    for target in statement.targets
                ):
                    rendered = ast.unparse(statement.value)
                    allows_extra = (
                        allows_extra
                        or 'extra="allow"' in rendered
                        or "extra='allow'" in rendered
                    )
                else:
                    pass
        bases_by_name[name] = bases
        direct_fields[name] = fields
        direct_extra[name] = allows_extra

    def expand_family(root_name: str) -> set[str]:
        ancestors = {root_name}
        while True:
            parents = {
                base
                for name in ancestors
                for base in bases_by_name.get(name, set())
                if base in class_nodes
            }
            if parents <= ancestors:
                break
            else:
                ancestors.update(parents)
        descendants = {root_name}
        while True:
            children = {
                candidate
                for candidate, bases in bases_by_name.items()
                if bases & descendants
            }
            if children <= descendants:
                break
            else:
                descendants.update(children)
        return ancestors | descendants

    models: dict[str, ModelSchema] = {}
    for name in set(class_nodes) | {"PipelineConfig", "StageConfig"}:
        family = expand_family(name)
        merged_fields: dict[str, list[ast.expr]] = {}
        for member in family:
            for field_name, annotations in direct_fields.get(member, {}).items():
                merged_fields.setdefault(field_name, []).extend(annotations)
        if merged_fields or any(direct_extra.get(member, False) for member in family):
            models[name] = ModelSchema(
                fields=merged_fields,
                allows_extra=any(direct_extra.get(member, False) for member in family),
            )
        else:
            pass
    return ConfigSchema(
        models=models,
        internal_patterns=load_internal_patterns(package / "config/path.py"),
    )


def annotation_alternatives(annotation: ast.expr) -> list[ast.expr]:
    """Unwrap Annotated, Optional, and Union types into non-None AST nodes."""
    if isinstance(annotation, ast.BinOp) and isinstance(annotation.op, ast.BitOr):
        return annotation_alternatives(annotation.left) + annotation_alternatives(
            annotation.right
        )
    elif isinstance(annotation, ast.Constant) and annotation.value is None:
        return []
    elif isinstance(annotation, ast.Name) and annotation.id == "None":
        return []
    elif isinstance(annotation, ast.Subscript):
        origin = ast.unparse(annotation.value).split(".")[-1]
        elements = (
            list(annotation.slice.elts)
            if isinstance(annotation.slice, ast.Tuple)
            else [annotation.slice]
        )
        if origin == "Annotated" and elements:
            return annotation_alternatives(elements[0])
        elif origin in {"Optional", "Union"}:
            return [
                member
                for element in elements
                for member in annotation_alternatives(element)
            ]
        else:
            return [annotation]
    else:
        return [annotation]


def can_descend(
    annotation: ast.expr, parts: Sequence[str], models: dict[str, ModelSchema]
) -> bool:
    """Return whether every remaining dotted segment resolves against annotation."""
    if not parts:
        return True
    else:
        pass
    for member in annotation_alternatives(annotation):
        if isinstance(member, ast.Constant) and isinstance(member.value, str):
            try:
                member = ast.parse(member.value, mode="eval").body
            except SyntaxError:
                continue
        else:
            pass
        if isinstance(member, (ast.Name, ast.Attribute)):
            type_name = ast.unparse(member).split(".")[-1]
            if type_name in {"Any", "object", "dict", "Mapping"}:
                return True
            elif type_name in models:
                model = models[type_name]
                if parts[0] in model.fields and any(
                    can_descend(field_annotation, parts[1:], models)
                    for field_annotation in model.fields[parts[0]]
                ):
                    return True
                elif parts[0] not in model.fields and model.allows_extra:
                    return True
                else:
                    pass
            else:
                pass
        elif isinstance(member, ast.Subscript):
            origin = ast.unparse(member.value).split(".")[-1]
            arguments = (
                list(member.slice.elts)
                if isinstance(member.slice, ast.Tuple)
                else [member.slice]
            )
            if (
                origin in {"dict", "Mapping", "MutableMapping"}
                and len(arguments) == 2
                and can_descend(arguments[1], parts[1:], models)
            ):
                return True
            elif (
                origin in {"list", "Sequence", "tuple"}
                and arguments
                and not parts[0].isdigit()
                and any(
                    ast.unparse(candidate).split(".")[-1] in models
                    for candidate in annotation_alternatives(arguments[0])
                )
                and can_descend(arguments[0], parts[1:], models)
            ):
                return True
            else:
                pass
        else:
            pass
    return False


def matches_pattern(pattern: tuple[str, ...], parts: tuple[str, ...]) -> bool:
    """Match a visibility pattern (* = one segment, ** = zero or more segments)."""
    if not pattern:
        return not parts
    elif pattern[0] == "**":
        return matches_pattern(pattern[1:], parts) or (
            bool(parts) and matches_pattern(pattern, parts[1:])
        )
    elif not parts:
        return False
    elif pattern[0] in {"*", parts[0]}:
        return matches_pattern(pattern[1:], parts[1:])
    else:
        return False


def is_internal_path(
    canonical_parts: tuple[str, ...], patterns: tuple[tuple[str, ...], ...]
) -> bool:
    for pattern in patterns:
        if matches_pattern(pattern, canonical_parts):
            return True
        elif (
            pattern != ("stages",)
            and len(canonical_parts) > len(pattern)
            and matches_pattern(pattern, canonical_parts[: len(pattern)])
        ):
            return True
        else:
            pass
    return False


def is_valid_override(flag: str, config_schema: ConfigSchema) -> bool:
    """Validate a dotted or top-level override flag against PipelineConfig/StageConfig."""
    if not flag.startswith("--"):
        return False
    else:
        pass
    # Match sglang_omni.config.manager.normalize_flag_key: only segment 0 normalizes '-'.
    head, separator, tail = flag.removeprefix("--").partition(".")
    parts = tuple((head.replace("-", "_") + separator + tail).split("."))
    if not all(parts) or parts[0] == "stages":
        return False
    else:
        pass
    if (
        "PipelineConfig" in config_schema.models
        and can_descend(ast.Name(id="PipelineConfig"), parts, config_schema.models)
        and not is_internal_path(parts, config_schema.internal_patterns)
    ):
        return True
    elif (
        len(parts) >= 2
        and "StageConfig" in config_schema.models
        and can_descend(ast.Name(id="StageConfig"), parts[1:], config_schema.models)
        and not is_internal_path(("stages", *parts), config_schema.internal_patterns)
    ):
        return True
    else:
        return False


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
    source: str, root: Command, config_schema: ConfigSchema
) -> Iterator[str]:
    pipeline_model = config_schema.models.get("PipelineConfig", ModelSchema())
    public_pipeline_flags = {
        f"--{name.replace('_', '-')}"
        for name in pipeline_model.fields
        if not is_internal_path((name,), config_schema.internal_patterns)
    }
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
            if flag in command.flags:
                continue
            elif command.allows_overrides and is_valid_override(flag, config_schema):
                expects_value = "=" not in word
            else:
                candidates = (
                    command.flags | public_pipeline_flags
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
    config_schema = load_config_schema(package)
    failed = False
    for path in paths:
        source = path.read_text(encoding="utf-8")
        display = (
            path.relative_to(repository_root)
            if path.is_relative_to(repository_root)
            else path
        )
        for violation in check_source(source, root, config_schema):
            print(f"{display}:{violation}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
