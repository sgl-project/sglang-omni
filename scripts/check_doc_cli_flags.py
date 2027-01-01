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
MODEL_ROOTS = frozenset({"BaseModel", "PipelineConfig", "StageConfig"})
WRAPPER_WORDS = frozenset({"$", "exec", "nohup", "time", "sudo"})
EXTRA_ALLOW = re.compile(r"""model_config.*extra\s*=\s*['"]allow['"]""")
PIPELINE_NODE, STAGE_NODE = ast.Name(id="PipelineConfig"), ast.Name(id="StageConfig")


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
class ConfigSchema:
    models: dict[str, dict[str, list[ast.expr]]]
    extra_models: set[str]
    internal_regex: re.Pattern[str]

    def can_descend(self, node: ast.expr, parts: Sequence[str]) -> bool:
        if not parts:
            return True
        else:
            head, tail = parts[0], parts[1:]
        match node:
            case ast.BinOp(left=left, op=ast.BitOr(), right=right):
                return self.can_descend(left, parts) or self.can_descend(right, parts)
            case ast.Constant(value=str(text)):
                return self.can_descend(ast.parse(text, mode="eval").body, parts)
            case ast.Name() | ast.Attribute():
                name = ast.unparse(node).split(".")[-1]
                if name in {"Any", "object", "dict", "Mapping"}:
                    return True
                elif name not in self.models:
                    return False
                else:
                    fields = self.models[name]
                    allow = head not in fields and name in self.extra_models
                    notes = fields.get(head, ())
                    return allow or any(self.can_descend(note, tail) for note in notes)
            case ast.Subscript(value=value, slice=slice_node):
                origin = ast.unparse(value).split(".")[-1]
                is_tuple = isinstance(slice_node, ast.Tuple)
                items = list(slice_node.elts) if is_tuple else [slice_node]
                if origin == "Annotated" and items:
                    return self.can_descend(items[0], parts)
                elif origin in {"Optional", "Union"}:
                    return any(self.can_descend(item, parts) for item in items)
                elif (
                    origin in {"dict", "Mapping", "MutableMapping"} and len(items) == 2
                ):
                    return self.can_descend(items[1], tail)
                elif origin in {"list", "Sequence", "tuple"} and not head.isdigit():
                    item = items[0]
                    is_ref = isinstance(item, (ast.Name, ast.Attribute))
                    key = ast.unparse(item).split(".")[-1] if is_ref else ""
                    named = "name" in self.models.get(key, {})
                    return named and self.can_descend(item, tail)
                else:
                    return False
            case _:
                return False

    def allows_override(self, flag: str) -> bool:
        head, separator, tail = flag.removeprefix("--").partition(".")
        dotted = head.replace("-", "_") + separator + tail
        parts = dotted.split(".")
        if not flag.startswith("--") or not all(parts) or parts[0] == "stages":
            return False
        else:
            match = self.internal_regex.match
            top = not match(dotted) and self.can_descend(PIPELINE_NODE, parts)
            stage = len(parts) >= 2 and not match(f"stages.{dotted}")
            return top or (stage and self.can_descend(STAGE_NODE, parts[1:]))


def load_config_schema(package: Path) -> ConfigSchema:
    """Collect Pydantic config fields, extra-allow models, and internal path regex."""
    raw = [
        (node.name, {ast.unparse(base).split(".")[-1] for base in node.bases}, node)
        for folder in (package / "config", package / "models")
        for path in (sorted(folder.rglob("*.py")) if folder.is_dir() else ())
        if "class " in (source := path.read_text(encoding="utf-8"))
        and re.search(r"BaseModel|Config|Args|Options", source)
        for node in ast.parse(source).body
        if isinstance(node, ast.ClassDef)
    ]
    pydantic = set(MODEL_ROOTS)
    while step := {name for name, bases, _ in raw if bases & pydantic} - pydantic:
        pydantic.update(step)
    parents: dict[str, set[str]] = {}
    direct_fields: dict[str, dict[str, list[ast.expr]]] = {}
    direct_extra: set[str] = set()
    for name, bases, node in raw:
        if not (bases & pydantic):
            continue
        else:
            parents.setdefault(name, set()).update(bases & pydantic)
            fields = direct_fields.setdefault(name, {})
        for statement in node.body:
            match statement:
                case ast.AnnAssign(target=ast.Name(id=key), annotation=note) if (
                    not key.startswith("_") and "ClassVar" not in ast.unparse(note)
                ):
                    fields.setdefault(key, []).append(note)
                case ast.Assign() if EXTRA_ALLOW.search(ast.unparse(statement)):
                    direct_extra.add(name)
                case _:
                    pass
    models: dict[str, dict[str, list[ast.expr]]] = {}
    extra_models: set[str] = set()
    for name in set(parents) | {"PipelineConfig", "StageConfig"}:
        up, down = {name}, {name}
        while step := {base for item in up for base in parents.get(item, ())} - up:
            up.update(step)
        while step := {key for key, item in parents.items() if item & down} - down:
            down.update(step)
        family = up | down
        merged = models.setdefault(name, {})
        for member in family:
            for key, notes in direct_fields.get(member, {}).items():
                merged.setdefault(key, []).extend(notes)
        extra_models.update({name} if family & direct_extra else ())
    path_file = package / "config/path.py"
    text = path_file.read_text(encoding="utf-8") if path_file.is_file() else ""
    branches: list[str] = []
    for rule in re.findall(r'\(\s*"([^"]+)",\s*PathVisibility\.INTERNAL', text):
        body = re.escape(rule).replace(r"\.\*\*", r"(?:\..*)?").replace(r"\*", "[^.]+")
        suffix = "$" if rule == "stages" else r"(?:\.|$)"
        branches.append(f"^{body}{suffix}")
    regex = re.compile("|".join(branches) if branches else r"(?!)")
    return ConfigSchema(models=models, extra_models=extra_models, internal_regex=regex)


def command_options(function: ast.FunctionDef, registration: ast.Call) -> Command:
    keywords = {keyword.arg: keyword.value for keyword in registration.keywords}
    settings = ast.literal_eval(keywords.get("context_settings", "{}"))
    has_extra = settings.get("allow_extra_args")
    allow = bool(has_extra and settings.get("ignore_unknown_options"))
    help_flags = set(settings.get("help_option_names", ["--help"]))
    command = Command(flags=help_flags, allows_overrides=allow)
    parameters = function.args
    defaults = dict(zip(reversed(parameters.args), reversed(parameters.defaults)))
    defaults.update(zip(parameters.kwonlyargs, parameters.kw_defaults))
    for parameter in parameters.args + parameters.kwonlyargs:
        note = ast.unparse(parameter.annotation) if parameter.annotation else ""
        calls = (node for node in ast.walk(parameter) if isinstance(node, ast.Call))
        marker = next(calls, defaults.get(parameter))
        is_call = isinstance(marker, ast.Call)
        is_argument = is_call and ast.unparse(marker.func).endswith("Argument")
        if marker is None or note in {"Context", "typer.Context"} or is_argument:
            continue
        else:
            declarations = marker.args if is_call else []
        is_boolean = note == "bool" or note.startswith("Annotated[bool,")
        name = parameter.arg.replace("_", "-")
        declared = {
            flag.strip()
            for item in declarations
            if isinstance(item, ast.Constant) and isinstance(item.value, str)
            for flag in item.value.split("/")
            if flag.strip().startswith("-")
        }
        fallback = {f"--{name}", f"--no-{name}"} if is_boolean else {f"--{name}"}
        flags = declared or fallback
        command.flags.update(flags)
        command.valued_flags.update(() if is_boolean else flags)
    return command


def load_commands(package: Path) -> Command:
    """Follow lazy command registrations and the decorators on each Typer group."""

    def pick_name(call: ast.Call, fallback: str) -> str:
        keywords = {keyword.arg: keyword.value for keyword in call.keywords}
        node = keywords.get("name") or next(iter(call.args), None)
        is_text = isinstance(node, ast.Constant) and isinstance(node.value, str)
        return node.value if is_text else fallback.replace("_", "-")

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
            case ast.If(test=ast.Compare(comparators=[ast.Constant(value=str(name))])):
                branch_names.update(dict.fromkeys(statement.body, name))
                continue
            case ast.Expr(value=ast.Call() as call):
                pass
            case _:
                continue
        match call.func:
            case ast.Call(func=ast.Attribute(attr="command")):
                registration, is_group = call.func, False
            case ast.Attribute(attr="add_typer"):
                registration, is_group = call, True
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
        body = ast.parse(path.read_text(encoding="utf-8")).body
        by_name = {
            item.name: item for item in body if isinstance(item, ast.FunctionDef)
        }
        name = pick_name(registration, branch_names.get(statement, symbol))
        if not is_group:
            root.subcommands[name] = command_options(by_name[symbol], registration)
        else:
            prefix, children = f"{symbol}.command", {}
            for function in by_name.values():
                for decorator in function.decorator_list:
                    match decorator:
                        case ast.Call() if ast.unparse(decorator.func) == prefix:
                            child = pick_name(decorator, function.name)
                            children[child] = command_options(function, decorator)
                        case _:
                            pass
            root.subcommands[name] = Command(subcommands=children)
    return root


def shell_commands(source: str) -> Iterator[list[ShellWord]]:
    marker, is_shell, words = "", False, []
    for line_number, line in enumerate(source.splitlines(), 1):
        fence = FENCE_PATTERN.match(line)
        if not marker and fence:
            marker, language = fence.groups()
            is_shell = language.strip().lower().partition(" ")[0] in SHELL_LANGUAGES
        elif marker and fence and fence[1].startswith(marker) and not fence[2].strip():
            marker, is_shell = "", False
            yield words
            words = []
        elif is_shell:
            line = line.rstrip()
            continued = line.endswith("\\") and not line.endswith("\\\\")
            chunk = line[:-1] if continued else line
            lexer = shlex.shlex(chunk, posix=True, punctuation_chars=";&|>")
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
    tokens, index = [word.text for word in words], 0
    while index < len(tokens):
        word, executable = tokens[index], Path(tokens[index]).name
        index += 1
        if executable == "sgl-omni":
            return words[index:]
        elif re.fullmatch(r"python(?:3(?:\.\d+)?)?", executable):
            while index < len(tokens) and tokens[index] in {"-u", "-B", "-O"}:
                index += 1
            is_cli = tokens[index : index + 2] == ["-m", "sglang_omni.cli"]
            return words[index + 2 :] if is_cli else []
        elif word in WRAPPER_WORDS or re.match(r"\w+=", word):
            continue
        elif word == "env":
            while tokens[index : index + 1] == ["-u"]:
                index += 2
        elif word == "timeout" or tokens[index - 1 : index + 1] == ["uv", "run"]:
            index += 1
        elif word == "taskset" and tokens[index : index + 1] == ["-c"]:
            index += 2
        elif word == "setsid":
            launcher = r"sgl-omni|python(?:3(?:\.\d+)?)?"
            while index < len(tokens) and not re.fullmatch(
                launcher, Path(tokens[index]).name
            ):
                index += 1
        else:
            break
    return []


def check_source(source: str, root: Command, schema: ConfigSchema) -> Iterator[str]:
    top_fields = schema.models.get("PipelineConfig", {})
    is_internal = schema.internal_regex.match
    names = [name for name in top_fields if not is_internal(name)]
    pipeline_flags = {f"--{name.replace('_', '-')}" for name in names}
    for words in shell_commands(source):
        command, label, expects_value = root, "sgl-omni", False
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
                    command, label = command.subcommands[word], f"{label} {word}"
                    continue
            elif not re.match(r"^--?[a-zA-Z_]", flag):
                continue
            else:
                expects_value = flag in command.valued_flags and "=" not in word
            if flag in command.flags:
                continue
            elif command.allows_overrides and schema.allows_override(flag):
                expects_value = "=" not in word
            else:
                extra = pipeline_flags if command.allows_overrides else set()
                pool = sorted(command.flags | extra)
                matches = difflib.get_close_matches(flag, pool, n=1)
                hint = f" (did you mean {matches[0]}?)" if matches else ""
                yield f"{line_number}: [unknown-cli-flag] unknown flag {flag!r} for {label}{hint}"


def main(
    argv: list[str] | None = None, *, repository_root: Path = REPOSITORY_ROOT
) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", type=Path, help="Markdown files in docs/")
    docs = sorted((repository_root / "docs").rglob("*.md"))
    default = [path for path in docs if not path.name.startswith("._")]
    paths = parser.parse_args(argv).paths or default
    package = repository_root / "sglang_omni"
    root, schema, failed = load_commands(package), load_config_schema(package), False
    for path in paths:
        is_relative = path.is_relative_to(repository_root)
        display = path.relative_to(repository_root) if is_relative else path
        for violation in check_source(path.read_text(encoding="utf-8"), root, schema):
            print(f"{display}:{violation}", file=sys.stderr)
            failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
else:
    pass
