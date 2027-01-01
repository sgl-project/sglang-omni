"""Prepare a text-only MPS evidence bundle with export-local device aliases."""

import argparse
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import mkdtemp


UUID = r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}"
# Match legacy MIG paths first so instance numbers are part of the alias.
DEVICE_ID = re.compile(rf"\b(?:MIG-GPU-{UUID}/\d+/\d+|(?:GPU-|MIG-)?{UUID})", re.I)
RESIDUAL_ID = re.compile(r"GPU-|MIG-|[0-9a-f]{8}-[0-9a-f]{4}-", re.I)
PROCESS_FIELD = re.compile(r"(?:^|_)(?:pid|pids|pgid|pgids)$", re.I)
PORT_FIELD = re.compile(r"(?:^|_)(?:port|ports)$", re.I)
TEXT_NUMBER = re.compile(
    r"(?P<label>\b(?:pid|pgid|process|port)\s*[=:]?\s*)(?P<number>\d+)\b"
    r"|(?P<proc>/proc/)(?P<proc_number>\d+)\b"
    r"|(?P<address>\b(?:localhost|(?:\d{1,3}\.){3}\d{1,3}):)(?P<port_number>\d+)\b",
    re.I,
)


def export(source: Path, destination: Path, patterns: list[str]) -> None:
    aliases: dict[str, str] = {}
    processes: dict[str, str] = {}
    ports: dict[str, str] = {}

    def alias(match: re.Match) -> str:
        key = match.group().lower()
        return aliases.setdefault(key, f"device-{len(aliases) + 1}")

    def number_alias(value: object, kind: str) -> object:
        if isinstance(value, list):
            return [number_alias(item, kind) for item in value]
        if value is None or isinstance(value, bool):
            return value
        mapping = ports if kind == "port" else processes
        return mapping.setdefault(str(value), f"{kind}-{len(mapping) + 1}")

    def text(value: str) -> str:
        def replace_number(match: re.Match) -> str:
            if match["proc"]:
                return match["proc"] + str(number_alias(match["proc_number"], "proc"))
            if match["address"]:
                return match["address"] + str(number_alias(match["port_number"], "port"))
            kind = "port" if match["label"].lower().startswith("port") else "proc"
            return match["label"] + str(number_alias(match["number"], kind))

        return TEXT_NUMBER.sub(replace_number, DEVICE_ID.sub(alias, value))

    def structured(value: object) -> object:
        if isinstance(value, dict):
            return {
                text(key): (
                    number_alias(item, "proc") if PROCESS_FIELD.search(key)
                    else number_alias(item, "port") if PORT_FIELD.search(key)
                    else structured(item)
                )
                for key, item in value.items()
            }
        if isinstance(value, list):
            return [structured(item) for item in value]
        return text(value) if isinstance(value, str) else value

    visited: set[Path] = set()
    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            if path in visited:
                continue
            visited.add(path)
            relative = path.relative_to(source)
            if any((source / part).is_symlink() for part in (relative, *relative.parents)):
                continue
            if not path.is_file():
                continue
            target = destination / text(str(relative))
            target.parent.mkdir(parents=True, exist_ok=True)
            if path.suffix == ".json":
                content = json.dumps(structured(json.loads(path.read_text())), indent=2)
            elif path.suffix == ".jsonl":
                content = "".join(
                    json.dumps(structured(json.loads(line))) + "\n"
                    for line in path.read_text().splitlines() if line.strip()
                )
            elif path.suffix == ".xml":
                # Export outcomes and timing without captured output, tracebacks,
                # host properties or failure messages containing process details.
                root = ET.parse(path).getroot()
                for element in root.iter():
                    element.attrib = {
                        key: text(value) for key, value in element.attrib.items()
                        if key in {"name", "classname", "tests", "failures", "errors", "skipped", "time"}
                    }
                    element.text = None
                    element.tail = None
                    for child in list(element):
                        if child.tag in {"properties", "system-out", "system-err"}:
                            element.remove(child)
                content = ET.tostring(root, encoding="unicode")
            elif path.suffix == ".csv":
                content = text(path.read_text())
            else:
                raise ValueError("Unsupported evidence format")
            with target.open("x", encoding="utf-8") as sanitized:
                sanitized.write(content)

    validate_export(destination)


def validate_export(destination: Path) -> None:
    """Fail closed without echoing identifiers into the job log."""
    for path in destination.rglob("*"):
        if RESIDUAL_ID.search(str(path.relative_to(destination))):
            raise ValueError("Device identifier remains in an evidence path")
        if path.is_file() and RESIDUAL_ID.search(path.read_text(encoding="utf-8")):
            raise ValueError("Device identifier remains in exported evidence")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("patterns", nargs="+")
    args = parser.parse_args()
    output = Path(mkdtemp(prefix="mps-evidence-"))
    export(args.source, output, args.patterns)
    print(output)
