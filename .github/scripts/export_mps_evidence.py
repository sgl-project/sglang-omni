"""Prepare a text-only MPS evidence bundle with export-local device aliases."""

import argparse
import re
from pathlib import Path
from tempfile import mkdtemp


DEVICE_ID = re.compile(
    r"\b(?:GPU|MIG)-[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.I
)


def export(source: Path, destination: Path, patterns: list[str]) -> None:
    aliases: dict[str, str] = {}

    def alias(match: re.Match) -> str:
        key = match.group().lower()
        return aliases.setdefault(key, f"device-{len(aliases) + 1}")

    for pattern in patterns:
        for path in sorted(source.glob(pattern)):
            relative = path.relative_to(source)
            if any((source / part).is_symlink() for part in (relative, *relative.parents)):
                continue
            if not path.is_file():
                continue
            target = destination / DEVICE_ID.sub(alias, str(relative))
            target.parent.mkdir(parents=True, exist_ok=True)
            with path.open(encoding="utf-8") as original, target.open(
                "x", encoding="utf-8"
            ) as sanitized:
                for line in original:
                    sanitized.write(DEVICE_ID.sub(alias, line))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("patterns", nargs="+")
    args = parser.parse_args()
    output = Path(mkdtemp(prefix="mps-evidence-"))
    export(args.source, output, args.patterns)
    print(output)
