#!/usr/bin/env python3
"""Generate embedded open-source license acknowledgements JSON for Voxt.

Shared cross-platform generator used by both iOS and Desktop builds:
  - Common layer: scans Voxt/go.mod (resolving real LICENSE files via
    `go list -m -json all`, `go env GOMODCACHE`, local replace dirs, and
    Voxt/LICENSES/go/ fallback) plus embedded open-source components
    (Voxt / SGLang Omni, GTCRN, OpenCC, Unicode CLDR, Whisper, OmniVoice).
  - --platform ios: also scans SwiftPM dependencies under Voxt/ios/
    (Package.swift & Package.resolved) and defaults output to
    Voxt/ios/VoxtKit/Sources/VoxtUI/Resources/licenses.json.
  - --platform desktop: also scans desktop-only bundled third-party notices
    (LICENSES/omni, LICENSES/web, icon sets, and Voxt/frontend/package.json
    if present).

Zero external Python dependencies; idempotent output (only rewrites the
target file when bytes change so incremental builds do not thrash).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

LICENSE_FILENAMES = (
    "LICENSE",
    "LICENSE.txt",
    "LICENSE.md",
    "LICENSE.MIT",
    "LICENSE.APACHE",
    "LICENCE",
    "LICENCE.txt",
    "LICENCE.md",
    "COPYING",
    "COPYING.txt",
    "COPYING.md",
    "UNLICENSE",
)

STANDARD_MIT_TEMPLATE = """MIT License

Copyright (c) {copyright_holder}

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def build_env_with_go() -> dict[str, str]:
    env = os.environ.copy()
    extra = ["/usr/local/go/bin", "/opt/homebrew/bin", os.path.expanduser("~/go/bin")]
    current = env.get("PATH", "")
    parts = [p for p in current.split(":") if p]
    for path in extra:
        if path not in parts:
            parts.append(path)
    env["PATH"] = ":".join(parts)
    env.setdefault("GOTOOLCHAIN", "auto")
    return env


def run_go(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["go", *args],
            cwd=str(cwd),
            env=build_env_with_go(),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        if proc.returncode != 0:
            return None
        return proc.stdout
    except (OSError, subprocess.SubprocessError):
        return None


def decode_json_stream(raw: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    idx = 0
    length = len(raw)
    items: list[dict[str, Any]] = []
    while idx < length:
        while idx < length and raw[idx].isspace():
            idx += 1
        if idx >= length:
            break
        obj, end = decoder.raw_decode(raw, idx)
        if isinstance(obj, dict):
            items.append(obj)
        idx = end
    return items


def escape_go_mod_path(mod_path: str) -> str:
    """Go module cache escapes uppercase letters as '!<lower>'."""
    out: list[str] = []
    for ch in mod_path:
        if "A" <= ch <= "Z":
            out.append("!" + ch.lower())
        else:
            out.append(ch)
    return "".join(out)


def parse_go_mod(
    go_mod_path: Path,
) -> tuple[list[tuple[str, str, bool]], dict[str, str]]:
    """Parse require entries (path, version, indirect) and replace directives."""
    requires: list[tuple[str, str, bool]] = []
    replaces: dict[str, str] = {}
    if not go_mod_path.is_file():
        return requires, replaces

    text = go_mod_path.read_text(encoding="utf-8")
    in_require = False
    in_replace = False

    for raw_line in text.splitlines():
        comment = ""
        if "//" in raw_line:
            code, comment = raw_line.split("//", 1)
        else:
            code = raw_line
        code = code.strip()
        indirect = "indirect" in comment.lower()

        if not code:
            continue

        if in_require:
            if code == ")":
                in_require = False
                continue
            parts = code.split()
            if len(parts) >= 2:
                requires.append((parts[0], parts[1], indirect))
            continue

        if in_replace:
            if code == ")":
                in_replace = False
                continue
            m = re.match(r"^(\S+)(?:\s+\S+)?\s*=>\s*(\S+)", code)
            if m:
                replaces[m.group(1)] = m.group(2)
            continue

        if code.startswith("require ("):
            in_require = True
            continue
        if code.startswith("require "):
            parts = code[len("require ") :].strip().split()
            if len(parts) >= 2:
                requires.append((parts[0], parts[1], indirect))
            continue

        if code.startswith("replace ("):
            in_replace = True
            continue
        if code.startswith("replace "):
            m = re.match(r"^replace\s+(\S+)(?:\s+\S+)?\s*=>\s*(\S+)", code)
            if m:
                replaces[m.group(1)] = m.group(2)
            continue

    return requires, replaces


def detect_license_name(text: str, filename: str = "") -> str:
    spdx = re.search(r"SPDX-License-Identifier:\s*([^\r\n]+)", text, re.IGNORECASE)
    if spdx:
        return spdx.group(1).strip().rstrip(".")

    lower = text.lower()
    fname_lower = filename.lower()

    if "commons clause" in lower:
        return "MIT + Commons Clause"
    if "apache license" in lower and ("version 2.0" in lower or "2.0" in fname_lower):
        return "Apache-2.0"
    if "unicode" in lower and (
        "version 3" in lower or "license v3" in lower or "unicode-3.0" in fname_lower
    ):
        return "Unicode-3.0"
    if (
        "permission to use, copy, modify, and distribute this software for any" in lower
        or "permission to use, copy, modify, and/or distribute this software" in lower
    ):
        return "ISC"
    if (
        "permission is hereby granted, free of charge" in lower
        and "without restriction" in lower
    ):
        return "MIT"
    if "redistribution and use in source and binary forms" in lower:
        if (
            "neither the name of" in lower
            or "nor the names of" in lower
            or "may be used to endorse or promote" in lower
        ):
            return "BSD-3-Clause"
        return "BSD-2-Clause"
    if "free and unencumbered software released into the public domain" in lower:
        return "Unlicense"
    if "mozilla public license" in lower and "2.0" in lower:
        return "MPL-2.0"
    if "gnu lesser general public license" in lower:
        return "LGPL"
    if "gnu general public license" in lower:
        return "GPL"
    if "creative commons attribution 4.0" in lower or "cc by 4.0" in lower:
        return "CC-BY-4.0"
    return "Custom"


def clean_copyright_holder(raw: str) -> str:
    holder = raw.strip()
    holder = re.sub(r"^(?:[#/*\-]+\s*)+", "", holder)
    holder = re.sub(r"^copyright\s*", "", holder, flags=re.IGNORECASE)
    holder = re.sub(r"^(?:\(c\)|©)\s*", "", holder, flags=re.IGNORECASE)
    # Remove leading year ranges like "2020-2025," or "2009" or "2013-2022"
    holder = re.sub(
        r"^(?:\d{4}(?:\s*[-–]\s*(?:\d{4}|present))?\s*,?\s*)+",
        "",
        holder,
        flags=re.IGNORECASE,
    )
    holder = re.sub(r"^(?:by\s+)?", "", holder, flags=re.IGNORECASE)
    holder = re.sub(r"\s*<[^>]+>", "", holder)
    holder = re.sub(r"\s*\(https?://[^)]+\)", "", holder)
    holder = re.sub(r"\s*https?://\S+", "", holder)
    holder = re.sub(r"\.?\s*licensed under.*$", "", holder, flags=re.IGNORECASE)
    holder = re.sub(r"\s*all rights reserved\.?$", "", holder, flags=re.IGNORECASE)
    holder = holder.strip(" ,.;:-—–")
    return holder


def extract_author_from_text(text: str) -> str | None:
    for line in text.splitlines()[:40]:
        stripped = line.strip()
        if not stripped:
            continue
        if re.match(r"^(?:[#/*\-]+\s*)*(?:copyright\b|©)", stripped, re.IGNORECASE):
            # Ignore Apache-2.0 boilerplate placeholder line or legal prose
            lower = stripped.lower()
            if "[yyyy]" in lower or "[name of copyright owner]" in lower:
                continue
            if "copyright notice" in lower or "copyright holder" in lower:
                continue
            if "copyright owner" in lower or "copyright laws" in lower:
                continue
            cleaned = clean_copyright_holder(stripped)
            if (
                cleaned
                and len(cleaned) <= 80
                and not cleaned.lower().startswith("permission")
            ):
                return cleaned
    return None


def infer_go_url(mod_path: str) -> str:
    parts = mod_path.split("/")
    if parts[0] in ("github.com", "gitlab.com", "bitbucket.org") and len(parts) >= 3:
        return f"https://{parts[0]}/{parts[1]}/{parts[2]}"
    if mod_path.startswith("golang.org/x/") and len(parts) >= 3:
        return f"https://pkg.go.dev/{parts[0]}/{parts[1]}/{parts[2]}"
    if mod_path.startswith("gopkg.in/"):
        return f"https://{mod_path}"
    return f"https://pkg.go.dev/{mod_path}"


def infer_go_author(mod_path: str) -> str:
    parts = mod_path.split("/")
    if mod_path.startswith("golang.org/"):
        return "The Go Authors"
    if parts[0] in ("github.com", "gitlab.com", "bitbucket.org") and len(parts) >= 2:
        org = parts[1]
        known = {
            "coder": "Coder",
            "ebitengine": "The Ebitengine Authors",
            "egoist": "MyGo Contributors",
            "go-text": "The go-text Authors",
            "hehehai": "ActNow",
            "sgl-project": "SGLang-Omni Team",
        }
        return known.get(org.lower(), org)
    return parts[0]


def find_file_case_insensitive(
    directory: Path, candidates: tuple[str, ...]
) -> Path | None:
    if not directory.is_dir():
        return None
    try:
        entries = {p.name.lower(): p for p in directory.iterdir() if p.is_file()}
    except OSError:
        return None
    for name in candidates:
        hit = entries.get(name.lower())
        if hit is not None:
            return hit
    return None


def read_license_and_patents(directory: Path) -> tuple[str, str] | None:
    lic_path = find_file_case_insensitive(directory, LICENSE_FILENAMES)
    if lic_path is None:
        return None
    text = lic_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return None
    patents = find_file_case_insensitive(directory, ("PATENTS", "PATENTS.txt"))
    if patents is not None:
        patents_text = patents.read_text(encoding="utf-8", errors="replace").strip()
        if patents_text:
            text = f"{text}\n\n---\n\n{patents_text}"
    return text, lic_path.name


def collect_go_dependencies(repo_root: Path) -> list[dict[str, str]]:
    go_mod = repo_root / "go.mod"
    requires, replaces = parse_go_mod(go_mod)
    if not requires:
        return []

    go_list_by_path: dict[str, dict[str, Any]] = {}
    raw_list = run_go(["list", "-m", "-json", "all"], cwd=repo_root)
    if raw_list:
        for item in decode_json_stream(raw_list):
            mod_path = item.get("Path")
            if isinstance(mod_path, str):
                go_list_by_path[mod_path] = item

    gomodcache_raw = run_go(["env", "GOMODCACHE"], cwd=repo_root)
    gomodcache = (
        Path(gomodcache_raw.strip())
        if gomodcache_raw and gomodcache_raw.strip()
        else None
    )

    entries: list[dict[str, str]] = []
    seen_paths: set[str] = set()

    for mod_path, version, _indirect in requires:
        if mod_path in seen_paths:
            continue
        seen_paths.add(mod_path)

        candidate_dirs: list[Path] = []
        info = go_list_by_path.get(mod_path, {})

        # 1. Replace dir from go list
        rep = info.get("Replace")
        if isinstance(rep, dict) and isinstance(rep.get("Dir"), str):
            candidate_dirs.append(Path(rep["Dir"]))

        # 2. Local replace directive from go.mod
        if mod_path in replaces:
            rep_target = replaces[mod_path]
            if rep_target.startswith(".") or rep_target.startswith("/"):
                candidate_dirs.append((repo_root / rep_target).resolve())

        # 3. Module Dir from go list
        if isinstance(info.get("Dir"), str):
            candidate_dirs.append(Path(info["Dir"]))

        # 4. Direct GOMODCACHE path
        if gomodcache is not None:
            escaped = escape_go_mod_path(mod_path)
            candidate_dirs.append(gomodcache / f"{escaped}@{version}")

        license_text = ""
        license_filename = ""
        found_dir: Path | None = None

        for directory in candidate_dirs:
            found = read_license_and_patents(directory)
            if found is not None:
                license_text, license_filename = found
                found_dir = directory
                break

        # 5. Fallback to vendored LICENSES/go/ snapshots in repo
        if not license_text:
            slug = mod_path.replace("/", "_")
            fallback_lic = repo_root / "LICENSES" / "go" / f"{slug}.LICENSE.txt"
            if fallback_lic.is_file():
                license_text = fallback_lic.read_text(
                    encoding="utf-8", errors="replace"
                ).strip()
                license_filename = fallback_lic.name
                fallback_patents = repo_root / "LICENSES" / "go" / f"{slug}.PATENTS.txt"
                if fallback_patents.is_file():
                    pt = fallback_patents.read_text(
                        encoding="utf-8", errors="replace"
                    ).strip()
                    if pt:
                        license_text = f"{license_text}\n\n---\n\n{pt}"

        if not license_text:
            # Skip only if completely unresolvable; warn to stderr so builds surface it.
            print(
                f"[generate-licenses] warning: no LICENSE found for Go module {mod_path}@{version}",
                file=sys.stderr,
            )
            continue

        license_name = detect_license_name(license_text, license_filename)

        author = extract_author_from_text(license_text)
        if not author and found_dir is not None:
            notice_file = find_file_case_insensitive(
                found_dir, ("NOTICE", "NOTICE.txt", "NOTICE.md")
            )
            if notice_file is not None:
                author = extract_author_from_text(
                    notice_file.read_text(encoding="utf-8", errors="replace")
                )
        if not author:
            author = infer_go_author(mod_path)

        entries.append(
            {
                "id": f"go:{mod_path}",
                "name": mod_path,
                "author": author,
                "url": infer_go_url(mod_path),
                "licenseName": license_name,
                "licenseText": license_text,
            }
        )

    return entries


def collect_embedded_components(repo_root: Path) -> list[dict[str, str]]:
    """Discover embedded / vendored open-source models, datasets, and Voxt itself."""
    entries: list[dict[str, str]] = []

    apache_path = repo_root / "LICENSES" / "Apache-2.0.txt"
    if not apache_path.is_file():
        apache_path = repo_root / "LICENSE"
    apache_text = (
        apache_path.read_text(encoding="utf-8", errors="replace").strip()
        if apache_path.is_file()
        else ""
    )

    notice_path = repo_root / "NOTICE"
    notice_text = (
        notice_path.read_text(encoding="utf-8", errors="replace")
        if notice_path.is_file()
        else ""
    )

    # 1. Voxt / SGLang Omni itself
    root_license = repo_root / "LICENSE"
    if root_license.is_file():
        voxt_license_text = root_license.read_text(
            encoding="utf-8", errors="replace"
        ).strip()
        if notice_text:
            notice_header = "\n".join(notice_text.splitlines()[:12]).strip()
            if notice_header:
                voxt_license_text = f"{notice_header}\n\n---\n\n{voxt_license_text}"
        entries.append(
            {
                "id": "embedded:sglang-omni-voxt",
                "name": "Voxt (SGLang Omni)",
                "author": "ActNow & SGLang-Omni Team",
                "url": "https://github.com/sgl-project/sglang-omni",
                "licenseName": detect_license_name(
                    voxt_license_text, root_license.name
                ),
                "licenseText": voxt_license_text,
            }
        )

    # 2. GTCRN speech enhancement model (internal/dsp/gtcrn)
    gtcrn_doc = repo_root / "internal" / "dsp" / "gtcrn" / "doc.go"
    if gtcrn_doc.is_file():
        doc_text = gtcrn_doc.read_text(encoding="utf-8", errors="replace")
        url_match = re.search(r"https://github\.com/Xiaobin-Rong/gtcrn", doc_text)
        gtcrn_url = (
            url_match.group(0) if url_match else "https://github.com/Xiaobin-Rong/gtcrn"
        )
        gtcrn_license = (
            "GTCRN: A Speech Enhancement Model Requiring Ultralow Computational Resources (ICASSP 2024)\n"
            f"Source: {gtcrn_url}\n\n"
            + STANDARD_MIT_TEMPLATE.format(copyright_holder="2024 Xiaobin Rong").strip()
        )
        entries.append(
            {
                "id": "embedded:gtcrn",
                "name": "GTCRN",
                "author": "Xiaobin Rong et al.",
                "url": gtcrn_url,
                "licenseName": "MIT",
                "licenseText": gtcrn_license,
            }
        )

    # 3. Language data embedded in internal/lang (linked by both iOS and Desktop cores)
    lang_dir = repo_root / "internal" / "lang"
    if (lang_dir / "STCharacters.txt").is_file() and apache_text:
        entries.append(
            {
                "id": "embedded:opencc",
                "name": "OpenCC (Conversion Dictionaries)",
                "author": "Carbo Kuo & OpenCC Contributors",
                "url": "https://github.com/BYVoid/OpenCC",
                "licenseName": "Apache-2.0",
                "licenseText": (
                    "OpenCC Simplified/Traditional Chinese character and phrase dictionaries.\n\n"
                    + apache_text
                ),
            }
        )

    unicode_lic = repo_root / "LICENSES" / "Unicode-3.0.txt"
    if (lang_dir / "languages.tsv").is_file() and unicode_lic.is_file():
        unicode_text = unicode_lic.read_text(encoding="utf-8", errors="replace").strip()
        entries.append(
            {
                "id": "embedded:unicode-cldr",
                "name": "Unicode CLDR",
                "author": "Unicode, Inc.",
                "url": "https://cldr.unicode.org",
                "licenseName": detect_license_name(unicode_text, unicode_lic.name),
                "licenseText": unicode_text,
            }
        )

    if (lang_dir / "languages.tsv").is_file() and "openai/whisper" in notice_text:
        whisper_license = STANDARD_MIT_TEMPLATE.format(
            copyright_holder="2022 OpenAI"
        ).strip()
        entries.append(
            {
                "id": "embedded:openai-whisper",
                "name": "Whisper (Language Table)",
                "author": "OpenAI",
                "url": "https://github.com/openai/whisper",
                "licenseName": "MIT",
                "licenseText": whisper_license,
            }
        )

    if (
        (lang_dir / "languages.tsv").is_file()
        and "k2-fsa/OmniVoice" in notice_text
        and apache_text
    ):
        entries.append(
            {
                "id": "embedded:omnivoice",
                "name": "OmniVoice (Language List)",
                "author": "k2-fsa",
                "url": "https://github.com/k2-fsa/OmniVoice",
                "licenseName": "Apache-2.0",
                "licenseText": (
                    "OmniVoice language list (docs/lang_id_name_map.tsv), licensed under Apache License 2.0.\n\n"
                    + apache_text
                ),
            }
        )

    # 4. On-device Qwen3-ASR ANE inference & weights (Luoke Labs, Apache-2.0)
    ane_dir = (
        repo_root / "ios" / "VoxtKit" / "Sources" / "VoxtKit" / "Speech" / "Qwen3ASRANE"
    )
    if ane_dir.is_dir() and apache_text:
        entries.append(
            {
                "id": "embedded:luokelabs-qwen3-asr-ane",
                "name": "qwen3-asr-ane",
                "author": "Luoke Labs",
                "url": "https://github.com/luokelabs/qwen3-asr-ane",
                "licenseName": "Apache-2.0",
                "licenseText": (
                    "qwen3-asr-ane — Apple Neural Engine (Core AI + Core ML) inference for Qwen3-ASR.\n"
                    "GitHub: https://github.com/luokelabs/qwen3-asr-ane\n"
                    "Hugging Face: https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE\n"
                    "Licensed under the Apache License, Version 2.0.\n\n" + apache_text
                ),
            }
        )

    # 5. On-device Qwen3.5-0.8B clean-up weights (Luoke Labs, Apache-2.0)
    if (repo_root / "ios" / "scripts" / "coreai-08b.sha256").is_file() and apache_text:
        entries.append(
            {
                "id": "embedded:luokelabs-qwen3.5-0.8b-coreai-ane",
                "name": "Qwen3.5-0.8B-Base-CoreAI-ANE",
                "author": "Luoke Labs",
                "url": "https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE",
                "licenseName": "Apache-2.0",
                "licenseText": (
                    "Qwen3.5-0.8B-Base for the Apple Neural Engine (Core AI tree-entry build)\n"
                    "Copyright 2026 Luoke Labs\n\n"
                    "This product is a modified version of Qwen3.5-0.8B-Base\n"
                    "(https://huggingface.co/Qwen/Qwen3.5-0.8B-Base),\n"
                    "Copyright 2026 Alibaba Cloud, licensed under the Apache License, Version 2.0.\n\n"
                    "Voxt stores the token embeddings without their NumPy header and the tokenizer as GGUF.\n\n"
                    + apache_text
                ),
            }
        )

    return entries


def parse_spm_url_metadata(raw_url: str) -> tuple[str, str, str]:
    clean_url = raw_url.strip()
    if clean_url.endswith(".git"):
        clean_url = clean_url[:-4]
    if clean_url.startswith("git@"):
        m = re.match(r"^git@([^:]+):(.+)$", clean_url)
        if m:
            host, path = m.group(1), m.group(2)
            if host == "github.com" or host.startswith("github-"):
                host = "github.com"
            clean_url = f"https://{host}/{path}"
    parts = [p for p in re.sub(r"^https?://", "", clean_url).split("/") if p]
    name = parts[-1] if parts else clean_url
    author = parts[1] if len(parts) >= 3 else (parts[0] if parts else "Unknown")
    return name, author, clean_url


def find_spm_checkout(ios_dir: Path, identity: str, repo_name: str) -> Path | None:
    search_roots = [
        ios_dir / "VoxtKit" / ".build" / "checkouts",
        ios_dir / "App" / ".build" / "checkouts",
    ]
    # Also check Xcode DerivedData SourcePackages checkouts if available
    derived_data = Path.home() / "Library" / "Developer" / "Xcode" / "DerivedData"
    if derived_data.is_dir():
        for child in sorted(derived_data.glob("Voxt-*/SourcePackages/checkouts")):
            search_roots.append(child)

    targets = {identity.lower(), repo_name.lower()}
    for root in search_roots:
        if not root.is_dir():
            continue
        try:
            for item in root.iterdir():
                if item.is_dir() and item.name.lower() in targets:
                    return item
        except OSError:
            continue
    return None


def collect_spm_dependencies(repo_root: Path) -> list[dict[str, str]]:
    """Scan SwiftPM Package.resolved and Package.swift files under Voxt/ios/."""
    ios_dir = repo_root / "ios"
    if not ios_dir.is_dir():
        return []

    discovered: dict[str, dict[str, str]] = {}

    # 1. Package.resolved (v1, v2, v3)
    for resolved_path in sorted(ios_dir.rglob("Package.resolved")):
        if ".build" in resolved_path.parts:
            continue
        try:
            data = json.loads(resolved_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue

        pins: list[dict[str, Any]] = []
        if isinstance(data.get("pins"), list):
            pins = data["pins"]
        elif isinstance(data.get("object"), dict) and isinstance(
            data["object"].get("pins"), list
        ):
            pins = data["object"]["pins"]

        for pin in pins:
            location = pin.get("location") or pin.get("repositoryURL") or ""
            if not location or not (
                location.startswith("http://")
                or location.startswith("https://")
                or location.startswith("git@")
            ):
                continue
            name, author, clean_url = parse_spm_url_metadata(location)
            identity = str(pin.get("identity") or pin.get("package") or name).strip()
            key = identity.lower()
            if key not in discovered:
                discovered[key] = {
                    "identity": identity,
                    "name": name,
                    "author": author,
                    "url": clean_url,
                }

    # 2. Package.swift remote `.package(url: "...")` declarations
    pkg_url_re = re.compile(r'\.package\s*\([^)]*?url\s*:\s*"([^"]+)"', re.DOTALL)
    for pkg_swift in sorted(ios_dir.rglob("Package.swift")):
        if ".build" in pkg_swift.parts:
            continue
        try:
            content = pkg_swift.read_text(encoding="utf-8")
        except OSError:
            continue
        for match in pkg_url_re.finditer(content):
            raw_url = match.group(1)
            name, author, clean_url = parse_spm_url_metadata(raw_url)
            key = name.lower()
            if key not in discovered:
                discovered[key] = {
                    "identity": name,
                    "name": name,
                    "author": author,
                    "url": clean_url,
                }

    entries: list[dict[str, str]] = []
    for key in sorted(discovered.keys()):
        meta = discovered[key]
        checkout = find_spm_checkout(ios_dir, meta["identity"], meta["name"])
        license_text = ""
        license_filename = ""
        if checkout is not None:
            found = read_license_and_patents(checkout)
            if found is not None:
                license_text, license_filename = found

        if not license_text:
            print(
                f"[generate-licenses] warning: no checked-out LICENSE found for Swift package {meta['name']}",
                file=sys.stderr,
            )
            license_text = f"License text for {meta['name']} ({meta['url']}) was not available in the local SwiftPM checkout cache."

        license_name = detect_license_name(license_text, license_filename)
        author = extract_author_from_text(license_text) or meta["author"]

        entries.append(
            {
                "id": f"spm:{meta['identity'].lower()}",
                "name": meta["name"],
                "author": author,
                "url": meta["url"],
                "licenseName": license_name,
                "licenseText": license_text,
            }
        )

    return entries


def collect_desktop_components(repo_root: Path) -> list[dict[str, str]]:
    """Discover desktop-only bundled runtimes, icons, web assets, and frontend deps."""
    entries: list[dict[str, str]] = []

    known_desktop_files: list[tuple[Path, str, str, str, str]] = [
        (
            repo_root / "LICENSES" / "omni" / "mlx.LICENSE.txt",
            "desktop:mlx",
            "MLX",
            "Apple Inc.",
            "https://github.com/ml-explore/mlx",
        ),
        (
            repo_root / "LICENSES" / "omni" / "civetweb.LICENSE.md",
            "desktop:civetweb",
            "CivetWeb",
            "The CivetWeb Developers",
            "https://github.com/civetweb/civetweb",
        ),
        (
            repo_root / "LICENSES" / "omni" / "nlohmann_json.LICENSE.txt",
            "desktop:nlohmann-json",
            "JSON for Modern C++",
            "Niels Lohmann",
            "https://github.com/nlohmann/json",
        ),
        (
            repo_root / "LICENSES" / "omni" / "pcre2.LICENCE.txt",
            "desktop:pcre2",
            "PCRE2",
            "University of Cambridge & PCRE2 Authors",
            "https://github.com/PCRE2Project/pcre2",
        ),
        (
            repo_root / "LICENSES" / "web" / "KaTeX.txt",
            "desktop:katex",
            "KaTeX",
            "The KaTeX Authors",
            "https://katex.org",
        ),
        (
            repo_root / "LICENSES" / "Tabler-Icons.txt",
            "desktop:tabler-icons",
            "Tabler Icons",
            "Paweł Kuna",
            "https://tabler.io/icons",
        ),
        (
            repo_root / "LICENSES" / "Lucide.txt",
            "desktop:lucide",
            "Lucide",
            "Lucide Contributors",
            "https://lucide.dev",
        ),
    ]

    for lic_path, entry_id, name, default_author, url in known_desktop_files:
        if not lic_path.is_file():
            continue
        text = lic_path.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            continue
        entries.append(
            {
                "id": entry_id,
                "name": name,
                "author": extract_author_from_text(text) or default_author,
                "url": url,
                "licenseName": detect_license_name(text, lic_path.name),
                "licenseText": text,
            }
        )

    # Scan Voxt/frontend/package.json if present
    frontend_pkg = repo_root / "frontend" / "package.json"
    if frontend_pkg.is_file():
        try:
            pkg_data = json.loads(frontend_pkg.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            pkg_data = {}
        deps = pkg_data.get("dependencies")
        if isinstance(deps, dict):
            node_modules = repo_root / "frontend" / "node_modules"
            for dep_name in sorted(deps.keys()):
                dep_dir = node_modules / dep_name
                dep_meta: dict[str, Any] = {}
                dep_pkg_json = dep_dir / "package.json"
                if dep_pkg_json.is_file():
                    try:
                        dep_meta = json.loads(dep_pkg_json.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        dep_meta = {}
                found = read_license_and_patents(dep_dir) if dep_dir.is_dir() else None
                if found is None:
                    continue
                lic_text, lic_fname = found
                repo_field = dep_meta.get("repository")
                dep_url = ""
                if isinstance(repo_field, str):
                    dep_url = repo_field
                elif isinstance(repo_field, dict) and isinstance(
                    repo_field.get("url"), str
                ):
                    dep_url = repo_field["url"]
                dep_url = re.sub(r"^git\+", "", dep_url)
                if dep_url.endswith(".git"):
                    dep_url = dep_url[:-4]
                if not dep_url.startswith("http"):
                    dep_url = f"https://www.npmjs.com/package/{dep_name}"

                author_field = dep_meta.get("author")
                fallback_author = dep_name
                if isinstance(author_field, str) and author_field.strip():
                    fallback_author = clean_copyright_holder(author_field) or dep_name
                elif isinstance(author_field, dict) and isinstance(
                    author_field.get("name"), str
                ):
                    fallback_author = author_field["name"].strip() or dep_name

                entries.append(
                    {
                        "id": f"npm:{dep_name}",
                        "name": dep_name,
                        "author": extract_author_from_text(lic_text) or fallback_author,
                        "url": dep_url,
                        "licenseName": detect_license_name(lic_text, lic_fname),
                        "licenseText": lic_text,
                    }
                )

    return entries


def generate_entries(repo_root: Path, platform: str) -> list[dict[str, str]]:
    entries: list[dict[str, str]] = []
    entries.extend(collect_go_dependencies(repo_root))
    entries.extend(collect_embedded_components(repo_root))

    if platform == "ios":
        entries.extend(collect_spm_dependencies(repo_root))
    elif platform == "desktop":
        entries.extend(collect_desktop_components(repo_root))

    # Deduplicate by id (preserving first discovered) and sort alphabetically by name, then id.
    unique: dict[str, dict[str, str]] = {}
    for entry in entries:
        unique.setdefault(entry["id"], entry)

    return sorted(unique.values(), key=lambda e: (e["name"].casefold(), e["id"]))


def default_output_path(repo_root: Path, platform: str) -> Path:
    if platform == "ios":
        return (
            repo_root
            / "ios"
            / "VoxtKit"
            / "Sources"
            / "VoxtUI"
            / "Resources"
            / "licenses.json"
        )
    return repo_root / "LICENSES" / "licenses.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate embedded open-source licenses JSON for Voxt."
    )
    parser.add_argument(
        "--platform",
        choices=("ios", "desktop"),
        default="ios",
        help="Target platform (default: ios).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output JSON path (defaults to platform resource path).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path(__file__).resolve().parent.parent,
        help="Path to the Voxt directory (defaults to parent of scripts/).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check whether the output file is up to date without writing.",
    )
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    out_path = (
        args.out.resolve()
        if args.out is not None
        else default_output_path(repo_root, args.platform)
    )

    existing_bytes: bytes | None = None
    existing_by_id: dict[str, dict[str, str]] = {}
    if out_path.is_file():
        existing_bytes = out_path.read_bytes()
        try:
            parsed_existing = json.loads(existing_bytes.decode("utf-8"))
            if isinstance(parsed_existing, list):
                for item in parsed_existing:
                    if isinstance(item, dict) and isinstance(item.get("id"), str):
                        existing_by_id[item["id"]] = item
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

    entries = generate_entries(repo_root, args.platform)
    for entry in entries:
        text = entry.get("licenseText", "")
        if "was not available in the local SwiftPM checkout cache." in text:
            prev = existing_by_id.get(entry["id"])
            if (
                prev
                and isinstance(prev.get("licenseText"), str)
                and len(prev["licenseText"]) >= 200
            ):
                entry["licenseText"] = prev["licenseText"]
                if isinstance(prev.get("licenseName"), str) and prev["licenseName"]:
                    entry["licenseName"] = prev["licenseName"]
                if isinstance(prev.get("author"), str) and prev["author"]:
                    entry["author"] = prev["author"]

    rendered = json.dumps(entries, indent=2, ensure_ascii=False) + "\n"
    rendered_bytes = rendered.encode("utf-8")

    if args.check:
        if existing_bytes != rendered_bytes:
            print(
                f"[generate-licenses] {out_path} is out of date ({len(entries)} entries).",
                file=sys.stderr,
            )
            return 1
        print(f"[generate-licenses] {out_path} is up to date ({len(entries)} entries).")
        return 0

    if existing_bytes == rendered_bytes:
        print(f"[generate-licenses] unchanged ({len(entries)} entries): {out_path}")
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(rendered_bytes)
    print(f"[generate-licenses] wrote {len(entries)} entries to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
