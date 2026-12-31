"""Build the side-by-side Voxt Preview in an ephemeral source copy, on Windows."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Mapping

ROOT = Path(__file__).resolve().parents[1]
TARGET = "windows-amd64"
NAME = "Voxt Preview"
IDENTIFIER = "dev.hehehai.voxtnew.localpreview"
APP = NAME + ".exe"
TAG_PREFIX = "voxt-win-v"
BETA_VERSION = re.compile(
    r"((?:0|[1-9][0-9]{0,4})(?:\.(?:0|[1-9][0-9]{0,4})){2})"
    r"-beta\.([0-9]{8})(?:\.(?:[01][0-9]|2[0-3]))?"
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def release_tag(explicit: list[str], env: Mapping[str, str], checkout: Path) -> str:
    tags = set(explicit)
    ref = env.get("GITHUB_REF", "")
    if ref.startswith("refs/tags/") or env.get("GITHUB_REF_TYPE") == "tag":
        require(env.get("GITHUB_REF_TYPE", "tag") == "tag", "conflicting ref type")
        require(not ref or ref.startswith("refs/tags/"), "conflicting GitHub ref")
        if ref:
            tags.add(ref.removeprefix("refs/tags/"))
        tags.add(env.get("GITHUB_REF_NAME", ref.removeprefix("refs/tags/")))
    if "CI_COMMIT_TAG" in env:
        tags.add(env["CI_COMMIT_TAG"])
    if (checkout / ".git").exists():
        tags.update(
            subprocess.check_output(
                ["git", "tag", "--points-at", "HEAD", "--list", "voxt-win-*"],
                cwd=checkout,
                text=True,
            ).splitlines()
        )
    require(tags, "no Windows release tag found, pass --tag")
    require(len(tags) == 1, "conflicting Windows release tags")
    tag = tags.pop()
    match = BETA_VERSION.fullmatch(tag.removeprefix(TAG_PREFIX))
    if not tag.startswith(TAG_PREFIX) or not match:
        raise ValueError("expected voxt-win-vX.Y.Z-beta.YYYYMMDD[.HH]")
    datetime.strptime(match[2], "%Y%m%d")
    require(all(int(n) < 65536 for n in match[1].split(".")), "version too large")
    return tag


def config(version):
    cfg = json.loads((ROOT / "mygo.json").read_text("utf-8-sig"))
    require(
        cfg["name"] == "Voxt" and cfg["identifier"] == "dev.hehehai.voxtnew",
        "the original product identity changed; review the preview",
    )
    cfg.update(
        name=NAME, identifier=IDENTIFIER, version=version, urlSchemes=["voxtpreview"]
    )
    for key in ("updates", "fileAssociations", "windows"):
        cfg.pop(key, None)
    return cfg


def copy_source(folder, version):
    def ignore(directory, names):
        rel = Path(directory).relative_to(ROOT)
        ignore = {".git", ".mygo", "__pycache__", ".DS_Store", ".build", ".swiftpm"}
        if rel == Path("."):
            ignore.update(
                {
                    "build",
                    ".omni-native",
                    ".sglive-gateway",
                    "mygo.json",
                    "Voxt",
                    "VoxtNew",
                }
            )
        if rel == Path("resources"):
            ignore.update({"darwin-arm64", TARGET, "linux-amd64", "sounds"})
        return [
            name for name in names if name in ignore or name.endswith((".syso", ".exe"))
        ]

    shutil.copytree(ROOT, folder, ignore=ignore)
    (folder / "mygo.json").write_text(
        json.dumps(config(version), ensure_ascii=False, indent=2) + "\n", "utf-8"
    )


def env_for(nsis):
    env = dict(os.environ)
    for key in ("MYGO_INSPECTOR", "MYGO_UPDATER_PRIVATE_KEY", "GOOS", "GOARCH"):
        env.pop(key, None)
    env.update(
        GOFLAGS="-tags=voxt_preview -buildvcs=false -p=4",
        GOWORK="off",
        CGO_ENABLED="0",
        PATH=str(nsis.parent) + os.pathsep + env["PATH"],
    )
    return env


def compile_app(work, version, env):
    source = work / "Voxt"
    copy_source(source, version)
    nested = source / "resources" / TARGET
    nested.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "go",
            "build",
            "-trimpath",
            "-ldflags",
            "-s -w -H=windowsgui -X main.stampedVersion=" + version,
            "-o",
            nested / "voxtnew-helper.exe",
            "./helper-windows",
        ],
        cwd=source,
        env=env,
        check=True,
    )
    subprocess.run(
        ["go", "tool", "mygo", "build", "-platform", "windows/amd64"],
        cwd=source,
        env=env,
        check=True,
    )
    stage = source / "build" / TARGET
    # The generic MyGo setup has no profile/receipt guard. It stays only
    # in this temporary directory and is never installed or distributed.
    generic = stage / f"{NAME} Setup {version} amd64.exe"
    require(generic.is_file(), "unexpected MyGo installer name")
    info = subprocess.check_output(
        ["go", "version", "-m", stage / APP], cwd=source, env=env, text=True
    )
    require(
        re.search(r"-tags=\S*voxt_preview\b", info),
        "preview tag missing from executable",
    )
    require("GOOS=windows" in info and "GOARCH=amd64" in info, "wrong target")
    plugin = json.loads(
        (ROOT / "third_party/mygo/plugins/sqlite/mygo-plugin.json").read_text("utf-8")
    )
    lib = plugin["libraries"][0]["files"][TARGET]
    require(sha(stage / lib["name"]) == lib["sha256"], "unexpected SQLite library")
    return stage, generic


def inputs(directory, prefix="", exclude=()):
    require(directory.is_dir(), f"missing {directory}")
    for path in sorted(directory.rglob("*")):
        if path in exclude:
            continue
        st = path.lstat()
        require(
            not path.is_symlink()
            and not getattr(st, "st_file_attributes", 0)
            & stat.FILE_ATTRIBUTE_REPARSE_POINT,
            f"link in package inputs: {path}",
        )
        if not path.is_dir():
            rel = path.relative_to(directory).as_posix()
            require(
                stat.S_ISREG(st.st_mode)
                and not any(p.startswith(".") for p in rel.split("/")),
                f"unexpected input: {path}",
            )
            require(
                not rel.lower().endswith(
                    (".pdb", ".log", ".dmp", ".tmp", ".bak", ".voxtlibrary")
                ),
                f"build or personal file in package: {path}",
            )
            yield prefix + rel, path


def assemble(args, work, stage, generic, env):
    raw = subprocess.check_output(
        [
            "go",
            "run",
            "./scripts/runtime-map",
            "-platform",
            "windows",
            "-verify",
            args.omni / "bin",
        ],
        cwd=ROOT,
        env=env,
    )
    manifest = json.loads(raw)
    existing = args.omni / "voxt-runtime.json"
    if existing.exists():
        require(
            json.loads(existing.read_text("utf-8-sig")) == manifest,
            "stale stage, rebuild the native runtime",
        )
    sources = list(inputs(stage, exclude=(generic,)))
    sources += list(inputs(args.omni, "omni/", (existing,)))
    # Never reuse a gateway's unchecked-hash bytecode from a previous
    # desktop build. Ship the same sources as Mac with -I -B and the
    # current Windows microphone module, on top of the pinned interpreter.
    gateway = ROOT.parent / "examples/sglive/gateway"
    prefix = "sglive/Lib/site-packages/gateway/"
    # Never ship COM wrappers from the build computer. The empty marker
    # lets comtypes import the package without writing to the installation.
    gen = "sglive/Lib/site-packages/comtypes/gen/"
    sources += [
        (n, p)
        for n, p in inputs(args.sglive, "sglive/")
        if not n.startswith((prefix, gen))
    ]
    marker = work / "comtypes_gen.py"
    marker.write_bytes(b"")
    sources.append((gen + "__init__.py", marker))
    for path in sorted(gateway.rglob("*")):
        if not path.is_file() or path.suffix not in {".py", ".txt"}:
            continue
        rel = path.relative_to(gateway)
        require(
            not path.is_symlink() and not any(s.startswith(".") for s in rel.parts),
            f"unrecognised gateway source: {path}",
        )
        sources.append((prefix + rel.as_posix(), path))
    if args.sounds:
        sources += list(inputs(args.sounds, "sounds/"))
    names = {name for name, _ in sources}
    require(
        len({name.casefold() for name in names}) == len(sources),
        "colliding Windows paths",
    )
    for name in (
        APP,
        "voxtnew-helper.exe",
        "mygo-sqlite3.dll",
        "LICENSE",
        "NOTICE",
        "sglive/python.exe",
        prefix + "supervised.py",
        prefix + "bar/appearance.py",
        prefix + "native_mic_windows.py",
        "omni/bin/cpu_asr_server.exe",
        "omni/bin/silero_vad_v5.onnx",
        "omni/bin/meeting_voice_encoder.exe",
    ):
        require(name in names, "missing " + name)
    require(
        all("/models/" not in f"/{n}" or n.startswith("sglive/") for n in names),
        "do not ship a personal model cache",
    )
    total = sum(p.stat().st_size for _, p in sources)
    require(total < 1_950_000_000, "payload exceeds NSIS limit")
    out = work / "payload.zip"
    with zipfile.ZipFile(out, "x", compression=zipfile.ZIP_STORED) as archive:
        for name, path in sources:
            archive.write(path, name)
        archive.writestr("omni/voxt-runtime.json", raw)
    print(
        f"Verified {len(sources) + 1} files, {total:,} bytes. MLX {manifest['MLX']}",
        flush=True,
    )
    return out, (total + len(raw) + 1023) // 1024


def build(args):
    tag = release_tag(args.tag, os.environ, ROOT.parent)
    version = tag.removeprefix(TAG_PREFIX)
    require(os.name == "nt", "use a native Windows amd64 build machine")
    private = Path(args.work or tempfile.gettempdir()).resolve()
    private.mkdir(parents=True, exist_ok=True)
    require(
        not private.is_relative_to(ROOT) or private.is_relative_to(ROOT / "build"),
        "choose a temporary parent outside the sources or in Voxt/build",
    )
    nsis = Path(shutil.which(str(args.nsis)) or args.nsis).resolve()
    require(nsis.is_file(), "makensis.exe not found")
    env = env_for(nsis)
    args.out.mkdir(parents=True, exist_ok=True)
    filename = f"{tag}.exe"
    dest = args.out / filename
    checksum = dest.with_suffix(".exe.sha256")
    require(not dest.exists() and not checksum.exists(), "use a fresh release folder")
    with tempfile.TemporaryDirectory(prefix="vp-", dir=private) as tmp:
        work = Path(tmp)
        stage, generic = compile_app(work, version, env)
        payload, size = assemble(args, work, stage, generic, env)
        guard = work / "guard.exe"
        subprocess.run(
            [
                "go",
                "build",
                "-trimpath",
                f"-ldflags=-s -w -H=windowsgui -X main.releaseVersion={version}",
                "-o",
                guard,
                "./scripts/preview-installer",
            ],
            cwd=ROOT,
            env=env,
            check=True,
        )
        result = work / "preview.exe"
        defines = dict(
            VERSION=version,
            # Match MyGo's four 16-bit fields. The strings retain the date and hour.
            FILEVERSION=version.split("-")[0] + ".0",
            GUARD=guard,
            PAYLOAD=payload,
            RESULT=result,
            HASH=sha(payload),
            KIB=size,
        )
        require(
            all(not set(str(v)).intersection('$"\r\n') for v in defines.values()),
            "unsafe NSIS directory",
        )
        subprocess.run(
            [
                nsis,
                "/V2",
                "/INPUTCHARSET",
                "UTF8",
                *(f"/D{k}={v}" for k, v in defines.items()),
                ROOT / "scripts/preview-installer/windows.nsi",
            ],
            cwd=work,
            env=env,
            check=True,
        )
        digest = sha(result)
        with result.open("rb") as src, dest.open("xb") as dst:
            shutil.copyfileobj(src, dst, 1024 * 1024)
        require(sha(dest) == digest, "installer copy failed verification")
        with checksum.open("x", encoding="ascii", newline="\n") as out:
            out.write(f"{digest}  {filename}\n")
        print(dest, dest.stat().st_size, digest)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--tag",
        action="append",
        default=[],
        help="voxt-win-vX.Y.Z-beta.YYYYMMDD[.HH] (defaults to the Git or CI tag)",
    )
    p.add_argument("--omni", type=Path, default=ROOT / "resources" / TARGET / "omni")
    p.add_argument(
        "--sglive", type=Path, default=ROOT / "resources" / TARGET / "sglive"
    )
    p.add_argument(
        "--sounds", type=Path, help="optional local licensed family cue directory"
    )
    p.add_argument("--nsis", default="makensis.exe")
    p.add_argument("--out", type=Path, default=ROOT / "build" / "preview")
    p.add_argument("--work", type=Path, help="short temporary parent for Windows paths")
    args = p.parse_args()
    args.omni, args.sglive, args.out = (
        p.resolve() for p in (args.omni, args.sglive, args.out)
    )
    build(args)


if __name__ == "__main__":
    main()
