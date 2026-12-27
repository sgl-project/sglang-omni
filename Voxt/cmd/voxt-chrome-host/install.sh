#!/bin/sh
# Run manually from the checkout after inspecting the extension in Chrome.
set -eu
cd "$(dirname "$0")/../.."
umask 077
exec python3 - "$@" <<'PY'
import argparse
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile

parser = argparse.ArgumentParser(description="Register a Voxt Native Messaging host for the current Mac user")
parser.add_argument("extension_id")
parser.add_argument("--check", action="store_true", help="build and validate in a temporary directory only")
options = parser.parse_args()
if not re.fullmatch("[a-p]{32}", options.extension_id):
    parser.error("Copy the 32-letter ID for Voxt from chrome://extensions")
if os.uname().sysname != "Darwin" and not options.check:
    parser.error("The installer supports Google Chrome on macOS")
if os.geteuid() == 0 and not options.check:
    parser.error("Run as the signed-in Chrome user")

def private(path):
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = path.lstat()
    if (not stat.S_ISDIR(info.st_mode) or path.resolve() != path or
            info.st_uid != os.geteuid() or info.st_mode & 0o077):
        raise SystemExit(f"Expected a private directory at {path}")

def install(home):
    app = home / "Library" / "Application Support"
    folder = app / "Voxt" / "ChromeBridge"
    binary = folder / "voxt-chrome-host"
    manifest = app / "Google" / "Chrome" / "NativeMessagingHosts" / "dev.voxt.chrome_bridge.json"
    private(folder)
    manifest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = manifest.parent.lstat()
    if manifest.parent.resolve() != manifest.parent or info.st_uid != os.geteuid() or info.st_mode & 0o022:
        raise SystemExit("Unsafe NativeMessagingHosts directory")
    if os.path.lexists(binary) or os.path.lexists(manifest):
        raise SystemExit("Already installed. Disconnect and remove the old Voxt host and manifest first.")
    obj = json.loads(Path("cmd/voxt-chrome-host/manifest.json.in").read_text())
    obj["path"] = str(binary)
    obj["allowed_origins"] = ["chrome-extension://" + options.extension_id + "/"]
    with tempfile.TemporaryDirectory(dir=folder) as work:
        target = Path(work) / "host"
        subprocess.run(["go", "build", "-trimpath", "-ldflags", "-X main.extensionID=" + options.extension_id,
                        "-o", str(target), "./cmd/voxt-chrome-host"], check=True)
        target.chmod(0o700)
        os.link(target, binary)
        try:
            with manifest.open("x") as out:
                json.dump(obj, out, indent=2)
                out.write("\n")
        except BaseException:
            binary.unlink()
            raise
    if not options.check:
        print(binary, manifest, sep="\n")

if options.check:
    with tempfile.TemporaryDirectory() as temp:
        install(Path(temp).resolve())
    print("Temporary build passed")
else:
    install(Path.home().resolve())
PY
