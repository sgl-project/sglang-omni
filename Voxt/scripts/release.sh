#!/usr/bin/env bash
# The release build of VoxtNew, on an Apple silicon Mac (docs/release.md):
# the helper, the Omni runtime (speech) and the SGLive gateway are built and
# staged into resources/darwin-arm64/, then go tool mygo build makes
# build/darwin-arm64/Voxt.app and its disk image with all inside, and
# scripts/release-verify.sh checks the result.
#
#   scripts/release.sh                                  # ad hoc: a release-style test build
#   VOXTNEW_SIGN_IDENTITY="$(scripts/release-identity.sh 779M533DL5 | cut -f1)" \
#     scripts/release.sh [--notarize PROFILE] [--publish]
#   scripts/mac-gui.sh scripts/release.sh …              # the same over ssh (see below)
#
# Options:
#   --runtimes DIR       take the Omni runtime prebuilt from DIR/omni
#                        (scripts/build-omni.sh --out DIR/omni; mac-air:
#                        ~/voxtnew-runtime) instead of building it (a few
#                        minutes and 1 GB of build tree), and the SGLive
#                        gateway from DIR/sglive if it is there
#                        (scripts/build-sglive.sh --out DIR/sglive)
#   --notarize PROFILE   notarize with notarytool's keychain profile PROFILE
#                        (xcrun notarytool store-credentials PROFILE …), then
#                        staple the app and the disk image; needs the identity
#   --keychain FILE      the keychain holding PROFILE (default: the login keychain)
#   --publish            publish on actnow.dev with scripts/actnow-publish.sh
#                        (ACTNOW_INGEST_TOKEN, from the environment only); needs
#                        a notarized Developer ID build with update files.
#                        Without it, a build with update files gets the
#                        script's --dry-run
#   --keep-runtimes      leave both runtimes in resources/darwin-arm64
#
# With VOXTNEW_SIGN_IDENTITY (a Developer ID Application identity of the
# team 779M533DL5, its SHA-1: scripts/release-identity.sh) the helper and
# then every Mach-O file and framework inside the app are signed
# with it, with the hardened runtime and a secure timestamp (mygo build:
# signNestedCode), and the build takes the update feed of
# release/mygo.release.json if it has one (scripts/release-config.sh; the
# GitHub release workflow writes Voxt 2's feed there), or its beta/ feed for
# a version with a "-". With a feed, the update files are signed with
# VoxtNew's update key: MYGO_UPDATER_PRIVATE_KEY (the key itself) or the file
# VOXTNEW_UPDATE_KEY (default ~/.config/voxtnew-release/update-keys/mygo-update.key),
# which must match the public key of release/mygo.release.json. Without an
# identity everything is signed ad hoc and the app has no update feed, as
# every development build. Every release build's Info.plist has the
# CFBundleVersion and SUPublicEDKey that Voxt 1.x's in-app update needs
# (scripts/release-appcast.sh info-plist): CFBundleVersion 200000199 for
# 2.0.1, where other builds have 2.0.1.
#
# Over ssh, codesign cannot use a key of the login keychain
# (errSecInternalComponent): the script checks that first, and stops. Run
# it in the GUI session through scripts/mac-gui.sh (nothing to type), or in
# Terminal on the Mac (docs/release.md §1.1). mygo.json is put back as it
# was at the end, whatever happens.
set -euo pipefail

if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != arm64 ]]; then
  echo "the release builds on an Apple silicon Mac: scripts/mac.sh scripts/release.sh" >&2
  exit 1
fi
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
RUNTIMES="" PROFILE="" KEYCHAIN="" PUBLISH=0 KEEP=0
while (($#)); do
  case "$1" in
    --runtimes) RUNTIMES="$(cd "${2:?--runtimes needs a directory}" && pwd)"; shift 2 ;;
    --notarize) PROFILE="${2:?--notarize needs a notarytool keychain profile}"; shift 2 ;;
    --keychain) KEYCHAIN="${2:?--keychain needs a keychain file}"; shift 2 ;;
    --publish) PUBLISH=1; shift ;;
    --keep-runtimes) KEEP=1; shift ;;
    -h | --help) sed -n '2,/^set -euo/{/^set -euo/d;p;}' "$0"; exit 0 ;;
    *) echo "release.sh: unknown argument $1 (see --help)" >&2; exit 2 ;;
  esac
done
IDENTITY="${VOXTNEW_SIGN_IDENTITY:-}"
if [[ -n "$PROFILE" && -z "$IDENTITY" ]]; then
  echo "notarization needs a Developer ID: set VOXTNEW_SIGN_IDENTITY" >&2
  exit 2
fi
command -v jq >/dev/null || { echo "release.sh needs jq" >&2; exit 1; }

# The update key: the key itself, or its file (never printed, never on a
# command line). It must be the pair of the public key installed apps check.
KEYFILE="${VOXTNEW_UPDATE_KEY:-$HOME/.config/voxtnew-release/update-keys/mygo-update.key}"
pub_of_key() { # the key's text on stdin → its public key (Ed25519: seed ‖ public)
  tr -d '[:space:]' | base64 --decode 2>/dev/null | tail -c 32 | base64
}
FEED=0
jq -e .updates release/mygo.release.json >/dev/null && FEED=1
want_pub="$(jq -r '.updates.publicKey // empty' release/mygo.release.json)"
HAVE_KEY=0 KEY_ARG=()
if [[ -n "$IDENTITY" ]] && ((FEED)); then
  if [[ -n "${MYGO_UPDATER_PRIVATE_KEY:-}" ]]; then
    [[ "$(printf '%s' "$MYGO_UPDATER_PRIVATE_KEY" | pub_of_key)" == "$want_pub" ]] ||
      { echo "MYGO_UPDATER_PRIVATE_KEY is not the key of $want_pub (release/mygo.release.json)" >&2; exit 2; }
    HAVE_KEY=1
  elif [[ -f "$KEYFILE" ]]; then
    [[ "$(pub_of_key <"$KEYFILE")" == "$want_pub" ]] ||
      { echo "$KEYFILE is not the key of $want_pub (release/mygo.release.json)" >&2; exit 2; }
    HAVE_KEY=1 KEY_ARG=(--update-key "$KEYFILE")
  fi
fi
if ((PUBLISH)) && ((FEED == 0)); then
  echo "--publish needs an update feed: release/mygo.release.json has none (2.0.0 does not update itself; docs/release.md)" >&2
  exit 2
fi
if ((PUBLISH)) && [[ -z "$PROFILE" || $HAVE_KEY == 0 || -z "${ACTNOW_INGEST_TOKEN:-}" ]]; then
  echo "--publish needs --notarize, the update key (MYGO_UPDATER_PRIVATE_KEY or $KEYFILE) and ACTNOW_INGEST_TOKEN" >&2
  exit 2
fi

# Can codesign use the identity here? Over ssh it cannot (the keychain is
# locked in that session): stop now rather than after the build.
if [[ -n "$IDENTITY" ]]; then
  probe="$(mktemp -d)"
  cp /usr/bin/true "$probe/probe"
  if ! err="$(codesign -f -s "$IDENTITY" --timestamp=none "$probe/probe" 2>&1)"; then
    rm -rf "$probe"
    echo "codesign cannot sign with $IDENTITY here: ${err##*: }" >&2
    if [[ "$err" == *errSecInternalComponent* ]]; then
      echo "Over ssh the login keychain is locked: run it in the GUI session, scripts/mac-gui.sh scripts/release.sh …," >&2
      echo "or in Terminal on the Mac (docs/release.md §1.1)." >&2
    fi
    exit 1
  fi
  rm -rf "$probe"
fi

# One version everywhere: the app, the helper, the notes.
version="$(jq -r .version mygo.json)"
v="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' helper/Support/Info.plist)"
if [[ "$v" != "$version" ]]; then
  echo "helper/Support/Info.plist says $v, mygo.json $version: make them agree (docs/release.md §2.1)" >&2
  exit 1
fi
notes="$(awk -v v="$version" '/^## /{f = index($0, "[" v "]") || $2 == v; next} f' CHANGELOG.md)"
# Note (Akazaakane): Bash 3.2 repeatedly scans the remaining UTF-8 text during global substitution.
if [[ ! "$notes" =~ [^[:space:]] ]]; then
  if ((PUBLISH)); then
    echo "CHANGELOG.md has no section for $version" >&2
    exit 1
  else
    echo "note: CHANGELOG.md has no section for $version yet (the update window shows it)"
  fi
else
  :
fi
channel=stable feed="$(jq -r '.updates.url // empty' release/mygo.release.json)"
if [[ "$version" == *-* ]]; then
  channel=beta feed="$feed/beta"
else
  :
fi
((FEED)) || channel="no updates"
echo "== VoxtNew $version ($channel), signed ${IDENTITY:-ad hoc}${PROFILE:+, notarized with $PROFILE}"
[[ -n "$IDENTITY" ]] && ((FEED)) && echo "   update feed $feed$( ((HAVE_KEY)) && echo ", update files signed" || echo ", no update key: no update files")"

RES="$ROOT/resources/darwin-arm64"
saved="$(mktemp -d)"
cp mygo.json "$saved/mygo.json"
restore() {
  cp "$saved/mygo.json" "$ROOT/mygo.json"
  rm -rf "$saved"
  if ((KEEP == 0)); then
    rm -rf "$RES/omni" "$RES/sglive"
  else
    :
  fi
}
trap restore EXIT

echo "== helper"
VOXTNEW_SIGN_IDENTITY="${IDENTITY:--}" scripts/build-helper.sh
VOXTNEW_SIGN_IDENTITY="${IDENTITY:--}" scripts/build-speaker.sh
# voxtnew-llm, which an older checkout staged here: mygo would ship it.
rm -rf "${RES:?}/llm"
if [[ -n "$RUNTIMES" ]]; then
  echo "== Omni runtime from $RUNTIMES"
  [[ -d "$RUNTIMES/omni" ]] || { echo "no $RUNTIMES/omni" >&2; exit 1; }
  rm -rf "${RES:?}/omni"
  mkdir -p "$RES"
  # An APFS clone: no copy on disk.
  cp -Rc "$RUNTIMES/omni" "$RES/omni"
else
  echo "== Omni runtime"
  env -u GH_TOKEN -u GITHUB_TOKEN scripts/build-omni.sh --clean
fi
[[ -x "$RES/omni/bin/qwen3_asr_server" ]] || { echo "no Omni runtime in $RES/omni" >&2; exit 1; }
# A runtime built before silero_vad_server (Silero VAD's copy of
# qwen3_asr_server, internal/omni Spec.Binary) gets it here.
[[ -x "$RES/omni/bin/silero_vad_server" ]] || cp -c "$RES/omni/bin/qwen3_asr_server" "$RES/omni/bin/silero_vad_server"

if [[ -n "$RUNTIMES" && -d "$RUNTIMES/sglive" ]]; then
  echo "== SGLive gateway from $RUNTIMES"
  rm -rf "${RES:?}/sglive"
  cp -Rc "$RUNTIMES/sglive" "$RES/sglive"
else
  echo "== SGLive gateway"
  # It runs third-party code, which gets none of the build's secrets.
  env -i HOME="$HOME" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" scripts/build-sglive.sh
fi

echo "== configuration"
if [[ -n "$IDENTITY" ]]; then
  scripts/release-config.sh --sign "$IDENTITY" ${PROFILE:+--notary-profile "$PROFILE"} ${KEYCHAIN:+--notary-keychain "$KEYCHAIN"} \
    ${KEY_ARG[@]+"${KEY_ARG[@]}"}
  if ((FEED && HAVE_KEY == 0)); then
    echo "note: no update key (MYGO_UPDATER_PRIVATE_KEY or $KEYFILE): no update files (a release needs them)"
  else
    :
  fi
else
  echo "ad hoc: mygo.json as it is (no update feed, no notarization)"
fi
# Voxt 1.x's in-app update installs this app only with Voxt 1.x's build number and EdDSA key (scripts/release-appcast.sh).
plist="$(scripts/release-appcast.sh info-plist "$version")"
jq --argjson plist "$plist" '.macos.infoPlist += $plist' mygo.json >"$saved/mygo.next.json"
cat "$saved/mygo.next.json" >mygo.json
echo "Info.plist for Voxt 1.x's update: $plist"

echo "== sounds"
# The family's cue sounds (React Bits Sound Lab's audio, from the private
# library; never in this repository): scripts/mac.sh syncs a copy made on
# the Linux side, else this fetches one; without access the build plays
# macOS's system sounds.
if [[ ! -f resources/sounds/catalog.json ]]; then
  scripts/sync-sounds.sh --optional || true
fi
if [[ -f resources/sounds/catalog.json ]]; then
  echo "resources/sounds: $(ls resources/sounds/sounds | wc -l | tr -d ' ') sounds"
else
  echo "warning: no resources/sounds: this build's cues are macOS's system sounds (run scripts/sync-sounds.sh where hehehai/actnow-sounds is readable)" >&2
fi

echo "== mygo build"
args=(-platform darwin/arm64)
[[ -n "$IDENTITY" ]] && args+=(-sign "$IDENTITY")
go tool mygo build "${args[@]}"

echo "== verify"
mode=ad-hoc
if [[ -n "$PROFILE" ]]; then
  mode=developer-id
elif [[ -n "$IDENTITY" ]]; then
  mode=signed
else
  :
fi
scripts/release-verify.sh build/darwin-arm64 "$mode"

if compgen -G "build/darwin-arm64/update-*.json" >/dev/null && [[ "$feed" == https://actnow.dev/updates/voxtnew* ]]; then
  echo "== actnow.dev ($channel)"
  publish=(--app voxtnew --channel "$channel" --dir build/darwin-arm64 --changelog CHANGELOG.md --min-macos 15.0 --version "$version")
  if ((PUBLISH)); then
    bash scripts/actnow-publish.sh "${publish[@]}"
  else
    bash scripts/actnow-publish.sh "${publish[@]}" --dry-run
  fi
elif compgen -G "build/darwin-arm64/update-*.json" >/dev/null; then
  echo "update files: attach them to the GitHub release"
else
  echo "no update files: nothing to publish"
fi
du -sh build/darwin-arm64/Voxt.app build/darwin-arm64/*.dmg 2>/dev/null | sed 's/^/built /'
