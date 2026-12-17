#!/usr/bin/env bash
# What Voxt 1.x's in-app update needs to install a Voxt release, and the
# Homebrew cask (docs/release.md, "Voxt 1.x 的应用内更新和 Homebrew").
# Voxt 1.x updates with Sparkle 2.10 from the Voxt update service's
# appcast: Sparkle offers an entry whose sparkle:version is above the
# running app's CFBundleVersion (1.16.3: 101600399), and installs the
# Voxt.app of its ZIP only when that app's own CFBundleVersion is not below
# it and its Info.plist has an EdDSA key (Sparkle's SUPlainInstaller.m,
# SUUpdateValidator.m). On an Intel Mac, Sparkle skips an entry whose
# sparkle:hardwareRequirements is arm64 (SPUAppcastItemStateResolver.m), as
# Voxt 2 does not open there. scripts/release.sh writes those keys,
# .github/workflows/voxt-release.yaml names the files with this script,
# and .github/workflows/voxt-appcast.yaml makes the entry and the cask.
#
#   scripts/release-appcast.sh info-plist 2.0.1    # {"CFBundleVersion":"200000199","SUPublicEDKey":"…"}
#   scripts/release-appcast.sh assets 2.0.1        # Voxt-2.0.1-macOS.zip Voxt-2.0.1-arm64.dmg
#   scripts/release-appcast.sh entry beta 2.0.1    # the update service's entry (beta or stable), JSON
#   scripts/release-appcast.sh notes < NOTES.md    # the English release notes as HTML
#   scripts/release-appcast.sh beta-changelog 2.1.2-beta.20261118.74 SHA < CHANGELOG.md   # CHANGELOG.md with the beta's section
#   scripts/release-appcast.sh notes-by-locale < NOTES.md   # the release notes as HTML by locale, JSON
#   scripts/release-appcast.sh items < appcast.xml # each item's sparkle:version and hardware requirement
#   scripts/release-appcast.sh hardware-kept BUILD REPLY < APPCASTS   # fails unless the update service kept arm64
#   scripts/release-appcast.sh feed-base        # Voxt 2's MyGo update feed base URL
#   scripts/release-appcast.sh feed-url beta    # the channel's MyGo manifest URL (beta or stable)
#   scripts/release-appcast.sh feed-offers stable 2.1.3 < RELEASES.json   # fails unless the app's feed resolves to voxt-v2.1.3
#   scripts/release-appcast.sh feed-check stable 2.1.3 OWNER/REPO         # the same against GitHub, and reads the manifest
#   scripts/release-appcast.sh github-manifest 2.0.1 OWNER/REPO < update-darwin-arm64.json
#   scripts/release-appcast.sh cask 2.0.1 SHA256 OWNER/REPO   # Homebrew's Casks/voxt.rb
set -euo pipefail

# Voxt 1.x's SUPublicEDKey: the pair of the SPARKLE_PRIVATE_KEY secret that signs its updates.
public_key="iMt1voRdgfUUpKxdY7DliGLaOl17gJFB8Jhlo5ox2eE="
# Voxt 2 runs on Apple silicon only.
hardware=arm64
# Voxt 2's MyGo manifests are separate from the Sparkle appcasts Voxt 1.x reads. They are the
# update-darwin-arm64.json of each GitHub release: MyGo resolves {version} to the highest voxt-v
# release, and under beta/ to the highest version of the releases and prereleases (patch 0021).
voxt2_feed="https://github.com/sgl-project/sglang-omni/releases/download/voxt-v{version}"

usage() {
  sed -n 's/^#   //p' "$0" >&2
  exit 2
}

fail() {
  echo "release-appcast.sh: $1" >&2
  exit 2
}

json_python() {
  if python3 -c 'pass' >/dev/null 2>&1; then
    python3 "$@"
  else
    python "$@"
  fi
}

# Voxt 1.x's build number of a version: major×10⁸ + minor×10⁵ + patch×100
# + 99, or + 0 for a pre-release (X.Y.Z-nightly.…), which comes before its
# release.
build_number() {
  if [[ ! "$1" =~ ^([0-9]+)\.([0-9]{1,3})\.([0-9]{1,3})(-[0-9A-Za-z.-]+)?$ ]]; then
    fail "a version is X.Y.Z or X.Y.Z-PRERELEASE with minor and patch below 1000, got '$1'"
  else
    :
  fi
  local last=99
  if [[ -n "${BASH_REMATCH[4]}" ]]; then
    last=0
  else
    :
  fi
  echo $((10#${BASH_REMATCH[1]} * 100000000 + 10#${BASH_REMATCH[2]} * 100000 + 10#${BASH_REMATCH[3]} * 100 + last))
}

zip_name() { echo "Voxt-$1-macOS.zip"; }
dmg_name() { echo "Voxt-$1-arm64.dmg"; }

# The items of an appcast on stdin, in its order, one line each: the item's
# sparkle:version and its sparkle:hardwareRequirements, or none.
items() {
  awk '
    function tag(s, name) {
      if (!match(s, "<" name ">[^<]*</" name ">")) return ""
      s = substr(s, RSTART + length(name) + 2, RLENGTH - 2 * length(name) - 5)
      gsub(/^[ \t]+|[ \t]+$/, "", s)
      return s
    }
    { doc = doc " " $0 }
    END {
      n = split(doc, parts, /<item[ >]/)
      for (i = 2; i <= n; i++) {
        item = parts[i]
        sub(/<\/item>.*/, "", item)
        version = tag(item, "sparkle:version")
        needs = tag(item, "sparkle:hardwareRequirements")
        if (needs == "") needs = "none"
        if (version != "") print version, needs
      }
    }
  '
}

notes_html() {
  awk -v locale="$1" '
    function inline_html(text,    html) {
      gsub(/&/, "\\&amp;", text); gsub(/</, "\\&lt;", text); gsub(/>/, "\\&gt;", text); gsub(/"/, "\\&quot;", text)
      while (match(text, /\*\*[^*]+\*\*/)) {
        html = html substr(text, 1, RSTART - 1) "<strong>" substr(text, RSTART + 2, RLENGTH - 4) "</strong>"
        text = substr(text, RSTART + RLENGTH)
      }
      return html text
    }
    function end_list() { if (in_list) print "</ul>"; in_list = 0 }
    BEGIN { section_locale = "en" }
    { sub(/^[ \t]+/, ""); sub(/[ \t\r]+$/, "") }
    /^## / { exit }
    $0 == "### 中文" { end_list(); section_locale = "zh-Hans"; next }
    /^### / { end_list(); section_locale = "en" }
    section_locale != locale { next }
    $0 == "" { end_list(); next }
    /^### / { print "<h3>" inline_html(substr($0, 5)) "</h3>"; next }
    /^#### / {
      end_list()
      heading = locale == "zh-Hans" ? "h3" : "h4"
      print "<" heading ">" inline_html(substr($0, 6)) "</" heading ">"
      next
    }
    /^[-*] / { if (!in_list) print "<ul>"; in_list = 1; print "<li>" inline_html(substr($0, 3)) "</li>"; next }
    { end_list(); print "<p>" inline_html($0) "</p>" }
    END { end_list() }
  '
}

case "${1:-}" in
  info-plist)
    (($# == 2)) || usage
    build="$(build_number "$2")"
    printf '{"CFBundleVersion":"%s","SUPublicEDKey":"%s"}\n' "$build" "$public_key"
    ;;
  assets)
    (($# == 2)) || usage
    build_number "$2" >/dev/null
    echo "$(zip_name "$2") $(dmg_name "$2")"
    ;;
  entry)
    (($# == 3)) || usage
    case "$2" in
      beta | stable) ;;
      *) fail "the channel is beta or stable, got '$2'" ;;
    esac
    build="$(build_number "$3")"
    printf '{"channel":"%s","version":"%s","sparkleVersion":"%s","hardwareRequirements":"%s","assetFileName":"%s","assetContentType":"application/zip","dmgFileName":"%s","dmgContentType":"application/x-apple-diskimage"}\n' \
      "$2" "$3" "$build" "$hardware" "$(zip_name "$3")" "$(dmg_name "$3")"
    ;;
  items)
    (($# == 1)) || usage
    items
    ;;
  hardware-kept)
    (($# == 3)) || usage
    [[ "$2" =~ ^[0-9]+$ ]] || fail "'$2' is not a build number"
    # Only the appcast proves what Voxt 1.x will read: an API reply that kept
    # the field does not prove the service renders it. The build is not in the
    # appcast until it is made the latest, so before that an ok reply that kept
    # the field counts when the appcast already renders it for another item.
    rendered="$(items)"
    if grep -xF "$2 $hardware" <<< "$rendered" >/dev/null; then
      echo "The appcast's item of build $2 has sparkle:hardwareRequirements $hardware"
    elif json_python -c 'import json, sys
try:
    reply = json.loads(sys.argv[1])
except (ValueError, TypeError):
    sys.exit(1)
data = reply.get("data") if isinstance(reply, dict) else None
sys.exit(0 if isinstance(reply, dict) and reply.get("ok") is True and isinstance(data, dict) and data.get("hardwareRequirements") == sys.argv[2] else 1)' "$3" "$hardware" >/dev/null 2>&1 \
      && grep -E " $hardware\$" <<< "$rendered" >/dev/null; then
      echo "The update service kept hardwareRequirements $hardware and its appcast renders it"
    else
      echo "release-appcast.sh: the update service does not output hardwareRequirements yet, so Voxt 1.x on an Intel Mac would get a version it cannot open: add it on the server (/api/pkg/update, and <sparkle:hardwareRequirements>$hardware</sparkle:hardwareRequirements> in the appcast)" >&2
      exit 1
    fi
    ;;
  feed-base)
    (($# == 1)) || usage
    echo "$voxt2_feed"
    ;;
  feed-url)
    (($# == 2)) || usage
    case "$2" in
      beta) echo "$voxt2_feed/beta/update-darwin-arm64.json" ;;
      stable) echo "$voxt2_feed/update-darwin-arm64.json" ;;
      *) fail "the Voxt 2 feed channel is beta or stable, got '$2'" ;;
    esac
    ;;
  feed-offers)
    # What MyGo's ResolveFeed does (patch 0021) with the first page of the repository's releases:
    # the highest voxt-v version that is not a draft, prereleases only on the beta channel.
    (($# == 3)) || usage
    [[ "$2" == beta || "$2" == stable ]] || fail "the Voxt 2 feed channel is beta or stable, got '$2'"
    build_number "${3%%-*}" >/dev/null
    offered="$(jq -r --arg channel "$2" '
      def key: ltrimstr("voxt-v") | split("-") as $p
        | ($p[0] | split(".") | map(tonumber))
          + [if ($p | length) > 1 then 0 else 1 end]
          + (($p[1:] | join("-")) | split(".") | map(tonumber? // .));
      [.[] | select((.draft | not) and (.tag_name | test("^voxt-v[0-9]+\\.[0-9]+\\.[0-9]+(-.+)?$"))
                    and ($channel == "beta" or (.prerelease | not))) | .tag_name]
      | sort_by(key) | last // ""')"
    [[ -n "$offered" ]] || fail "the $2 feed has no voxt-v release: Check for Updates would say up to date"
    [[ "$offered" == "voxt-v$3" ]] || fail "the $2 feed offers $offered, not voxt-v$3"
    echo "$offered"
    ;;
  feed-check)
    # After a release is published: the feed the installed apps read must name it, with files that download.
    (($# == 4)) || usage
    [[ "$4" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || fail "'$4' is not OWNER/REPO"
    auth=()
    [[ -n "${GH_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $GH_TOKEN")
    tag="$(curl -fsSL --retry 3 ${auth[@]+"${auth[@]}"} "https://api.github.com/repos/$4/releases?per_page=100" | "$0" feed-offers "$2" "$3")"
    manifest="$(curl -fsSL --retry 3 "https://github.com/$4/releases/download/$tag/update-darwin-arm64.json")" ||
      fail "$tag has no update-darwin-arm64.json: installed apps cannot update to it"
    jq -e --arg version "$3" '.version == $version and .signature != "" and .size > 0' <<<"$manifest" >/dev/null ||
      fail "the manifest of $tag is not a signed manifest of $3"
    url="$(jq -r .url <<<"$manifest")"
    size="$(curl -fsSLI --retry 3 "$url" | tr -d '\r' | awk 'tolower($1) == "content-length:" { n = $2 } END { print n }')"
    [[ "$size" == "$(jq -r .size <<<"$manifest")" ]] || fail "$url is $size bytes, the manifest says $(jq -r .size <<<"$manifest")"
    echo "The $2 feed offers Voxt $3: $url ($size bytes)"
    ;;
  github-manifest)
    (($# == 3)) || usage
    build_number "$2" >/dev/null
    [[ "$3" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || fail "'$3' is not OWNER/REPO"
    json_python -c 'import json, sys, os
m = json.load(sys.stdin)
version, base = sys.argv[1], sys.argv[2]
if m.get("version") != version or not m.get("url") or not m.get("signature") or not (m.get("size", 0) > 0):
    raise SystemExit("not a signed update manifest of " + version)
m["url"] = base + m["url"].rsplit("/", 1)[-1]
for d in m.get("deltas") or []:
    d["url"] = base + d["url"].rsplit("/", 1)[-1]
print(json.dumps(m, indent=2))' "$2" "https://github.com/$3/releases/download/voxt-v$2/"
    ;;
  beta-changelog)
    # MyGo signs an update only with notes under the exact version's heading, and a beta's version exists only in CI:
    # put a section for it above the first one, holding Unreleased's notes, else a line naming the commit.
    (($# == 3)) || usage
    [[ "$2" =~ ^[0-9]+\.[0-9]+\.[0-9]+-beta\.[0-9]{8}\.[0-9]+$ ]] || fail "'$2' is not a beta version"
    changelog="$(cat)"
    unreleased="$(awk '/^## /{f = index($0, "[Unreleased]") > 0; next} f' <<< "$changelog")"
    [[ "$unreleased" =~ [^[:space:]] ]] || unreleased="A beta of Voxt built from main at $3."
    # ENVIRON, not -v: awk would read backslashes in the notes as escapes.
    heading="## [$2]" notes="$unreleased" awk '
      !done && /^## / { print ENVIRON["heading"] "\n\n" ENVIRON["notes"] "\n"; done = 1 }
      { print }
      END { if (!done) print "\n" ENVIRON["heading"] "\n\n" ENVIRON["notes"] }
    ' <<< "$changelog"
    ;;
  notes)
    (($# == 1)) || usage
    notes_html en
    ;;
  notes-by-locale)
    (($# == 1)) || usage
    release_body="$(cat)"
    english_notes="$(notes_html en <<< "$release_body")"
    [[ -n "$english_notes" ]] || fail "release notes must include English content before the first level-two heading"
    chinese_notes="$(notes_html zh-Hans <<< "$release_body")"
    ENGLISH_NOTES="$english_notes" CHINESE_NOTES="$chinese_notes" json_python -c 'import json, os
payload = {"en": os.environ["ENGLISH_NOTES"]}
if os.environ["CHINESE_NOTES"]:
    payload["zh-Hans"] = os.environ["CHINESE_NOTES"]
print(json.dumps(payload, ensure_ascii=True, separators=(",", ":")))'
    ;;
  cask)
    (($# == 4)) || usage
    version="$2" sha256="$3" repo="$4"
    build_number "$version" >/dev/null
    [[ "$sha256" =~ ^[0-9a-f]{64}$ ]] || fail "'$sha256' is not a SHA-256"
    [[ "$repo" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]] || fail "'$repo' is not OWNER/REPO"
    # No auto_updates yet: brew-installed 2.0.x/2.1.0 cannot update
    # themselves, and auto_updates would exclude the cask from brew
    # upgrade. It returns once self-updating releases are widely
    # installed (the app then takes over from brew).
    cat <<CASK
cask "voxt" do
  version "$version"
  sha256 "$sha256"

  url "https://github.com/$repo/releases/download/voxt-v#{version}/$(zip_name '#{version}')"
  name "Voxt"
  desc "Voice input and translation menu bar app for macOS"
  homepage "https://github.com/$repo/tree/main/Voxt"

  livecheck do
    url :url
    regex(/^voxt-v(\d+(?:\.\d+)+)$/i)
    strategy :github_releases
  end

  depends_on arch: :arm64
  depends_on macos: :sequoia

  app "Voxt.app"
end
CASK
    ;;
  *) usage ;;
esac
