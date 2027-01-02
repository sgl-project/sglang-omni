package main

import (
	"encoding/json"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strings"
	"testing"
)

func TestStableBehaviorTestsRunBeforeVersionRewrite(t *testing.T) {
	b, err := os.ReadFile("../.github/workflows/voxt-release.yaml")
	if err != nil {
		t.Fatal(err)
	}
	workflow := strings.ReplaceAll(string(b), "\r\n", "\n")
	resolveStep := strings.Index(workflow, "      - name: Resolve the version\n")
	behaviorStep := strings.Index(workflow, "      - name: Stable behavior regression tests\n")
	if resolveStep < 0 || behaviorStep < 0 {
		t.Fatal("stable release workflow must keep its version and behavior test steps")
	}
	if behaviorStep > resolveStep {
		t.Error("stable behavior tests must run before Resolve the version rewrites mygo.json")
	}
	behavior := workflow[behaviorStep:]
	behavior = behavior[:strings.Index(behavior[1:], "      - name: ")+1]
	if !strings.Contains(behavior, "TMPDIR: ${{ runner.temp }}") {
		t.Error("stable behavior tests must run with a short TMPDIR: the runner's leaves the socket tests' paths a few bytes under macOS's limit")
	}
	if !strings.Contains(behavior, "github.event_name == 'pull_request'") {
		t.Error("release pull requests must run the behavior tests before their first unsigned build")
	}
}

const (
	publishedStableVersion = "2.2.0"
	latestBetaDownloadURL  = "https://github.com/sgl-project/sglang-omni/releases/download/voxt-beta-latest/Voxt-beta-arm64.dmg"
)

// TestRollingBetaReleaseWorkflow: docs and READMEs point Download Voxt Beta
// straight at voxt-beta-latest/Voxt-beta-arm64.dmg, so Voxt Release must run
// scripts/update-rolling-beta.sh after the beta feed check passes without
// letting KEEP_BETAS pruning touch voxt-beta-latest.
func TestRollingBetaReleaseWorkflow(t *testing.T) {
	b, err := os.ReadFile("../.github/workflows/voxt-release.yaml")
	if err != nil {
		t.Fatal(err)
	}
	workflow := strings.ReplaceAll(string(b), "\r\n", "\n")
	checkStep := strings.Index(workflow, "      - name: Check that the beta feed offers this beta\n")
	rollingStep := strings.Index(workflow, "      - name: Update the rolling voxt-beta-latest release\n")
	if checkStep < 0 || rollingStep < 0 {
		t.Fatal("voxt-release.yaml must check the beta feed and update the rolling voxt-beta-latest release")
	}
	if rollingStep < checkStep {
		t.Error("voxt-beta-latest must be updated only after the beta feed check passes")
	}
	step := workflow[rollingStep:]
	if next := strings.Index(step[1:], "      - name: "); next >= 0 {
		step = step[:next+1]
	}
	for _, want := range []string{
		`scripts/update-rolling-beta.sh "$VERSION" "$GITHUB_SHA" "$GITHUB_REPOSITORY" "$ARTIFACTS_DIR"`,
		"if: env.IS_BETA == 'true' && env.IS_SIGNED == 'true' && github.ref == 'refs/heads/main'",
	} {
		if !strings.Contains(step, want) {
			t.Errorf("rolling beta release step lacks %q", want)
		}
	}
	if !strings.Contains(workflow, `test("^voxt-v[0-9]+\\.[0-9]+\\.[0-9]+-beta\\.[0-9]{8}\\.[0-9]+$")`) {
		t.Error("KEEP_BETAS pruning must match only versioned voxt-v* beta tags, never voxt-beta-latest")
	}
}

// TestUpdateRollingBetaScript executes scripts/update-rolling-beta.sh against
// a stubbed gh CLI to verify safe asset swapping, draft recovery, tag
// stability, and non-404 error handling.
func TestUpdateRollingBetaScript(t *testing.T) {
	const (
		version = "2.2.1-beta.20270101.42"
		sha     = "0123456789abcdef0123456789abcdef01234567"
		repo    = "sgl-project/sglang-omni"
	)
	stubScript := `#!/usr/bin/env bash
set -euo pipefail
log="$STUB_LOG"
printf '%s\n' "$*" >> "$log"
cmd="${1:-}"
sub="${2:-}"
if [[ "$cmd" == "release" && "$sub" == "view" ]]; then
  case "$STUB_MODE" in
    missing)
      echo "release not found" >&2
      exit 1
      ;;
    error)
      echo "HTTP 502: Bad Gateway" >&2
      exit 1
      ;;
    existing)
      echo '{"databaseId":123,"isDraft":false}'
      exit 0
      ;;
    draft)
      echo '{"databaseId":456,"isDraft":true}'
      exit 0
      ;;
  esac
fi
if [[ "$cmd" == "release" && "$sub" == "upload" ]]; then
  if [[ "${STUB_UPLOAD_FAIL:-0}" == "1" ]]; then
    echo "upload interrupted" >&2
    exit 1
  fi
  for arg in "$@"; do
    if [[ "$arg" == *.sha256 && -f "$arg" ]]; then
      cp "$arg" "$STUB_SHA_CAPTURE"
    fi
  done
  exit 0
fi
if [[ "$cmd" == "api" && "$sub" == repos/*/releases/*/assets* ]]; then
  printf '%s\n' "$STUB_ASSETS_JSON"
  exit 0
fi
exit 0
`
	runCase := func(t *testing.T, mode, assetsJSON string, uploadFail bool) (string, string, string, error) {
		t.Helper()
		tmp := t.TempDir()
		binDir := filepath.Join(tmp, "bin")
		if err := os.Mkdir(binDir, 0o755); err != nil {
			t.Fatal(err)
		}
		ghPath := filepath.Join(binDir, "gh")
		if err := os.WriteFile(ghPath, []byte(stubScript), 0o755); err != nil {
			t.Fatal(err)
		}
		artifacts := filepath.Join(tmp, "artifacts")
		if err := os.Mkdir(artifacts, 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(artifacts, "Voxt-"+version+"-arm64.dmg"), []byte("dmg-bytes"), 0o644); err != nil {
			t.Fatal(err)
		}
		logPath := filepath.Join(tmp, "gh.log")
		shaCapture := filepath.Join(tmp, "uploaded.sha256")
		cmd := exec.Command("bash", "scripts/update-rolling-beta.sh", version, sha, repo, artifacts)
		failVal := "0"
		if uploadFail {
			failVal = "1"
		}
		cmd.Env = append(os.Environ(),
			"PATH="+binDir+string(os.PathListSeparator)+os.Getenv("PATH"),
			"STUB_MODE="+mode,
			"STUB_LOG="+logPath,
			"STUB_SHA_CAPTURE="+shaCapture,
			"STUB_ASSETS_JSON="+assetsJSON,
			"STUB_UPLOAD_FAIL="+failVal,
		)
		out, err := cmd.CombinedOutput()
		logBytes, _ := os.ReadFile(logPath)
		shaBytes, _ := os.ReadFile(shaCapture)
		return string(logBytes), string(out), string(shaBytes), err
	}

	t.Run("first run creates draft then publishes", func(t *testing.T) {
		logText, out, _, err := runCase(t, "missing", "[]", false)
		if err != nil {
			t.Fatalf("unexpected error: %v\noutput: %s\nlog:\n%s", err, out, logText)
		}
		createIdx := strings.Index(logText, "release create voxt-beta-latest ")
		editIdx := strings.Index(logText, "release edit voxt-beta-latest ")
		if createIdx < 0 || editIdx < createIdx {
			t.Fatalf("expected create before edit:\n%s", logText)
		}
		if !strings.Contains(logText, "--draft --prerelease --latest=false") {
			t.Errorf("first run must create as draft prerelease:\n%s", logText)
		}
		if !strings.Contains(logText, "--draft=false --prerelease --latest=false --target "+sha) {
			t.Errorf("first run must publish with --draft=false --target:\n%s", logText)
		}
		if strings.Contains(logText, "git/refs/tags") {
			t.Errorf("must not move the git tag:\n%s", logText)
		}
	})

	t.Run("existing release swaps temp assets without clobbering live DMG", func(t *testing.T) {
		assets := `[
			{"id":10,"name":"Voxt-beta-arm64.dmg","state":"uploaded"},
			{"id":11,"name":"Voxt-beta-arm64.dmg.sha256","state":"uploaded"},
			{"id":12,"name":"Voxt-beta-arm64.tmp-old.dmg","state":"uploaded"},
			{"id":20,"name":"Voxt-beta-arm64.tmp-` + version + `.dmg","state":"uploaded"},
			{"id":21,"name":"Voxt-beta-arm64.tmp-` + version + `.dmg.sha256","state":"uploaded"}
		]`
		logText, out, shaText, err := runCase(t, "existing", assets, false)
		if err != nil {
			t.Fatalf("unexpected error: %v\noutput: %s\nlog:\n%s", err, out, logText)
		}
		uploadIdx := strings.Index(logText, "release upload voxt-beta-latest ")
		delShaIdx := strings.Index(logText, "api -X DELETE repos/"+repo+"/releases/assets/11")
		patchShaIdx := strings.Index(logText, "api -X PATCH repos/"+repo+"/releases/assets/21 -f name=Voxt-beta-arm64.dmg.sha256")
		delDmgIdx := strings.Index(logText, "api -X DELETE repos/"+repo+"/releases/assets/10")
		patchDmgIdx := strings.Index(logText, "api -X PATCH repos/"+repo+"/releases/assets/20 -f name=Voxt-beta-arm64.dmg")
		delStaleIdx := strings.Index(logText, "api -X DELETE repos/"+repo+"/releases/assets/12")
		if uploadIdx < 0 || delShaIdx <= uploadIdx || patchShaIdx <= delShaIdx || delDmgIdx <= patchShaIdx || patchDmgIdx <= delDmgIdx || delStaleIdx < 0 {
			t.Fatalf("unexpected swap sequence:\n%s", logText)
		}
		if !strings.Contains(logText, "Voxt-beta-arm64.tmp-"+version+".dmg") || !strings.Contains(logText, "Voxt-beta-arm64.tmp-"+version+".dmg.sha256") {
			t.Errorf("must upload under temporary names:\n%s", logText)
		}
		if strings.Contains(logText, "git/refs/tags") {
			t.Errorf("must not move the git tag:\n%s", logText)
		}
		if !strings.Contains(shaText, "Voxt-beta-arm64.dmg") || strings.Contains(shaText, ".tmp-") {
			t.Errorf("checksum file must name Voxt-beta-arm64.dmg, got %q", shaText)
		}
		if !strings.Contains(logText, "release edit voxt-beta-latest --repo "+repo+" --draft=false --prerelease --latest=false --target "+sha) {
			t.Errorf("must edit with --draft=false --target:\n%s", logText)
		}
	})

	t.Run("recovers leftover draft without moving tag", func(t *testing.T) {
		assets := `[
			{"id":30,"name":"Voxt-beta-arm64.dmg","state":"uploaded"},
			{"id":40,"name":"Voxt-beta-arm64.tmp-` + version + `.dmg","state":"uploaded"},
			{"id":41,"name":"Voxt-beta-arm64.tmp-` + version + `.dmg.sha256","state":"uploaded"}
		]`
		logText, out, _, err := runCase(t, "draft", assets, false)
		if err != nil {
			t.Fatalf("unexpected error: %v\noutput: %s\nlog:\n%s", err, out, logText)
		}
		if strings.Contains(logText, "release create") {
			t.Errorf("must reuse leftover draft instead of creating:\n%s", logText)
		}
		if strings.Contains(logText, "git/refs/tags") {
			t.Errorf("must not patch a non-existent draft tag:\n%s", logText)
		}
		if !strings.Contains(logText, "--draft=false --prerelease --latest=false --target "+sha) {
			t.Errorf("must publish leftover draft:\n%s", logText)
		}
	})

	t.Run("fails loudly on non-404 view error", func(t *testing.T) {
		logText, out, _, err := runCase(t, "error", "[]", false)
		if err == nil {
			t.Fatalf("expected failure on HTTP 502\nlog:\n%s", logText)
		}
		if !strings.Contains(out, "HTTP 502: Bad Gateway") {
			t.Errorf("must preserve original stderr, got %q", out)
		}
		if strings.Contains(logText, "release create") {
			t.Errorf("must not fall back to release create on non-404:\n%s", logText)
		}
	})

	t.Run("leaves live asset untouched when temp upload fails", func(t *testing.T) {
		assets := `[{"id":10,"name":"Voxt-beta-arm64.dmg","state":"uploaded"}]`
		logText, _, _, err := runCase(t, "existing", assets, true)
		if err == nil {
			t.Fatalf("expected failure when upload fails\nlog:\n%s", logText)
		}
		if strings.Contains(logText, "DELETE") || strings.Contains(logText, "PATCH") || strings.Contains(logText, "release edit") {
			t.Errorf("must not delete, rename, or edit when upload fails:\n%s", logText)
		}
	})
}

// TestCheckRollingBeta: after the rolling release is updated, Voxt Release
// downloads the link of the docs and fails on a 404 or on another file.
func TestCheckRollingBeta(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the release runs on macOS")
	}
	b, err := os.ReadFile("../.github/workflows/voxt-release.yaml")
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"        id: rolling_beta\n",
		"        if: ${{ !cancelled() && steps.rolling_beta.outcome == 'success' }}\n" +
			`        run: scripts/check-rolling-beta.sh "$GITHUB_REPOSITORY" "$ARTIFACTS_DIR/Voxt-$VERSION-arm64.dmg"`,
	} {
		if !strings.Contains(strings.ReplaceAll(string(b), "\r\n", "\n"), want) {
			t.Errorf("voxt-release.yaml lacks %q", want)
		}
	}

	tmp := t.TempDir()
	dmg := filepath.Join(tmp, "Voxt-2.2.1-arm64.dmg")
	// A curl that answers with the next line of $ANSWERS, the last one over and
	// over. "404" is a missing file: with -f it fails, without it the error page
	// is saved.
	curl := `#!/usr/bin/env bash
fails=false
while (($#)); do
  case "$1" in
    -o) out="$2"; shift ;;
    https://*) echo "$1" >> "$ASKED" ;;
    -*f*) [[ "$1" == --* ]] || fails=true ;;
  esac
  shift
done
n=$(wc -l < "$ASKED")
answer="$(sed -n "$((n))p" "$ANSWERS")"
[[ -n "$answer" ]] || answer="$(tail -n 1 "$ANSWERS")"
[[ "$answer" == 404 && "$fails" == true ]] && exit 22
printf %s "$answer" > "$out"
`
	for name, data := range map[string]string{dmg: "this beta", filepath.Join(tmp, "curl"): curl, filepath.Join(tmp, "sleep"): "#!/bin/sh\n"} {
		if err := os.WriteFile(name, []byte(data), 0o755); err != nil {
			t.Fatal(err)
		}
	}
	for _, c := range []struct {
		name, answers, says string
		asks                int
	}{
		{"this beta", "this beta", "downloads Voxt-2.2.1-arm64.dmg", 1},
		{"a 404 for a moment", "404\n404\nthis beta", "downloads Voxt-2.2.1-arm64.dmg", 3},
		{"the older beta for a moment", "the beta before\nthe beta before\nthis beta", "downloads Voxt-2.2.1-arm64.dmg", 3},
		{"the older beta", "the beta before", "gives another file", 5},
		{"404", "404", "does not download", 5},
	} {
		asked, answers := filepath.Join(tmp, c.name+".asked"), filepath.Join(tmp, c.name+".answers")
		if err := os.WriteFile(answers, []byte(c.answers+"\n"), 0o644); err != nil {
			t.Fatal(err)
		}
		cmd := exec.Command("bash", "scripts/check-rolling-beta.sh", "sgl-project/sglang-omni", dmg)
		cmd.Env = append(os.Environ(), "PATH="+tmp+string(os.PathListSeparator)+os.Getenv("PATH"), "ANSWERS="+answers, "ASKED="+asked)
		out, err := cmd.CombinedOutput()
		if (err == nil) != strings.HasPrefix(c.says, "downloads") || !strings.Contains(string(out), c.says) {
			t.Errorf("%s: %v %s", c.name, err, out)
		}
		urls, err := os.ReadFile(asked)
		if want := strings.Repeat(latestBetaDownloadURL+"\n", c.asks); string(urls) != want {
			t.Errorf("%s: asked for %q (%v), want %d times", c.name, urls, err, c.asks)
		}
	}
}

// TestDownloadLinks: every Voxt 2 download link in the docs downloads the
// latest published disk image in one click, not a release page or a release
// search (GitHub's search did not list the newest releases). The published
// version can lag mygo.json while the next release is being built. Pages with
// a Beta route may link to the rolling beta DMG or the releases listing (never
// a fixed Actions artifact or a pruned versioned beta tag), and the badge
// pages must point [beta-download] directly at the rolling beta DMG. The
// tutorials' install steps may also name the stable release page for a
// download that does not start.
func TestDownloadLinks(t *testing.T) {
	link := regexp.MustCompile(`https://github\.com/sgl-project/sglang-omni/releases[^\s)\]>"]*`)
	artifact := regexp.MustCompile(`https://github\.com/sgl-project/sglang-omni/actions/(?:runs/[0-9]+(?:/artifacts/[0-9]+|#artifacts)|suites/[0-9]+/artifacts/[0-9]+|artifacts/[0-9]+)`)
	versionedBeta := regexp.MustCompile(`https://github\.com/sgl-project/sglang-omni/releases/(?:download|tag)/voxt-v[0-9.]+-beta\.[^\s)\]>"]*`)
	dmg := regexp.MustCompile(`^https://github\.com/sgl-project/sglang-omni/releases/download/voxt-v([0-9.]+)/Voxt-([0-9.]+?)(-arm64)?\.dmg$`)
	tag := regexp.MustCompile(`^https://github\.com/sgl-project/sglang-omni/releases/tag/voxt-v([0-9.]+)$`)
	visibleDmg := regexp.MustCompile("\\[`?(Voxt-([0-9.]+)-arm64\\.dmg)`?\\]\\[download\\]")
	want := "https://github.com/sgl-project/sglang-omni/releases/download/voxt-v" + publishedStableVersion + "/Voxt-" + publishedStableVersion + "-arm64.dmg"
	files := []struct {
		path      string
		tagPage   bool
		betaPage  bool
		betaBadge bool
	}{
		{"../README.md", false, false, false},
		{"README.md", false, true, true},
		{"README.zh-CN.md", false, true, true},
		{"../docs/get_started/voxt.md", false, true, true},
		{"../docs/get_started/voxt-tutorials/start.md", true, true, false},
		{"../docs/get_started/voxt-tutorials/en/start.md", true, true, false},
	}
	// A pull request that changes only a tutorial page still runs this test.
	ci, err := os.ReadFile("../.github/workflows/voxtnew-ci.yaml")
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(ci), `- "docs/get_started/voxt-tutorials/**"`) {
		t.Error("Voxt CI does not run for docs/get_started/voxt-tutorials/**")
	}
	for _, f := range files {
		file := f.path
		b, err := os.ReadFile(file)
		if err != nil {
			t.Fatal(err)
		}
		text := string(b)
		for _, m := range visibleDmg.FindAllStringSubmatch(text, -1) {
			if m[2] != publishedStableVersion {
				t.Errorf("%s: visible link text %s does not match [download] %s", file, m[1], want)
			}
		}
		for _, u := range artifact.FindAllString(text, -1) {
			t.Errorf("%s: %s hardcodes a GitHub Actions artifact (expires after 14 days and requires sign-in); use %s or the voxt-beta.yaml workflow", file, u, latestBetaDownloadURL)
		}
		for _, u := range versionedBeta.FindAllString(text, -1) {
			t.Errorf("%s: %s hardcodes a versioned beta prerelease (pruned by KEEP_BETAS); use %s or https://github.com/sgl-project/sglang-omni/releases", file, u, latestBetaDownloadURL)
		}
		found := false
		foundBeta := false
		for _, u := range link.FindAllString(text, -1) {
			if f.betaPage && u == latestBetaDownloadURL {
				foundBeta = true
				continue
			}
			// Beta pages may link to the releases listing for release notes or
			// recent builds alongside the direct rolling beta DMG link.
			// The news in ../README.md links the SGLive beta the same way.
			if (f.betaPage || file == "../README.md") && u == "https://github.com/sgl-project/sglang-omni/releases" {
				continue
			}
			if tm := tag.FindStringSubmatch(u); f.tagPage && tm != nil {
				if tm[1] != publishedStableVersion {
					t.Errorf("%s: %s, want the release page of %s", file, u, publishedStableVersion)
				}
				continue
			}
			m := dmg.FindStringSubmatch(u)
			switch {
			case m == nil:
				t.Errorf("%s: %s is not a disk image download", file, u)
			case m[1] != m[2]:
				t.Errorf("%s: %s: the file's version is not the tag's", file, u)
			case m[1][0] == '1': // Voxt 1.x, for going back
			case u != want:
				t.Errorf("%s: %s, want %s", file, u, want)
			default:
				found = true
			}
		}
		if !found {
			t.Errorf("%s: no download link for Voxt %s", file, publishedStableVersion)
		}
		if f.betaBadge && !foundBeta {
			t.Errorf("%s: no direct beta download link %s", file, latestBetaDownloadURL)
		}
		if f.betaBadge && !strings.Contains(text, "[beta-download]: "+latestBetaDownloadURL) {
			t.Errorf("%s: [beta-download] must point to %s", file, latestBetaDownloadURL)
		}
	}
}

// TestTutorialBetaGuidance: the tutorials' Beta route tracks the release in
// mygo.json. Betas of a 2.1.3 cycle are 2.1.3-beta.* (the page once named a
// 2.1.4 series that does not exist, and froze Beta #40 of the 2.0.3 cycle as
// "the newest" long after its artifact expired). A Beta updates itself
// through GitHub releases since 2.1.3, so the page must not say it cannot.
func TestTutorialBetaGuidance(t *testing.T) {
	var cfg struct{ Version string }
	b, err := os.ReadFile("mygo.json")
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &cfg); err != nil {
		t.Fatal(err)
	}
	series := regexp.MustCompile(`[0-9]+\.[0-9]+\.[0-9]+-beta\.`)
	files := []struct {
		path, newest, noSelfUpdate, selfUpdate string
	}{
		{"../docs/get_started/voxt-tutorials/en/start.md", "The newest is **Voxt Beta", "does not update itself", "Check for Updates"},
		{"../docs/get_started/voxt-tutorials/start.md", "当前最新的是 **Voxt Beta", "不会自己更新", "检查更新"},
	}
	for _, f := range files {
		b, err := os.ReadFile(f.path)
		if err != nil {
			t.Fatal(err)
		}
		text := string(b)
		for _, m := range series.FindAllString(text, -1) {
			if !strings.HasPrefix(m, cfg.Version+"-beta.") {
				t.Errorf("%s: beta series %s, want %s-beta.*", f.path, m, cfg.Version)
			}
		}
		if strings.Contains(text, f.newest) {
			t.Errorf("%s: freezes one build as the newest Beta; name the current build with its date instead", f.path)
		}
		if strings.Contains(text, f.noSelfUpdate) {
			t.Errorf("%s: a Beta updates itself through GitHub releases since %s", f.path, cfg.Version)
		}
		if !strings.Contains(text, f.selfUpdate) {
			t.Errorf("%s: the Beta route must say a Beta updates itself (%s)", f.path, f.selfUpdate)
		}
	}
}
