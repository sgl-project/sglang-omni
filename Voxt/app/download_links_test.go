package main

import (
	"encoding/json"
	"os"
	"regexp"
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
// straight at voxt-beta-latest/Voxt-beta-arm64.dmg, so Voxt Release must keep
// updating that rolling prerelease after the beta feed check passes without
// touching the voxt-v* namespace used by update feeds and KEEP_BETAS pruning.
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
		"Voxt-beta-arm64.dmg",
		"voxt-beta-latest",
		"--prerelease --latest=false",
		"--clobber",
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
