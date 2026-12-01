package main

// scripts/homebrew-cask.sh writes the Homebrew cask of a stable release
// (Casks/voxt.rb of the zhaochenyang20/voxt tap), and
// the tap's Bump Voxt workflow (release/homebrew-tap) runs it for each stable release.
// The cask must offer the release's own disk image, follow only stable
// voxt-v tags and leave updates to the app. Runs on Linux: the script is bash.

import (
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
)

const caskSHA = "df760280097fbe1b4a61d4366f49cff296d91089fa572230de9806a153aa4ec6"

func runHomebrewCask(t *testing.T, version, sha256File, digest string) (string, error) {
	t.Helper()
	path := filepath.Join(t.TempDir(), "Voxt.dmg.sha256")
	if err := os.WriteFile(path, []byte(sha256File), 0o644); err != nil {
		t.Fatal(err)
	}
	out, err := exec.Command("bash", "scripts/homebrew-cask.sh", version, path, digest).Output()
	return string(out), err
}

func TestHomebrewCaskOffersTheReleaseDiskImage(t *testing.T) {
	cask, err := runHomebrewCask(t, "2.1.4", caskSHA+"  Voxt-2.1.4-arm64.dmg\n", "sha256:"+caskSHA)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		`cask "voxt" do`,
		`version "2.1.4"`,
		`sha256 "` + caskSHA + `"`,
		`url "https://github.com/sgl-project/sglang-omni/releases/download/voxt-v#{version}/Voxt-#{version}-arm64.dmg"`,
		"auto_updates true",
		"depends_on arch: :arm64",
		"depends_on macos: :sequoia",
		`app "Voxt.app"`,
		"strategy :github_releases",
		`"~/Library/Application Support/VoxtNew",`,
	} {
		if !strings.Contains(cask, want) {
			t.Errorf("the cask has no %q:\n%s", want, cask)
		}
	}
	if strings.Contains(cask, "SGLang Omni") {
		t.Error("zap removes the speech models other apps share")
	}

	m := regexp.MustCompile(`regex\(/(.+)/i\)`).FindStringSubmatch(cask)
	if m == nil {
		t.Fatalf("the cask has no livecheck regex:\n%s", cask)
	}
	tags := regexp.MustCompile("(?i)" + m[1])
	for tag, stable := range map[string]bool{
		"voxt-v2.1.4":                   true,
		"voxt-v10.0.0":                  true,
		"voxt-v2.1.5-beta.20261126.144": false,
		"voxt-v2.1.5-nightly.20261127":  false,
		"v0.2.0":                        false,
		"omni-v2.2.0":                   false,
	} {
		if tags.MatchString(tag) != stable {
			t.Errorf("livecheck takes %s: %v, want %v", tag, !stable, stable)
		}
	}
}

func TestHomebrewCaskRefusesWhatIsNotTheRelease(t *testing.T) {
	other := strings.Repeat("0", 64)
	for name, c := range map[string]struct{ version, file, digest string }{
		"a beta":                     {"2.1.5-beta.20261126.144", caskSHA + "  Voxt-2.1.5-beta.20261126.144-arm64.dmg\n", "sha256:" + caskSHA},
		"another digest on GitHub":   {"2.1.4", caskSHA + "  Voxt-2.1.4-arm64.dmg\n", "sha256:" + other},
		"no digest on GitHub":        {"2.1.4", caskSHA + "  Voxt-2.1.4-arm64.dmg\n", ""},
		"the sum of another file":    {"2.1.4", caskSHA + "  Voxt-2.1.4-macOS.zip\n", "sha256:" + caskSHA},
		"the sum of another version": {"2.1.4", caskSHA + "  Voxt-2.1.3-arm64.dmg\n", "sha256:" + caskSHA},
		"an empty sum file":          {"2.1.4", "", "sha256:" + caskSHA},
	} {
		if out, err := runHomebrewCask(t, c.version, c.file, c.digest); err == nil {
			t.Errorf("%s: wrote a cask:\n%s", name, out)
		}
	}
}

func TestHomebrewAutoUpdatesDocumentation(t *testing.T) {
	for _, test := range []struct {
		name, path, old, want string
	}{
		{
			name: "English release note",
			path: "CHANGELOG.md",
			old:  "`brew upgrade` leaves it alone unless you pass `--greedy`",
			want: "the installed app bundle is older than the cask, `brew upgrade` upgrades it without `--greedy`",
		},
		{
			name: "Chinese release note",
			path: "CHANGELOG.md",
			old:  "`brew upgrade` 不会动它，除非加 `--greedy`",
			want: "已安装的 App 版本低于 cask 版本时，`brew upgrade` 不加 `--greedy` 也会升级它",
		},
		{
			name: "tap README",
			path: "release/homebrew-tap/README.md",
			old:  "`brew upgrade` leaves it alone unless you pass `--greedy`",
			want: "the installed app bundle is older than the cask, `brew upgrade` upgrades it without `--greedy`",
		},
		{
			name: "cask script comment",
			path: "scripts/homebrew-cask.sh",
			old:  "brew upgrade leaves an installed Voxt alone unless asked with --greedy.",
			want: "brew upgrade still replaces an older app bundle without --greedy.",
		},
	} {
		t.Run(test.name, func(t *testing.T) {
			data, err := os.ReadFile(test.path)
			if err != nil {
				t.Fatal(err)
			}
			text := string(data)
			if strings.Contains(text, test.old) {
				t.Errorf("%s still claims non-greedy upgrades never replace Voxt", test.path)
			}
			if !strings.Contains(text, test.want) {
				t.Errorf("%s does not describe the bundle-version-aware upgrade behavior", test.path)
			}
		})
	}
}

func TestHomebrewTapBumpsToStableReleases(t *testing.T) {
	data, err := os.ReadFile("release/homebrew-tap/.github/workflows/bump.yml")
	if err != nil {
		t.Fatal(err)
	}
	workflow := string(data)
	for _, want := range []string{
		"schedule:",
		`ln -s "$GITHUB_WORKSPACE" "$tap"`,
		"select(.draft == false and .prerelease == false",
		`test("^voxt-v[0-9]+\\.[0-9]+\\.[0-9]+$")`,
		"contents/Voxt/scripts/homebrew-cask.sh?ref=$TAG",
		`bash "$script" "$VERSION" "$RUNNER_TEMP/$dmg.sha256" "$digest" > Casks/voxt.rb`,
		"brew audit --cask --strict --online zhaochenyang20/voxt/voxt",
		`gh pr create --head "voxt-$VERSION"`,
	} {
		if !strings.Contains(workflow, want) {
			t.Errorf("the tap's bump.yml has no %q", want)
		}
	}
	if strings.Index(workflow, "brew audit") > strings.Index(workflow, "gh pr create") {
		t.Error("the tap's bump.yml opens the pull request before brew audit")
	}
	for _, banned := range []string{"secrets.", "git push --force", "git push -f", "git push origin main"} {
		if strings.Contains(workflow, banned) {
			t.Errorf("the tap's bump.yml has %q", banned)
		}
	}
}

func TestHomebrewTapReleaseSelection(t *testing.T) {
	data, err := os.ReadFile("release/homebrew-tap/.github/workflows/bump.yml")
	if err != nil {
		t.Fatal(err)
	}
	_, step, ok := strings.Cut(string(data), "      - name: Find a newer stable Voxt\n")
	if !ok {
		t.Fatal("the tap's bump.yml has no release-selection step")
	}
	step, _, _ = strings.Cut(step, "\n      - name:")
	_, script, ok := strings.Cut(step, "        run: |\n")
	if !ok {
		t.Fatal("the tap's release-selection step has no shell script")
	}
	lines := strings.Split(script, "\n")
	for i, line := range lines {
		lines[i] = strings.TrimPrefix(line, "          ")
	}
	script = strings.Join(lines, "\n")

	const localGH = `#!/bin/bash
set -euo pipefail
if [[ "${1:-}" == "api" && "${2:-}" == "repos/sgl-project/sglang-omni/releases?per_page=100" ]]; then
  printf '%s\n' "$FIXTURE_RELEASES" | jq -r "$4"
elif [[ "${1:-} ${2:-}" == "pr list" ]]; then
  if [[ "$4" == "voxt-$FIXTURE_EXISTING_PR" ]]; then
    printf '%s\n' '[{"number":123}]' | jq -r "${@: -1}"
  else
    printf '%s\n' '[]' | jq -r "${@: -1}"
  fi
else
  printf 'unexpected gh call: %s\n' "$*" >&2
  exit 1
fi
`
	runSelection := func(t *testing.T, current, releases, existingPR string) (string, string, error) {
		t.Helper()
		dir := t.TempDir()
		for _, subdirectory := range []string{"Casks", "bin"} {
			if err := os.Mkdir(filepath.Join(dir, subdirectory), 0o755); err != nil {
				t.Fatal(err)
			}
		}
		cask := "cask \"voxt\" do\n  version \"" + current + "\"\nend\n"
		if err := os.WriteFile(filepath.Join(dir, "Casks", "voxt.rb"), []byte(cask), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "bin", "gh"), []byte(localGH), 0o755); err != nil {
			t.Fatal(err)
		}
		outputPath := filepath.Join(dir, "github-output")
		if err := os.WriteFile(outputPath, nil, 0o644); err != nil {
			t.Fatal(err)
		}
		command := exec.Command("bash", "-c", script)
		command.Dir = dir
		command.Env = append(os.Environ(),
			"SOURCE=sgl-project/sglang-omni",
			"GITHUB_OUTPUT="+outputPath,
			"PATH="+filepath.Join(dir, "bin")+":"+os.Getenv("PATH"),
			"FIXTURE_RELEASES="+releases,
			"FIXTURE_EXISTING_PR="+existingPR,
		)
		log, err := command.CombinedOutput()
		output, readErr := os.ReadFile(outputPath)
		if readErr != nil {
			t.Fatal(readErr)
		}
		return string(output), string(log), err
	}

	stable210 := `[{"tag_name":"voxt-v2.1.10","draft":false,"prerelease":false}]`
	for name, test := range map[string]struct {
		current, releases, existingPR, wantOutput, wantLog string
		wantError                                          bool
	}{
		"a newer stable release": {
			current: "2.1.9", releases: stable210,
			wantOutput: "tag=voxt-v2.1.10\nversion=2.1.10\n",
		},
		"the same stable release": {
			current: "2.1.4", releases: `[{"tag_name":"voxt-v2.1.4","draft":false,"prerelease":false}]`,
		},
		"only a beta release": {
			current: "2.1.4", releases: `[{"tag_name":"voxt-v2.1.5-beta.1","draft":false,"prerelease":true}]`,
			wantLog: "has no stable voxt-v release", wantError: true,
		},
		"an existing pull request": {
			current: "2.1.9", releases: stable210, existingPR: "2.1.10",
		},
		"the newest stable release was withdrawn": {
			current:  "2.1.4",
			releases: `[{"tag_name":"voxt-v2.1.3","draft":false,"prerelease":false},{"tag_name":"voxt-v2.1.5-beta.1","draft":false,"prerelease":true}]`,
		},
	} {
		t.Run(name, func(t *testing.T) {
			for attempt := 1; attempt <= 2; attempt++ {
				output, log, err := runSelection(t, test.current, test.releases, test.existingPR)
				if (err != nil) != test.wantError {
					t.Fatalf("attempt %d: error = %v, wantError %v; log:\n%s", attempt, err, test.wantError, log)
				}
				if test.wantLog != "" && !strings.Contains(log, test.wantLog) {
					t.Errorf("attempt %d: log has no %q:\n%s", attempt, test.wantLog, log)
				}
				if output != test.wantOutput {
					t.Errorf("attempt %d: output = %q, want %q; log:\n%s", attempt, output, test.wantOutput, log)
				}
			}
		})
	}
}
