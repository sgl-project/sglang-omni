package main

import (
	"context"
	"encoding/json"
	"net/http"
	"os"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

func installerFixture(t *testing.T, version string) ghRelease {
	t.Helper()
	tag := "voxt-win-v" + version
	name := "Voxt-" + version + "-windows-amd64-setup.exe"
	url := projectWeb + "/releases/download/" + tag + "/" + name
	b, err := json.Marshal(map[string]any{"tag_name": tag, "prerelease": strings.Contains(version, "-beta."), "assets": []map[string]string{
		{"name": name, "browser_download_url": url, "digest": "sha256:" + strings.Repeat("3d", 32)},
		{"name": name + ".sha256", "browser_download_url": url + ".sha256"},
	}})
	if err != nil {
		t.Fatal(err)
	}
	var r ghRelease
	if err = json.Unmarshal(b, &r); err != nil {
		t.Fatal(err)
	}
	return r
}

func TestPreviewBuildInformation(t *testing.T) {
	const version = "2.2.1-beta.20261231.1"
	const date = "2026-12-31"
	revision := strings.Repeat("ac90", 10)
	state := updatesViewState{}
	state.setPreviewBuild(version, revision, date)
	if state.PreviewCopy != "" || state.PreviewRelease != "" {
		t.Fatal("regular builds must not show Preview links")
	}
	state.Preview = true
	state.setPreviewBuild(version, "", "")
	if state.PreviewRelease != "" {
		t.Fatal("unstamped development build has a release link")
	}
	state.setPreviewBuild(version, revision, date)
	if state.PreviewCopy != "Voxt Preview "+version+"\nWindows x64\n"+date+" UTC\n"+revision ||
		state.PreviewSummary != "Windows Preview · x64 · "+date+" UTC · "+revision[:9] ||
		state.PreviewRelease != projectWeb+"/releases/tag/voxt-win-preview-v"+version {
		t.Fatalf("inconsistent Preview build metadata: %+v", state)
	}
}

func TestWindowsReleaseChannel(t *testing.T) {
	stable := installerFixture(t, "2.2.0")
	beta := installerFixture(t, "2.2.1-beta.20261224.4")
	mac := ghRelease{Tag: "voxt-v8.1.0", Page: projectWeb + "/releases/tag/voxt-v8.1.0"}
	preview := installerFixture(t, "9.9.9-beta.20261231.1")
	preview.Tag = "voxt-win-preview-v9.9.9-beta.20261231.1"
	list := []ghRelease{mac, stable, beta, preview}
	for _, tc := range []struct {
		platform string
		beta     bool
		want     string
	}{
		{"windows", false, "2.2.0"}, {"windows", true, "2.2.1-beta.20261224.4"}, {"darwin", true, "8.1.0"}, {"linux", true, ""},
	} {
		got, _, found := newestRelease(list, tc.platform, tc.beta)
		if got.Version != tc.want || found != (tc.want != "") {
			t.Fatalf("%+v: %+v", tc, got)
		}
		if tc.platform == "windows" && (!strings.HasSuffix(got.Download, tc.want+"-windows-amd64-setup.exe") || got.SHA256 != strings.Repeat("3d", 32)) {
			t.Errorf("installer: %+v", got)
		}
	}
	for _, change := range []func(*ghRelease){
		func(r *ghRelease) { r.Draft = true },
		func(r *ghRelease) { r.Assets = r.Assets[:1] },
		func(r *ghRelease) { r.Assets[0].Name += ".dmg" },
		func(r *ghRelease) { r.Assets[0].Digest = "sha256:invalid" },
		func(r *ghRelease) { r.Assets[0].URL = "https://example.invalid/" + r.Assets[0].Name },
		func(r *ghRelease) { r.Assets[1].URL += "?mirror" },
		func(r *ghRelease) { r.Tag = "voxt-win-v2.2.1-beta.7x" },
	} {
		broken := installerFixture(t, "9.0.0")
		change(&broken)
		got, _, found := newestRelease(append(list, broken), "windows", false)
		if !found || got.Version != "2.2.0" {
			t.Fatalf("wrong or incomplete package offered: %+v", got)
		}
	}
	if _, ok := parseVersion("2.2.1-beta." + strings.Repeat("9", 50)); ok {
		t.Fatal("overflowed build number accepted")
	}
	raw, err := json.Marshal(list)
	if err != nil {
		t.Fatal(err)
	}
	srv := &ghServer{list: string(raw), etag: `"windows"`}
	r := newReleaseUpdates("windows", settings.NewMemory(), srv.start(t), "2.2.0", nil)
	for _, pre := range []bool{false, true, false, true} {
		r.SetPrereleases(pre)
		got, newer, err := r.check(context.Background(), &http.Client{})
		if err != nil || newer != pre || !strings.HasSuffix(got.Download, ".exe") {
			t.Fatalf("beta %t: %+v %v", pre, got, err)
		}
	}
	if header := srv.last().Header.Get("If-None-Match"); header != srv.etag {
		t.Errorf("ETag %q", header)
	}
}

func TestWindowsReleaseLive(t *testing.T) {
	if os.Getenv("VOXTNEW_LIVE_RELEASES") == "" {
		t.Skip("set VOXTNEW_LIVE_RELEASES=1 to ask api.github.com")
	}
	r := newReleaseUpdates("windows", settings.NewMemory(), releasesURL, "2.0.3", nil)
	r.SetPrereleases(true)
	rel, newer, err := r.check(t.Context(), &http.Client{Timeout: releaseTimeout})
	if err != nil || !newer || len(rel.SHA256) != 64 || !strings.HasSuffix(rel.Download, "-windows-amd64-setup.exe") {
		t.Fatalf("no verified release asset: %+v %v", rel, err)
	}
	t.Logf("Windows %s, SHA-256 %s", rel.Version, rel.SHA256)
}

func platformDownloadHint() string {
	if runtime.GOOS == "windows" {
		return "Download gets the Windows installer from GitHub."
	}
	return "Download gets it from GitHub."
}

func TestWindowsInstallerDialog(t *testing.T) {
	release := installerFixture(t, "2.0.4")
	raw, err := json.Marshal([]ghRelease{release})
	if err != nil {
		t.Fatal(err)
	}
	srv := &ghServer{list: string(raw)}
	a, _, tt := newTestApp(t)
	got := opened(t)
	a.upd = newReleaseUpdates("windows", a.settings, srv.start(t), "2.0.3", a.checkReleasesNow)
	a.connectUpdates()
	a.navigate("/settings/about")
	a.checkForUpdates()
	if !has(tt, "Voxt 2.0.4 is available") || !has(tt, "Check the Windows installer’s SHA-256 before opening it.") || !hasExact(tt, strings.Repeat("3d", 32)) {
		t.Fatalf("missing installer verification: %q", firstTexts(tt))
	}
	click(t, tt, "Download")
	if a.updUI.relOpen || !slices.Equal(*got, []string{release.Assets[0].URL}) {
		t.Errorf("Download: open %v, opened %v", a.updUI.relOpen, *got)
	}
}
