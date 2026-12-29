package main

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/egoist/mygo"
	"github.com/hehehai/actnowkit/family"
	"github.com/sgl-project/sglang-omni/Voxt/internal/edition"
)

// The stable build keeps its existing folders and custom family root.
// Preview has a separate name and isolates even a custom family location.
func TestNameApp(t *testing.T) {
	home := t.TempDir()
	t.Setenv("HOME", home)
	t.Setenv("USERPROFILE", home)
	t.Setenv("APPDATA", filepath.Join(home, "roaming"))
	t.Setenv("LOCALAPPDATA", filepath.Join(home, "local"))
	t.Setenv("XDG_CONFIG_HOME", "")
	t.Setenv("XDG_CACHE_HOME", "")
	wantFamily := filepath.Join(home, "custom", "ActNow")
	t.Setenv(family.EnvDir, wantFamily)
	config, err := os.UserConfigDir()
	if err != nil {
		t.Fatal(err)
	}
	cache, err := os.UserCacheDir()
	if err != nil {
		t.Fatal(err)
	}
	paths := map[mygo.PathName]string{
		mygo.PathUserData: filepath.Join(config, edition.Profile),
		mygo.PathLogs:     filepath.Join(config, edition.Profile, "logs"),
		mygo.PathCache:    filepath.Join(cache, edition.Profile),
	}
	if runtime.GOOS == "darwin" {
		paths[mygo.PathLogs] = filepath.Join(home, "Library", "Logs", edition.Profile)
	}
	old := mygo.App.Name()
	t.Cleanup(func() {
		for p := range paths {
			mygo.App.SetPath(p, "")
		}
		mygo.App.SetName(old)
	})
	if err := nameApp(); err != nil {
		t.Fatal(err)
	}
	if n := mygo.App.Name(); n != edition.Name {
		t.Errorf("named %q", n)
	}
	if edition.Preview {
		wantFamily = filepath.Join(config, "VoxtPreviewFamily", "ActNow")
	}
	if got := family.DefaultRoot(); got != wantFamily {
		t.Errorf("family root %q, want %q", got, wantFamily)
	}
	for p, want := range paths {
		dir, err := mygo.App.Path(p)
		if err != nil || dir != want {
			t.Errorf("%s: %q %v, want %q", p, dir, err, want)
		}
	}
}
