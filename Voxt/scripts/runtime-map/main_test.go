package main

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
)

func TestRuntimeProjection(t *testing.T) {
	mac, err := project("darwin", omni.Models())
	if err != nil {
		t.Fatal(err)
	}
	win, err := project("windows", omni.Models())
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(mac.Servers, win.Servers) || len(mac.Models) != len(win.Models) {
		t.Fatal("lost shared models")
	}
	for i, m := range mac.Models {
		other := win.Models[i]
		if m.ID != other.ID || m.TuningSHA256 != other.TuningSHA256 || m.Binary+".exe" != other.Binary || !m.Available {
			t.Errorf("different request policy: %s", m.ID)
		}
		if !other.Available || other.Reason != "" {
			t.Errorf("missing or incorrect mapping reason for %s", m.ID)
		}
	}
	bin := t.TempDir()
	for _, name := range win.Required {
		if err := os.WriteFile(filepath.Join(bin, name), []byte("fixture"), 0600); err != nil {
			t.Fatal(err)
		}
	}
	if err := win.verify(bin); err != nil {
		t.Fatal(err)
	}
	if err := os.Truncate(filepath.Join(bin, "voxtnew-speaker.exe"), 0); err != nil {
		t.Fatal(err)
	}
	if err := win.verify(bin); err == nil {
		t.Fatal("accepted empty speaker helper")
	}
}

func TestRuntimeMappingFailsClosed(t *testing.T) {
	specs := omni.Models()
	next := specs[0]
	next.ID = "fixture.asr"
	next.Binary = "fixture_server"
	m, err := project("windows", append(specs, next))
	if err != nil || !slices.Contains(m.Servers, "fixture_server") {
		t.Fatal("new model on a supported backend omitted", err)
	}
	next.Kind = "requires_new_backend"
	if _, err = project("windows", append(specs, next)); err == nil {
		t.Fatal("untested backend enabled")
	}
	next.Binary = "../other"
	if _, err = project("darwin", append(specs, next)); err == nil {
		t.Fatal("escaped staging directory")
	}
	if _, err = project("darwin", append(specs, specs[0])); err == nil {
		t.Fatal("duplicate model accepted")
	}
}

func TestRuntimePin(t *testing.T) {
	dir := t.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "scripts"), 0700); err != nil {
		t.Fatal(err)
	}
	script := filepath.Join(dir, "scripts", "build_runtime.sh")
	pin := "0000000000000000000000000000000000000001"
	for _, pair := range []struct {
		input string
		ok    bool
	}{
		{"mlx_commit=" + pin + "\r\n", true},
		{"mlx_commit=head\n", false},
		{"mlx_commit=" + pin + "\nmlx_commit=" + pin + "\n", false},
	} {
		if err := os.WriteFile(script, []byte(pair.input), 0600); err != nil {
			t.Fatal(err)
		}
		if got, err := pinnedMLX(dir); (err == nil) != pair.ok || pair.ok && got != pin {
			t.Fatalf("pin %q: %v", got, err)
		}
	}
}
