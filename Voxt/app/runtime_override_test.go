package main

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni"
)

func TestProductionBuildIgnoresExecutableEnvOverrides(t *testing.T) {
	dir := t.TempDir()
	writeFile := func(path string) {
		t.Helper()
		if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte("x"), 0o755); err != nil {
			t.Fatal(err)
		}
	}

	helperName := helper.BinName
	if runtime.GOOS == "windows" {
		helperName += ".exe"
	}
	resources := filepath.Join(dir, "Voxt.app", "Contents", "Resources")
	bundledHelper := filepath.Join(resources, "helper", helperName)
	envHelper := filepath.Join(dir, "external", helperName)
	writeFile(bundledHelper)
	writeFile(envHelper)

	exe := filepath.Join(dir, "Voxt.app", "Contents", "MacOS", "Voxt")
	bundledOmni := filepath.Join(resources, "omni", omni.ServerBinary)
	envOmni := filepath.Join(dir, "external-omni", omni.ServerBinary)
	writeFile(bundledOmni)
	writeFile(envOmni)

	t.Setenv("VOXTNEW_HELPER", envHelper)
	t.Setenv(omni.EnvRuntime, envOmni)

	t.Run("dev honors env overrides", func(t *testing.T) {
		t.Setenv("MYGO_ENV", "")
		if got := findHelper(resources); got != envHelper {
			t.Fatalf("findHelper(dev) = %q, want %q", got, envHelper)
		}
		if got, err := locateOmni(exe); err != nil || got != envOmni {
			t.Fatalf("locateOmni(dev) = %q %v, want %q", got, err, envOmni)
		}
	})

	t.Run("production ignores env overrides", func(t *testing.T) {
		t.Setenv("MYGO_ENV", "production")
		if got := findHelper(resources); got != bundledHelper {
			t.Fatalf("findHelper(production) = %q, want %q", got, bundledHelper)
		}
		if got := findHelper(filepath.Join(dir, "missing-resources")); got != "" {
			t.Fatalf("findHelper(production, missing) = %q, want empty", got)
		}
		if got, err := locateOmni(exe); err != nil || got != bundledOmni {
			t.Fatalf("locateOmni(production) = %q %v, want %q", got, err, bundledOmni)
		}
		if _, err := locateOmni(filepath.Join(dir, "elsewhere", "Voxt")); err == nil {
			t.Fatal("locateOmni(production, missing) succeeded despite missing bundled runtime")
		}
	})
}
