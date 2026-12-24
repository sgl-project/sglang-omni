//go:build !windows

package harness

import (
	"context"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"testing"
)

func TestDesktopInterruptedDownload(t *testing.T) {
	if n := len(os.Args); n > 3 && os.Args[n-3] == "--" {
		dir, url := os.Args[n-2], os.Args[n-1]
		release := desktopRelease{URL: url, Size: 100}
		err := release.install(t.Context(), dir, false, func(_, _ int64) {
			CleanInstallStaging(t.Context(), dir, "") // A parallel install.
			os.Exit(87)                               // No defers: leave a partial download.
		})
		t.Fatalf("did not reach the download: %v", err)
	}
	apps := t.TempDir()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		_, _ = w.Write([]byte("partial"))
	}))
	defer server.Close()
	cmd := exec.Command(os.Args[0], "-test.run=^TestDesktopInterruptedDownload$", "--", apps, server.URL)
	out, err := cmd.CombinedOutput()
	if cmd.ProcessState == nil || cmd.ProcessState.ExitCode() != 87 {
		t.Fatalf("download: %v, %s", err, out)
	}
	files, err := os.ReadDir(apps)
	if err != nil || len(files) != 1 {
		t.Fatalf("parallel retry removed a running download: %v %v", files, err)
	}
	stage := filepath.Join(apps, files[0].Name())
	zip := filepath.Join(stage, "desktop.zip")
	if data, err := os.ReadFile(zip); err != nil || string(data) != "partial" {
		t.Fatalf("archive: %q %v", data, err)
	}
	// An abandoned extraction may have left part of the app alongside the ZIP.
	if err := os.MkdirAll(filepath.Join(stage, desktopName, "Contents"), 0700); err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	CleanInstallStaging(ctx, apps, "")
	if _, err := os.Stat(zip); err != nil {
		t.Fatal("cancelled install removed staging", err)
	}
	// An update must clean beside the old bundle, even on another volume.
	CleanInstallStaging(t.Context(), t.TempDir(), filepath.Join(apps, desktopName)+desktopCLI)
	if _, err := os.Lstat(stage); !os.IsNotExist(err) {
		t.Fatalf("abandoned staging still present: %v", err)
	}
}

func TestDesktopKeepsUnknownStaging(t *testing.T) {
	apps := t.TempDir()
	for _, kind := range []string{"legacy", "changed", "copied", "linked", "unexpected"} {
		t.Run(kind, func(t *testing.T) {
			dir := filepath.Join(apps, stagePrefix+kind)
			if err := os.Mkdir(dir, 0700); err != nil {
				t.Fatal(err)
			}
			zip := filepath.Join(dir, "desktop.zip")
			if err := os.WriteFile(zip, []byte("keep"), 0600); err != nil {
				t.Fatal(err)
			}
			if kind != "legacy" {
				lock, err := markInstall(dir)
				if err != nil {
					t.Fatal(err)
				}
				if err := lock.Close(); err != nil {
					t.Fatal(err)
				}
			}
			marker := filepath.Join(dir, stageMarker)
			var err error
			switch kind {
			case "changed":
				err = os.Chmod(dir, 0755)
			case "copied":
				other := filepath.Join(t.TempDir(), filepath.Base(dir))
				if err := os.Rename(dir, other); err != nil {
					t.Fatal(err)
				}
				if err := os.CopyFS(dir, os.DirFS(other)); err != nil {
					t.Fatal(err)
				}
				err = os.Chmod(dir, 0700)
			case "linked":
				target := filepath.Join(t.TempDir(), "owner")
				if err := os.Rename(marker, target); err != nil {
					t.Fatal(err)
				}
				err = os.Symlink(target, marker)
			case "unexpected":
				err = os.WriteFile(filepath.Join(dir, "notes"), nil, 0600)
			}
			if err != nil {
				t.Fatal(err)
			}
			CleanInstallStaging(t.Context(), apps, "")
			if data, err := os.ReadFile(zip); err != nil || string(data) != "keep" {
				t.Fatalf("changed unknown files: %q, %v", data, err)
			}
		})
	}
}
