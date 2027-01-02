//go:build !windows

package harness

import (
	"context"
	"crypto/sha512"
	"encoding/base64"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
)

func TestDesktopDownload(t *testing.T) {
	const body = "not a signed app"
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = w.Write([]byte(body))
	}))
	defer server.Close()
	sum := sha512.Sum512([]byte(body))
	release := desktopRelease{URL: server.URL, Size: int64(len(body)), SHA512: base64.StdEncoding.EncodeToString(sum[:])}
	apps := t.TempDir()
	file, err := os.CreateTemp(t.TempDir(), "archive")
	if err != nil {
		t.Fatal(err)
	}
	defer file.Close()
	var received int64
	if err := download(t.Context(), release, file, func(done, total int64) { received = done }); err != nil || received != release.Size {
		t.Fatalf("download %d: %v", received, err)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if err := release.install(ctx, apps, false, nil); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	release.SHA512 = "bad"
	if err := download(t.Context(), release, file, nil); !errors.Is(err, ErrDamaged) {
		t.Fatalf("incorrect checksum accepted before extraction: %v", err)
	}
	if err := release.install(t.Context(), apps, false, nil); !errors.Is(err, ErrDamaged) {
		t.Fatal(err)
	}
	if entries, err := os.ReadDir(apps); err != nil || len(entries) != 0 {
		t.Fatalf("staging not cleaned: %v, %v", entries, err)
	}
	server.Close()
	if err := release.install(t.Context(), apps, false, nil); !errors.Is(err, ErrDownload) {
		t.Fatal(err)
	}
}

func TestInstallNeverReplacesAnotherApp(t *testing.T) {
	apps := t.TempDir()
	dest := filepath.Join(apps, desktopName)
	if err := os.WriteFile(dest, []byte("keep"), 0o600); err != nil {
		t.Fatal(err)
	}
	for _, update := range []bool{false, true} {
		if err := (desktopRelease{}).install(t.Context(), apps, update, nil); err == nil {
			t.Fatal("replaced unknown app")
		}
	}
	if data, err := os.ReadFile(dest); err != nil || string(data) != "keep" {
		t.Fatalf("%s: %v", data, err)
	}
	if err := VerifyDesktop(t.Context(), "/bin/sh"); err != ErrDesktopInvalid {
		t.Fatal(err)
	}
}

func TestDesktopSearchUsesCompatibleCopy(t *testing.T) {
	system, personal := t.TempDir(), t.TempDir()
	makeApp := func(root, version string) string {
		t.Helper()
		bundle := filepath.Join(root, desktopName)
		bin := bundle + desktopCLI
		if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
			t.Fatal(err)
		}
		data := "<plist><dict><key>CFBundleShortVersionString</key><string>" + version + "</string></dict></plist>"
		if err := os.WriteFile(filepath.Join(bundle, "Contents", "Info.plist"), []byte(data), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(bin, nil, 0o755); err != nil {
			t.Fatal(err)
		}
		return bin
	}
	for _, version := range []string{"0.2.3", "0.3.0-beta.12", "0.3.0-rc.1", "0.3.0-rc.2", "0.3.0-rc.3", "0.3.0-rc.4"} {
		old := makeApp(system, version)
		if got, err := FindRuntime(system, personal); got != old || err != ErrDesktopOld {
			t.Fatalf("update target for %s: %q, %v", version, got, err)
		}
	}
	for _, version := range []string{"0.3.0-rc.5", "0.3.0-rc.6", "0.3.0-rc.10", "0.3.0", "0.3.1", "0.4.0-rc.1", DesktopVersion, "1.0.0+mac"} {
		want := makeApp(system, version)
		if got, err := FindRuntime(system, personal); got != want || err != nil {
			t.Fatalf("compatible version %s: %q, %v", version, got, err)
		}
	}
	for _, version := range []string{"unknown", "1.0", "0.3.0-rc.05", "0.4.0-rc.1 extra"} {
		makeApp(system, version)
		if got, err := FindRuntime(system, personal); got != "" || err != ErrDesktopUnknown {
			t.Fatalf("unexpected update target for %s: %q, %v", version, got, err)
		}
	}
	want := makeApp(personal, DesktopVersion)
	for _, version := range []string{"0.3.0-rc.1", "unknown"} {
		makeApp(system, version)
		if got, err := FindRuntime(system, personal); got != want || err != nil {
			t.Fatalf("system %s: %q, %v", version, got, err)
		}
	}
}
