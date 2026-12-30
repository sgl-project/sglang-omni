package harness

import (
	"path/filepath"
	"runtime"
	"slices"
	"testing"
)

func TestDesktopInvocation(t *testing.T) {
	exeName, resourcesName := "Contents/MacOS/DeepSeek Harness", "/Contents/Resources"
	if runtime.GOOS == "windows" {
		exeName, resourcesName = "DeepSeek Harness.exe", "/resources"
	}
	for _, bundle := range testBundles {
		bin := bundle + desktopCLI
		command, desktop := desktopInvocation([]string{bin})
		if !desktop || len(command) != 3 || command[0] != filepath.FromSlash(bundle+"/"+exeName) || command[1] != "--expose-internals" || command[2] != filepath.FromSlash(bundle+resourcesName+"/app.asar/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js") {
			t.Fatalf("unexpected CLI invocation: %q", command)
		}
		wrapped := []string{"/usr/bin/sandbox-exec", "-f", "rules", bin}
		if got, ok := desktopInvocation(wrapped); ok || !slices.Equal(got, wrapped) {
			t.Fatal("changed the sandbox wrapper")
		}
	}
	for _, bin := range []string{"dsh", "/tmp/fake", "relative.app" + desktopCLI} {
		if _, ok := desktopInvocation([]string{bin}); ok {
			t.Fatal(bin)
		}
	}
}
