package harness

import (
	"path/filepath"
	"slices"
	"testing"
)

func TestDesktopInvocation(t *testing.T) {
	for _, bundle := range []string{"/Applications/DeepSeek Harness.app", "/Users/test/Library/Application Support/Voxt/desktop/0.3.0-rc.2/DeepSeek Harness.app"} {
		bundle = filepath.VolumeName(t.TempDir()) + bundle
		bin := bundle + desktopCLI
		command, desktop := desktopInvocation([]string{bin})
		if !desktop || len(command) != 3 || command[0] != bundle+"/Contents/MacOS/DeepSeek Harness" || command[1] != "--expose-internals" || command[2] != bundle+"/Contents/Resources/app.asar/dsh/node_modules/@deepseek-ai/dsh-desktop-host/lib/cli.js" {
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
