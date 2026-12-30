package harness

import (
	"os"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness/fakedsh"
)

// listenPlugin serves where a process with the folder dir finds its
// plugin; the test is the runtime that serves it.
func listenPlugin(t *testing.T) (string, fakedsh.Listener) {
	t.Helper()
	dir, err := pluginTemp()
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	l, err := fakedsh.Listen(socketPath(dir))
	if err != nil {
		t.Fatal(err)
	}
	return dir, l
}
