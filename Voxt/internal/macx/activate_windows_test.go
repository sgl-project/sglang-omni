package macx

import (
	"testing"
	"time"
)

// No process, or one with no window, is not brought to the front, and the
// wait for it ends.
func TestActivateWithoutWindow(t *testing.T) {
	for _, pid := range []int{0, -1, 1 << 30} {
		if ok, took := Activate(pid, 200*time.Millisecond, nil); ok || took > time.Second {
			t.Errorf("pid %d: %v after %v", pid, ok, took)
		}
	}
}
