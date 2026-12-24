package helper

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"runtime"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/helpertest"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// A stop reaches a press that runs, and the caller hears what it came to.
func TestCancelScreenAct(t *testing.T) {
	h := start(t, helpertest.Opt("screen-act", "hang"))
	call := func(ctx context.Context, method string, params, out any) {
		t.Helper()
		raw, err := h.sup.Call(ctx, "", method, params, nil)
		if err == nil && out != nil {
			err = json.Unmarshal(raw, out)
		}
		if err != nil {
			t.Fatalf("%s: %v", method, err)
		}
	}
	var look proto.ScreenLookResult
	var target proto.ScreenTargetResult
	call(t.Context(), proto.MethodScreenWatch, proto.ScreenWatchParams{On: true}, nil)
	call(t.Context(), proto.MethodScreenLook, proto.ScreenLookParams{}, &look)
	call(t.Context(), proto.MethodScreenTarget, proto.ScreenTargetParams{View: look.View, Action: proto.ScreenClick, Control: 3}, &target)
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()
	var got proto.ScreenActResult
	call(ctx, proto.MethodScreenAct, proto.ScreenActParams{Target: target.Target}, &got)
	if got.Result != proto.ScreenRefused || got.Reason != proto.ScreenCancelled {
		t.Fatalf("a cancelled act: %+v", got)
	}
}

// A helper holds a key or a mouse button during an act and lets go as it exits.
// One that is killed cannot, so it is asked first, and killed only if it stays.
func TestHelperExitsByItself(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("the pretend helper is a shell script, and Voxt has a helper only on a Mac")
	}
	letGo := func(t *testing.T, script string, end func(h *harness)) bool {
		dir := t.TempDir()
		bin, mark, up := filepath.Join(dir, "helper"), filepath.Join(dir, "let-go"), filepath.Join(dir, "up")
		if err := os.WriteFile(bin, []byte("#!/bin/sh\n: > '"+up+"'\n"+script+"\n: > '"+mark+"'\n"), 0o755); err != nil {
			t.Fatal(err)
		}
		h := start(t, "", func(c *Config) { c.Bin, c.HelloTimeout, c.MaxRestarts = bin, 500*time.Millisecond, 1 })
		wait(t, "the helper", func() bool { _, err := os.Stat(up); return err == nil })
		end(h)
		_, err := os.Stat(mark)
		return err == nil
	}
	const exits = "while read -r line; do :; done"      // until its input ends; no child outlives a kill
	restart := func(h *harness) { _ = h.sup.Restart() } // it always returns nil
	fails := func(h *harness) { wait(t, "the failure", func() bool { return h.sup.Status().State == Failed }) }
	for name, end := range map[string]func(*harness){"restarted": restart, "given up": fails} {
		if !letGo(t, exits, end) {
			t.Errorf("%s: killed before it could let go", name)
		}
	}
	if letGo(t, "exec sleep 60", restart) {
		t.Error("a helper that does not exit")
	}
}

// A helper that is ended for a fault may still answer on its way out. Its jobs
// fail with the fault all the same.
func TestAnswersAfterAFaultAreIgnored(t *testing.T) {
	const answer = `{"id":"S1","result":{}}`
	for reason, left := range map[FailReason]int{"": 0, FailStuck: 1} {
		p := &proc{pending: map[string]*call{"S1": {done: make(chan struct{})}}, failReason: reason}
		p.handleLine([]byte(answer), time.Now())
		if len(p.pending) != left {
			t.Errorf("fault %q: %d jobs wait, want %d", reason, len(p.pending), left)
		}
	}
}
