package omni

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// TestCloseStopsEveryServer: Close (the quit) returns only once every
// server process it started has exited: also a server that a switch or an
// Unload retired while a use still held it (off the map until its last
// lease ends), and one that the idle timer is stopping.
func TestCloseStopsEveryServer(t *testing.T) {
	for _, how := range []string{"unload", "switch"} {
		t.Run("retired in use, "+how, func(t *testing.T) {
			f := newFake(t, omnitest.Opts{}, func(c *Config) { c.StartTimeout = 3 * time.Second })
			fast := f.asr(t, ASRFast)
			l, err := f.rt.acquire(context.Background(), fast.spec, fast.dir, "")
			if err != nil {
				t.Fatal(err)
			}
			defer l.release()
			pid := f.records("launch")[0].PID
			if how == "unload" {
				f.rt.Unload(ASRFast)
			} else {
				acc := f.asr(t, ASRAccurate)
				f.rt.Warm(acc.spec, acc.dir, "")
			}
			f.rt.Close()
			if !gone(pid) {
				t.Errorf("Close returned with the retired server %d running", pid)
			}
		})
	}
	t.Run("idle stop", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Mode: omnitest.ModeDeaf}, func(c *Config) { c.IdleTimeout = time.Minute })
		clock := new(fakeClock).install(f.rt)
		if err := f.asr(t, ASRFast).Load(t.Context()); err != nil {
			t.Fatal(err)
		}
		pid := f.records("launch")[0].PID
		var idle sync.WaitGroup
		defer idle.Wait()
		idle.Go(func() { clock.advance(time.Minute) }) // the idle stop waits out its grace
		f.waitLogged(t, "unloaded after")
		f.rt.Close()
		if !gone(pid) {
			t.Errorf("Close returned while the idle stop of %d ran", pid)
		}
	})
}
