package omni

import (
	"context"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// TestWarmDecode: a Qwen3-ASR process that becomes ready gets one short
// non-empty live transcription before any use, so a user's first session
// finds the decoder warm. Reverting the hook in launch leaves the fake
// server with only the user's session, and this test fails.
func TestWarmDecode(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: "warmed"}, func(c *Config) { c.WarmDecode = true })
	a := f.asr(t, ASRFast)
	st, err := a.Open(context.Background(), asr.StreamRequest{})
	if err != nil {
		t.Fatal(err)
	}
	st.Close()
	f.waitLogged(t, "decoder warmed for its first session")
	f.rt.Close() // the server records its live sessions before it exits
	lives := f.records("live")
	if len(lives) != 2 {
		t.Fatalf("live sessions = %+v, want the warm decode and the user's one", lives)
	}
	warm, user := lives[0], lives[1]
	if warm.Samples == 0 {
		warm, user = user, warm
	}
	if warm.Samples != 16000 {
		t.Errorf("warm decode sent %d samples, want the embedded second of speech (16000)", warm.Samples)
	}
	if user.Samples != 0 {
		t.Errorf("the user's untouched session sent %d samples", user.Samples)
	}
}

// TestWarmDecodeOncePerProcess: uses of the same process after the first
// one do not warm it again.
func TestWarmDecodeOncePerProcess(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: "warmed"}, func(c *Config) { c.WarmDecode = true })
	a := f.asr(t, ASRFast)
	for range 2 {
		st, err := a.Open(context.Background(), asr.StreamRequest{})
		if err != nil {
			t.Fatal(err)
		}
		st.Close()
	}
	f.waitLogged(t, "decoder warmed for its first session")
	f.rt.Close()
	lives := f.records("live")
	if len(lives) != 3 {
		t.Fatalf("live sessions = %+v, want one warm decode and two user sessions", lives)
	}
	warms := 0
	for _, l := range lives {
		if l.Samples == 16000 {
			warms++
		}
	}
	if warms != 1 {
		t.Errorf("%d warm decodes, want exactly one: %+v", warms, lives)
	}
}
