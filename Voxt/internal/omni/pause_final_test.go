package omni

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// pausing is a MOSS session in a pause after 2 s of speech, its Final begun.
func pausing(t *testing.T, opts omnitest.Opts) (*fake, *live) {
	t.Helper()
	opts.Text = "p{n}"
	f, a := mossWithVAD(t, opts)
	a.spec.ASR.PauseFinal = f.asr(t, ASRMoss).spec.ASR.PauseFinal
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate})
	if err != nil {
		t.Fatal(err)
	}
	s := st.(*live)
	sendAll(t, s, append(tone(2*time.Second, 0.3), silence(500*time.Millisecond)...))
	waitIdle(t, s)
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.paused == nil {
		t.Fatal("no Final in the pause")
	}
	return f, s
}

func finish(t *testing.T, s *live) asr.Event {
	t.Helper()
	if err := s.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, s)
	return evs[len(evs)-1]
}

// finalOfAll checks that the stream's last event is the Final after Stop, of
// all 3.5 s. The pause's may have been given up before its request.
func finalOfAll(t *testing.T, f *fake, last asr.Event) {
	t.Helper()
	if last.Kind != asr.EventFinal || last.Text == "" {
		t.Errorf("last %+v", last)
	}
	finals := f.records("final")
	if final := finals[len(finals)-1]; final.Samples != 3500*sampleRate/1000 || final.Fields["preview"] != "" {
		t.Errorf("the last Final %+v", final)
	}
}

// TestPauseFinal: Stop takes the Final that ran in the pause, when only
// silence came after it, instead of asking again.
func TestPauseFinal(t *testing.T) {
	f, s := pausing(t, omnitest.Opts{})
	sendAll(t, s, silence(time.Second))
	if last := finish(t, s); last.Kind != asr.EventFinal || last.Text != "p1" || last.Result.Duration != 3500*time.Millisecond {
		t.Errorf("last %+v", last)
	}
	if finals := f.records("final"); len(finals) != 1 || finals[0].Fields["preview"] != "true" {
		t.Errorf("finals %+v", finals)
	}
}

// TestPauseFinalGivenUp: the user speaks on, so the pause's Final is given up
// and the one after Stop has all of the audio.
func TestPauseFinalGivenUp(t *testing.T) {
	f, s := pausing(t, omnitest.Opts{Delay: time.Second})
	s.mu.Lock()
	paused := s.paused
	s.mu.Unlock()
	sendAll(t, s, tone(time.Second, 0.3))
	<-paused.done
	if paused.err == nil {
		t.Error("the pause's Final ran on")
	}
	finalOfAll(t, f, finish(t, s))
}

// TestPauseFinalMissesSpeech: speech that the session's look at the pauses has
// not come to by Stop still counts.
func TestPauseFinalMissesSpeech(t *testing.T) {
	f, s := pausing(t, omnitest.Opts{})
	s.mu.Lock()
	s.audio = append(s.audio, tone(time.Second, 0.3)...)
	s.mu.Unlock()
	finalOfAll(t, f, finish(t, s))
}

// TestNoPauseFinal: a meeting's pauses start no Final.
func TestNoPauseFinal(t *testing.T) {
	f, a := mossWithVAD(t, omnitest.Opts{Text: "p{n}"})
	a.spec.ASR.PauseFinal = f.asr(t, ASRMoss).spec.ASR.PauseFinal
	st, err := a.Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate, NoPauseFinal: true})
	if err != nil {
		t.Fatal(err)
	}
	s := st.(*live)
	sendAll(t, s, append(tone(2*time.Second, 0.3), silence(1500*time.Millisecond)...))
	waitIdle(t, s)
	if last := finish(t, s); last.Kind != asr.EventFinal || last.Text != "p1" {
		t.Errorf("last %+v", last)
	}
	if finals := f.records("final"); len(finals) != 1 || finals[0].Fields["preview"] != "" {
		t.Errorf("finals %+v", finals)
	}
}

// TestPauseFinalFails: Stop asks again.
func TestPauseFinalFails(t *testing.T) {
	_, s := pausing(t, omnitest.Opts{FailAt: 1})
	if last := finish(t, s); last.Kind != asr.EventFinal || last.Text != "p2" {
		t.Errorf("last %+v", last)
	}
}
