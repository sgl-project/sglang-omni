package session

import (
	"bytes"
	"context"
	"errors"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

func TestPersonalVoiceBeforeRecognition(t *testing.T) {
	for _, tc := range []struct {
		name                   string
		task, stream, disabled bool
	}{
		{name: "dictation"},
		{name: "streaming task", task: true, stream: true},
		{name: "disabled", disabled: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			file := &fakeFile{text: "words"}
			stream := &fakeStreamer{final: "words"}
			var provider asr.Provider = file
			if tc.stream {
				provider = stream
			}
			h := newHarness(t, provider, nil, func(c *Config, s *settings.Settings) {
				s.Audio.Clean.Off = true
				s.Audio.VAD.Off = true
				c.VoiceFilter = func() VoiceFilter {
					if tc.disabled {
						return nil
					}
					return func(_ context.Context, pcm []byte) (bool, error) { return pcm[0] == 7, nil }
				}
			})
			other := bytes.Repeat([]byte{3, 9}, asr.BytesPerSecond)
			mine := bytes.Repeat([]byte{7, 16}, asr.BytesPerSecond)
			h.audio.file = bytes.Join([][]byte{other, mine}, nil)
			h.audio.drained = make(chan struct{})
			id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Task: tc.task, Target: slack})
			if err != nil {
				t.Fatal(err)
			}
			select {
			case <-h.audio.drained:
			case <-time.After(3 * time.Second):
				t.Fatal("audio blocked")
			}
			h.m.Stop(id)
			s := h.rec.wait(t)
			if !tc.disabled && (s.Problem == nil || s.Problem.Code != ProblemVoicePartial || !s.Problem.Degraded) {
				t.Fatalf("missing partial voice notice: %+v", s.Problem)
			}
			if s.State != Done || tc.disabled && s.Problem != nil || s.Task != tc.task {
				t.Fatalf("end %+v", s)
			}
			got := file.audio
			if tc.stream {
				stream.mu.Lock()
				defer stream.mu.Unlock()
				if len(stream.streams) != 1 {
					t.Fatalf("streams %d", len(stream.streams))
				}
				st := stream.streams[0]
				st.mu.Lock()
				defer st.mu.Unlock()
				got = st.data
			}
			want := mine
			if tc.disabled {
				want = h.audio.file
			}
			if !bytes.Equal(got, want) {
				t.Fatalf("speech model received %d bytes, want only the selected %d bytes", len(got), len(want))
			}
		})
	}
}

func TestPersonalVoiceFailureDoesNotSendAudio(t *testing.T) {
	for _, tc := range []struct {
		name, code string
		err        error
	}{
		{"no match", ProblemVoiceMismatch, nil},
		{"encoder unavailable", ProblemVoiceFilter, errors.New("encoder off")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			file := &fakeFile{text: "should not run"}
			h := newHarness(t, file, nil, func(c *Config, s *settings.Settings) {
				c.VoiceFilter = func() VoiceFilter { return func(context.Context, []byte) (bool, error) { return false, tc.err } }
			})
			h.audio.file = bytes.Repeat(frame, 12)
			h.audio.drained = make(chan struct{})
			id := h.start()
			select {
			case <-h.audio.drained:
			case <-time.After(3 * time.Second):
				t.Fatal("audio blocked")
			}
			h.m.Stop(id)
			end := h.rec.wait(t)
			if end.Problem == nil || end.Problem.Code != tc.code || end.Inserted || file.calls != 0 {
				t.Fatalf("result %+v, speech requests %d", end, file.calls)
			}
		})
	}
}

// A final window starts matching only after the helper has stopped.
func TestPersonalVoiceSlowTail(t *testing.T) {
	const grace = 100 * time.Millisecond
	h := newHarness(t, &fakeFile{text: "words"}, nil, func(c *Config, s *settings.Settings) {
		c.StopGrace = grace
		s.Audio.Clean.Off, s.Audio.VAD.Off = true, true
		c.VoiceFilter = func() VoiceFilter {
			return func(ctx context.Context, _ []byte) (bool, error) {
				select {
				case <-ctx.Done():
					return false, ctx.Err()
				case <-time.After(3 * grace):
					return true, nil
				}
			}
		}
	})
	h.audio.file = bytes.Repeat([]byte{7, 16}, asr.BytesPerSecond)
	h.audio.drained = make(chan struct{})
	id, err := h.m.Start(StartRequest{Kind: store.KindTranscribe, Target: slack})
	if err != nil {
		t.Fatal(err)
	}
	select {
	case <-h.audio.drained:
	case <-time.After(3 * time.Second):
		t.Fatal("capture stalled")
	}
	h.m.Stop(id)
	if s := h.rec.wait(t); s.State != Done || s.Problem != nil {
		t.Fatalf("lost a delayed match: %+v", s)
	}
}
