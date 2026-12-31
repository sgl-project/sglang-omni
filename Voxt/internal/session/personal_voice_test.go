package session

import (
	"bytes"
	"context"
	"errors"
	"testing"
	"testing/synctest"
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
			if snapshot := h.m.Current(); snapshot.HeardAt.IsZero() || !snapshot.HeardAt.Equal(snapshot.CapturedAt) {
				t.Fatalf("missing microphone start: %+v", snapshot)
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

func TestPersonalVoiceSilence(t *testing.T) {
	for _, withSpeech := range []bool{false, true} {
		t.Run(map[bool]string{false: "silence", true: "pause after speech"}[withSpeech], func(t *testing.T) {
			file := &fakeFile{text: "words"}
			h := newHarness(t, file, nil, func(c *Config, s *settings.Settings) {
				s.Audio.Clean.Off, s.Audio.VAD.Off = true, true
				c.VoiceFilter = func() VoiceFilter {
					return func(_ context.Context, pcm []byte) (bool, error) { return !digitalSilence(pcm), nil }
				}
			})
			h.audio.file = make([]byte, 2*asr.BytesPerSecond)
			if withSpeech {
				h.audio.file = append(bytes.Repeat(frame, 20), h.audio.file...)
			}
			h.audio.drained = make(chan struct{})
			id := h.start()
			select {
			case <-h.audio.drained:
			case <-time.After(3 * time.Second):
				t.Fatal("capture stalled")
			}
			h.m.Stop(id)
			end := h.rec.wait(t)
			if withSpeech {
				if end.State != Done || end.Problem != nil {
					t.Fatalf("pause reported as a rejected speaker: %+v", end)
				}
			} else if end.Problem == nil || end.Problem.Code != ProblemNoSpeech || file.calls != 0 {
				t.Fatalf("silence: %+v, calls %d", end, file.calls)
			}
		})
	}
}

func TestPersonalVoiceDrain(t *testing.T) {
	for _, cancel := range []bool{false, true} {
		t.Run(map[bool]string{false: "deadline", true: "cancel"}[cancel], func(t *testing.T) {
			synctest.Test(t, func(t *testing.T) {
				file := &fakeFile{text: "words"}
				checking := make(chan struct{})
				h := newHarness(t, file, nil, func(c *Config, s *settings.Settings) {
					c.StopGrace = 100 * time.Millisecond
					s.Audio.Clean.Off, s.Audio.VAD.Off = true, true
					c.VoiceFilter = func() VoiceFilter {
						return func(ctx context.Context, pcm []byte) (bool, error) {
							if pcm[0] == 7 {
								return true, nil
							}
							close(checking)
							<-ctx.Done()
							return false, errors.New("encoder interrupted")
						}
					}
				})
				accepted := bytes.Repeat([]byte{7, 16}, asr.BytesPerSecond)
				h.audio.file = append(bytes.Clone(accepted), bytes.Repeat(frame, 10)...)
				h.audio.drained = make(chan struct{})
				id := h.start()
				<-h.audio.drained
				h.m.Stop(id)
				<-checking
				if cancel {
					h.m.Cancel(id)
				}
				select {
				case end := <-h.rec.ended:
					if cancel {
						if end.State != Cancelled || file.calls != 0 {
							t.Fatalf("cancelled: %+v", end)
						}
					} else if end.State != Done || !bytes.Equal(file.audio, accepted) || end.Problem != nil {
						t.Fatalf("lost verified audio on deadline: %+v", end)
					}
				case <-time.After(20 * time.Second):
					t.Fatal("drain did not end")
				}
			})
		})
	}
}
