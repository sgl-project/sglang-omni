package omni

import (
	"context"
	_ "embed"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

// warmDecodeAudio is one second of speech (16 kHz mono PCM16): the first
// second of Voxt's eval clip testdata/eval/en-1.wav. A warm request must
// carry real, non-empty speech: silence takes the speech-free path and
// would not warm the decoder.
//
//go:embed testdata/warmdecode.pcm
var warmDecodeAudio []byte

// warmDecodeTimeout bounds one warm decode; a stuck one gives up and
// leaves the session to the user, never the other way round.
const warmDecodeTimeout = 90 * time.Second

// warmDecode runs one short transcription on a Qwen3-ASR process that
// just said it is ready, so the first session a user starts does not pay
// the decoder's first-use cost (measured on an M1 Air: about a second
// before the first partial, and most of the stop-to-Final time). It runs
// at most once per process, never blocks a use, and only logs its errors.
// Other realtime models keep their own warm-up plans.
func (s *server) warmDecode(p *process) {
	if s.spec.Kind != kindQwen3ASR || s.spec.ASR == nil || !s.spec.ASR.Realtime {
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), warmDecodeTimeout)
	defer cancel()
	l, err := s.acquire(ctx)
	if err != nil {
		s.rt.logf("info", "%s: warm decode skipped: %v", s.spec.ID, err)
		return
	}
	if l.p != p { // the ready process was replaced meanwhile; its own launch warms the new one
		l.release()
		return
	}
	defer l.release()
	a := &ASR{rt: s.rt, spec: s.spec.clone(), dir: s.dir, draft: s.draft}
	st, err := openLive(ctx, a, l, asr.StreamRequest{})
	if err != nil {
		s.rt.logf("info", "%s: warm decode skipped: %v", s.spec.ID, err)
		return
	}
	defer st.Close()
	if err := st.Send(warmDecodeAudio); err != nil {
		s.rt.logf("info", "%s: warm decode skipped: %v", s.spec.ID, err)
		return
	}
	if err := st.Finish(); err != nil {
		s.rt.logf("info", "%s: warm decode skipped: %v", s.spec.ID, err)
		return
	}
	for {
		select {
		case <-ctx.Done():
			s.rt.logf("info", "%s: warm decode gave up: %v", s.spec.ID, ctx.Err())
			return
		case ev, ok := <-st.Events():
			if !ok {
				return
			}
			if ev.Kind == asr.EventError {
				s.rt.logf("info", "%s: warm decode skipped: %v", s.spec.ID, ev.Err)
				return
			}
			if ev.Kind == asr.EventFinal {
				s.rt.logf("info", "%s: decoder warmed for its first session", s.spec.ID)
				return
			}
		}
	}
}
