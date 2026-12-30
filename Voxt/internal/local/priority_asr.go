package local

import (
	"context"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// WrapASR returns p scheduled on q. Background segments (Transcribe,
// Diarize) wait for admitted users, then finish uncancelled by later user
// arrivals; streams gate Open. Optional interfaces are forwarded where p
// has them (FileTranscriber, Streamer, Diarizer exactly; the rest with
// their empty answers when p lacks them).
func (q *Queue) WrapASR(p asr.Provider) asr.Provider {
	if q == nil || p == nil {
		return p
	}
	b := &asrBase{p: p, q: q}
	ft, hasF := p.(asr.FileTranscriber)
	st, hasS := p.(asr.Streamer)
	d, hasD := p.(asr.Diarizer)
	switch {
	case hasF && hasS && hasD:
		return &asrFSD{b, ft, st, d}
	case hasF && hasS:
		return &asrFS{b, ft, st}
	case hasF && hasD:
		return &asrFD{b, ft, d}
	case hasS && hasD:
		return &asrSD{b, st, d}
	case hasF:
		return &asrF{b, ft}
	case hasS:
		return &asrS{b, st}
	case hasD:
		return &asrD{b, d}
	default:
		return b
	}
}

// asrBase carries Caps and the optional forwards that have a zero answer.
type asrBase struct {
	p asr.Provider
	q *Queue
}

func (b *asrBase) Caps() asr.Caps { return b.p.Caps() }

func (b *asrBase) Pieces(p asr.PieceTuning) (asr.Pieces, bool) {
	if pc, ok := b.p.(asr.PieceCutter); ok {
		return pc.Pieces(p)
	}
	return asr.Pieces{}, false
}

func (b *asrBase) VAD() vad.Model {
	if va, ok := b.p.(VoiceActivity); ok {
		return va.VAD()
	}
	return nil
}

func (b *asrBase) Load(ctx context.Context) error {
	if l, ok := b.p.(interface{ Load(context.Context) error }); ok {
		return l.Load(ctx)
	}
	return nil
}

func (b *asrBase) Warm() {
	if w, ok := b.p.(interface{ Warm() }); ok {
		w.Warm()
	}
}

func (b *asrBase) Hold(ctx context.Context) (func(), error) {
	if h, ok := b.p.(interface {
		Hold(context.Context) (func(), error)
	}); ok {
		return h.Hold(ctx)
	}
	return func() {}, nil
}

func (b *asrBase) runFile(ctx context.Context, fn func(context.Context) (asr.Result, error)) (asr.Result, error) {
	budget, hasBudget := budgetOf(ctx)
	ad, err := b.q.acquire(ctx, false, budget, hasBudget)
	if err != nil {
		return asr.Result{}, err
	}
	defer ad.release()
	if IsBackground(ctx) {
		ctx = ad.ctx
	}
	return fn(ctx)
}

func (b *asrBase) open(ctx context.Context, st asr.Streamer, req asr.StreamRequest) (asr.Stream, error) {
	ad, err := b.q.acquire(ctx, false, 0, false)
	if err != nil {
		return nil, err
	}
	defer ad.release()
	// A stream's ctx bounds the stream's whole life, past Open's return.
	return st.Open(ctx, req)
}

type asrF struct {
	*asrBase
	ft asr.FileTranscriber
}

func (w *asrF) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.ft.Transcribe(c, req) })
}

type asrS struct {
	*asrBase
	st asr.Streamer
}

func (w *asrS) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	return w.open(ctx, w.st, req)
}

type asrD struct {
	*asrBase
	d asr.Diarizer
}

func (w *asrD) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.d.Diarize(c, req) })
}

type asrFS struct {
	*asrBase
	ft asr.FileTranscriber
	st asr.Streamer
}

func (w *asrFS) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.ft.Transcribe(c, req) })
}

func (w *asrFS) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	return w.open(ctx, w.st, req)
}

type asrFD struct {
	*asrBase
	ft asr.FileTranscriber
	d  asr.Diarizer
}

func (w *asrFD) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.ft.Transcribe(c, req) })
}

func (w *asrFD) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.d.Diarize(c, req) })
}

type asrSD struct {
	*asrBase
	st asr.Streamer
	d  asr.Diarizer
}

func (w *asrSD) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	return w.open(ctx, w.st, req)
}

func (w *asrSD) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.d.Diarize(c, req) })
}

type asrFSD struct {
	*asrBase
	ft asr.FileTranscriber
	st asr.Streamer
	d  asr.Diarizer
}

func (w *asrFSD) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.ft.Transcribe(c, req) })
}

func (w *asrFSD) Open(ctx context.Context, req asr.StreamRequest) (asr.Stream, error) {
	return w.open(ctx, w.st, req)
}

func (w *asrFSD) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	return w.runFile(ctx, func(c context.Context) (asr.Result, error) { return w.d.Diarize(c, req) })
}
