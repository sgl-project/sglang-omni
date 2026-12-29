package session

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dict"
	"github.com/sgl-project/sglang-omni/Voxt/internal/dsp"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// streamer is the session's speech model as a streamer, when it streams.
func (r *run) streamer() (asr.Streamer, bool) {
	st, ok := r.svc.ASR.(asr.Streamer)
	return st, ok && r.svc.ASR.Caps().Stream
}

// hints are the dictionary's terms for the speech model (SpeechHints).
func (r *run) hints() []string {
	if r.init.split {
		return r.speechHints
	}
	return SpeechHints(r.settings, r.terms)
}

// SpeechHints are the dictionary's terms for the speech model when the
// settings send them (dict.Hints: the enabled ones, the most recently
// changed first). Meetings use it too.
func SpeechHints(s settings.Settings, terms []store.Term) []string {
	if !s.Dictionary.Enabled || !s.Dictionary.ASRHints {
		return nil
	}
	return dict.Hints(terms)
}

// speechContext is the free-text prompt for the speech model: the global
// speech context on the Speech models page, then the active remote
// service's recognition prompt template when the session uses one.
func (r *run) speechContext() string {
	return SpeechContext(r.settings, r.m.cfg.Locale(), r.svc.ASRInfo.ID, r.hints())
}

// SpeechContext applies the same global context and provider template to
// ordinary dictation, meeting tracks and subtitles.
func SpeechContext(s settings.Settings, locale, id string, hints []string) string {
	id = strings.TrimSpace(id)
	var tpl string
	for _, p := range s.Providers.ASR {
		if id != "" && p.ID == id {
			tpl = p.RecognitionPrompt
			break
		}
	}
	return asr.BuildSpeechPrompt(strings.TrimSpace(s.Dictionary.SpeechContext), tpl, MainLanguage(s, locale), s.General.OtherLanguages, hints)
}

// streamRequest carries the same recognition settings for live audio and
// History Retry. Only the live session asks for partial results.
func (r *run) streamRequest() asr.StreamRequest {
	req := asr.StreamRequest{
		SampleRate:  asr.SampleRate,
		Lang:        r.speechLang(),
		Hints:       append([]string(nil), r.hints()...),
		Prompt:      r.speechContext(),
		KeepSilence: r.settings.Audio.VAD.Off,
	}
	if r.svc.ASR.Caps().LanguageHints {
		req.LanguageHints = append([]string(nil), r.settings.General.OtherLanguages...)
	}
	return req
}

// fileRequest asks the speech model for the text of prepared audio (prepare).
func (r *run) fileRequest(upload []byte) asr.FileRequest {
	return asr.FileRequest{Audio: upload, Format: "pcm", SampleRate: asr.SampleRate, Lang: r.speechLang(), Hints: r.hints(), Prompt: r.speechContext(), MaxBytes: r.settings.Audio.UploadMB << 20, KeepSilence: r.settings.Audio.VAD.Off}
}

func (r *run) speechLang() string {
	return SpeechLang(r.settings, r.m.cfg.Locale())
}

// onAudio handles the recording's events (on the helper's reader
// goroutine: it must not block).
func (r *run) onAudio(ev AudioEvent) {
	switch {
	case ev.PCM != nil:
		r.pcm.append(ev.PCM.Data)
		r.noteStart(ev.PCM.Data)
	case ev.Started != nil:
		st := ev.Started
		r.noteStarted(st)
		if st.FellBack {
			r.logf("warning", "recording from %s: %s", st.DeviceName, st.FallbackReason)
		}
	case ev.Level != nil:
		v := Level(ev.Level.RMS)
		r.m.update(r, func(s *Snapshot) {
			s.Levels = append(s.Levels, v)
			s.LevelCount++
			if len(s.Levels) > Bars {
				s.Levels = s.Levels[len(s.Levels)-Bars:]
			}
		})
	case ev.Restarted != nil:
		rs := ev.Restarted
		r.logf("warning", "the input restarted (%s, attempt %d)", rs.Reason, rs.Attempt)
		if rs.Reason == proto.CaptureDeviceLost && rs.DeviceName != "" {
			r.m.update(r, func(s *Snapshot) { s.Device, s.Switched = rs.DeviceName, s.Switched+1 })
		}
	}
}

// Level is a dBFS level as a bar height, 0–1 (−60 dBFS and below is 0).
func Level(db float64) float64 {
	v := (db + 60) / 60
	return min(max(v, 0), 1)
}

// feed sends the recording to st as it grows, then Finish; its partials
// go to the snapshot. The returned channel gets the stream's end: the
// final result or the error.
func (r *run) feed(st asr.Stream) chan streamEnd {
	// Two may come (the sender's silent end, the reader's): the first
	// counts, the other must not block.
	end := make(chan streamEnd, 2)
	readerDone := make(chan struct{})
	r.streamReaderDone = readerDone
	readerCtx, readerCancel := context.WithCancel(r.ctx)
	r.streamReaderStop = readerCancel
	sendErr := make(chan error, 1)
	hp, lev := r.streamDSP()
	pauses := r.watchPauses()
	r.pauseWatch = pauses
	go func() {
		// The gate opens the model's detector, which may take a moment:
		// here, not on the session's loop (the recording waits meanwhile).
		gate, closeGate := r.gate()
		defer closeGate()
		off, sent := 0, 0
		for {
			chunk, closed, err := r.pcm.next(r.ctx, off)
			if err != nil {
				if r.ctx.Err() == nil {
					sendErr <- err
				}
				return
			}
			if len(chunk) > 0 {
				off += len(chunk)
				// The recording is kept as it came; the stages make copies.
				raw := chunk
				pauses.hear(raw)
				if hp != nil {
					chunk = hp.Process(chunk)
				}
				if gate != nil {
					if hp != nil {
						gate.Hear(raw) // the filter never holds back more
					}
					chunk = gate.Push(chunk)
				}
				if len(chunk) == 0 {
					continue
				}
				if lev != nil {
					chunk = lev.Process(chunk)
				}
				if err := st.Send(chunk); err != nil {
					sendErr <- err
					return
				}
				sent += len(chunk)
				continue
			}
			if closed {
				d := pcmDuration(sent)
				r.m.update(r, func(s *Snapshot) { s.Timings.Sent = d })
				if sent > 0 && (hp != nil || lev != nil) {
					rep := dsp.Report{SpeechDB: -120, FloorDB: -120}
					if lev != nil {
						rep = lev.Report()
					}
					if hp != nil {
						rep.HighPass, rep.Clipped = true, hp.Clipped
					}
					r.noteDSP(rep)
				}
				if gate != nil {
					r.noteGate(gate)
					// A gate opened by MaxHoldMS alone is silent too: silence can echo the speech context.
					if !gate.Open() || !gate.Heard() {
						end <- streamEnd{silent: true}
						return
					}
					if gate.Dropped() > 0 {
						r.logf("info", "voice activity: held back %v of silence before the speech", pcmDuration(gate.Dropped()).Round(10*time.Millisecond))
					}
				}
				// The Final's answer must come after the recording loop
				// (listen), which has no Final to fall back from.
				select {
				case <-r.recorded:
				case <-r.ctx.Done():
					return
				}
				if err := st.Finish(); err != nil {
					sendErr <- err
				}
				return
			}
		}
	}()
	go func() {
		defer close(readerDone)
		events := st.Events()
		cleanupReady := (<-chan struct{})(r.svcResolved)
		stop := (<-chan struct{})(r.stop)
		stopped := false
		pendingLive := ""
		pendingStable := ""
		pendingPieces := make([]string, 0)
		piecesBroken := false
		noteStop := func() {
			if stop == nil {
				return
			}
			select {
			case <-stop:
				stop = nil
				stopped = true
				pendingLive = ""
			default:
			}
		}
		replayPieces := func() {
			if len(pendingPieces) == 0 && !piecesBroken {
				return
			}
			if r.kindNow() == store.KindTranscribe && !r.settings.Features.Transcribe.CleanAfterStop && r.transcribeCleanup() {
				if piecesBroken {
					r.earlyCleanup().stop()
				} else {
					stable := ""
					for _, delta := range pendingPieces {
						stable += delta
						r.hearPiece(stable)
					}
				}
			}
			pendingPieces = nil
			pendingStable = ""
			piecesBroken = false
		}
		handleCleanupReady := func() bool {
			if r.streamReaderOff.Load() {
				return true
			}
			cleanupReady = nil
			noteStop()
			replayPieces()
			if pendingLive != "" && !stopped && !r.liveOff {
				r.hearLive(pendingLive)
			}
			pendingLive = ""
			return false
		}
		handleEvent := func(ev asr.Event, ok bool) bool {
			if r.streamReaderOff.Load() {
				return true
			}
			if !ok {
				r.streamReaderOff.Store(true)
				end <- streamEnd{err: &asr.Error{Kind: asr.KindProtocol, Detail: "the stream ended without a final result"}}
				return true
			}
			switch ev.Kind {
			case asr.EventPartial:
				noteStop()
				text := r.inScript(ev.Text, "")
				r.hearPartial(text)
				if cleanupReady == nil {
					if !stopped && !r.liveOff {
						r.hearLive(text)
					}
				} else if !stopped && !r.liveOff {
					pendingLive = text
				}
				r.m.update(r, func(s *Snapshot) { s.Partial = text })
			case asr.EventCandidate:
				r.hearCandidate(r.inScript(ev.Text, ""))
			case asr.EventPiece:
				stable := r.inScript(ev.Text, "")
				r.endLive()
				pendingLive = ""
				if cleanupReady == nil {
					r.hearPiece(stable)
				} else if !piecesBroken {
					if !strings.HasPrefix(stable, pendingStable) {
						piecesBroken = true
						pendingPieces = nil
						pendingStable = stable
					} else {
						pendingPieces = append(pendingPieces, strings.Clone(stable[len(pendingStable):]))
						pendingStable = stable
					}
				}
			case asr.EventFinal:
				r.streamReaderOff.Store(true)
				res := ev.Result
				res.Text = ev.Text
				pendingLive = ""
				end <- streamEnd{res: res}
				return true
			case asr.EventError:
				r.streamReaderOff.Store(true)
				pendingLive = ""
				end <- streamEnd{err: ev.Err}
				return true
			}
			return false
		}
		for {
			select {
			case ev, ok := <-events:
				if handleEvent(ev, ok) {
					return
				}
			case <-cleanupReady:
				if handleCleanupReady() {
					return
				}
			case <-stop:
				stop = nil
				stopped = true
				pendingLive = ""
			case <-readerCtx.Done():
				return
			case err := <-sendErr:
				// The reader usually has the real reason; give it a moment.
				timer := time.NewTimer(500 * time.Millisecond)
				select {
				case ev, ok := <-events:
					if ok && ev.Kind == asr.EventError {
						err = ev.Err
					}
				case <-timer.C:
				case <-readerCtx.Done():
					timer.Stop()
					return
				}
				timer.Stop()
				if r.streamReaderOff.Load() {
					return
				}
				r.streamReaderOff.Store(true)
				end <- streamEnd{err: asr.NetError(r.ctx, "", err)}
				return
			}
		}
	}()
	return end
}

// stopStreamReader stops callbacks, cancels the independent wait, and closes
// the stream synchronously before bounding only the reader join to two seconds.
// The Close contract itself is synchronous; this timeout does not bound Close.
func (r *run) stopStreamReader(stream asr.Stream) bool {
	if r.streamReaderDone == nil {
		if stream != nil {
			stream.Close()
		}
		return true
	}
	r.streamReaderOff.Store(true)
	if r.streamReaderStop != nil {
		r.streamReaderStop()
	}
	if stream != nil {
		stream.Close()
	}
	timer := time.NewTimer(2 * time.Second)
	defer timer.Stop()
	select {
	case <-r.streamReaderDone:
		r.streamReaderDone, r.streamReaderStop, r.stream = nil, nil, nil
		return true
	case <-timer.C:
		r.streamReaderDone, r.streamReaderStop, r.stream = nil, nil, nil
		return false
	}
}

// salvage is the text a stream whose Final failed had (asr.Salvager:
// its pieces or its preview), else the preview the snapshot shows.
func (r *run) salvage(st asr.Stream) string {
	if sv, ok := st.(asr.Salvager); ok {
		if text := strings.TrimSpace(sv.Salvage()); text != "" {
			return text
		}
	}
	return strings.TrimSpace(r.m.snapshot(r).Partial)
}

// vadParams are the local voice activity detection's parameters, and
// false when the settings turn it off (settings.VAD).
func (r *run) vadParams() (vad.Params, bool) {
	v := r.settings.Audio.VAD
	if v.Off {
		return vad.Params{}, false
	}
	return vad.Params{
		OnsetDB: v.OnsetDB, OffsetDB: v.OffsetDB, MinLevelDB: v.MinLevelDB, HangoverMS: v.HangoverMS,
		LeadMS: v.LeadMS, TailMS: v.TailMS, LongGapMS: v.LongGapMS, GapKeepMS: v.GapKeepMS,
		PreRollMS: v.PreRollMS, MaxHoldMS: v.MaxHoldMS,
	}.Resolved(), true
}

// dspParams are the sound processing's parameters (settings.Clean), and
// false when the settings turn it off.
func (r *run) dspParams() (dsp.Params, bool) {
	c := r.settings.Audio.Clean
	if c.Off || c.HighPassOff && c.LevelOff {
		return dsp.Params{}, false
	}
	return dsp.Params{
		HighPassOff: c.HighPassOff, LevelOff: c.LevelOff, HighPassHz: c.HighPassHz,
		TargetDB: c.TargetDB, MaxGainDB: c.MaxGainDB, LoudDB: c.LoudDB, MaxCutDB: c.MaxCutDB,
		NoiseCeilDB: c.NoiseCeilDB, CeilingDB: c.CeilingDB,
	}.Resolved(), true
}

// prepare is what a file transcriber gets of the recording pcm: processed
// (internal/dsp: the high-pass filter, one gain from the speech, the
// limiter) and without its leading and trailing silence, long pauses
// shortened (internal/vad), each when the settings have it on; false when
// the detection finds no speech at all (nothing is sent). The voice
// activity model finds the speech when there is one (vad_model.go); else
// the energy detection runs on the filtered recording and on the
// original, and keeps the speech either finds. pcm itself is not changed:
// the history keeps it.
func (r *run) prepare(pcm []byte) ([]byte, bool) {
	p, vadOn := r.vadParams()
	dp, dspOn := r.dspParams()
	upload := pcm
	vadAudio := pcm
	var an vad.Analysis
	switch {
	case dspOn:
		f := dsp.ProcessFile(pcm, asr.SampleRate, dp, p)
		upload, an = f.PCM, f.Analysis
		vadAudio = f.VADPCM
		if len(vadAudio) == 0 {
			vadAudio = upload
		}
		r.noteDSP(f.Report)
	case vadOn:
		an = vad.Analyze(pcm, asr.SampleRate, p)
	}
	if !vadOn {
		return upload, true
	}
	// Run neural VAD on the Split-Bus VAD audio (full-denoise sidechain in
	// noisy environments, or high-pass + leveled audio in quiet/whisper rooms)
	// so heavy cabin/cafe noise does not fool Silero while ASR keeps the
	// conservative Observation Addition wet/dry blend.
	if m, ok := r.modelAnalysis(vadAudio, an); ok {
		an = m
	}
	if !an.Speech {
		r.logf("info", "voice activity: no speech (noise floor %.0f dBFS, loudest %.0f dBFS)", an.FloorDB, an.PeakDB)
		return nil, false
	}
	c := vad.Compact(upload, asr.SampleRate, an, p)
	if c.Changed {
		r.logf("info", "voice activity: %d segments, sending %v of %v", len(an.Segments), c.Kept.Round(10*time.Millisecond), c.Original.Round(10*time.Millisecond))
	}
	return c.PCM, true
}

// noteDSP logs what the sound processing did and puts it in the snapshot
// (and so in the history entry).
func (r *run) noteDSP(rep dsp.Report) {
	var stages []string
	if rep.HighPass {
		stages = append(stages, "highpass")
	}
	if rep.Denoise {
		stages = append(stages, "denoise")
	}
	if rep.Level {
		stages = append(stages, "level")
	}
	desc := strings.Join(stages, "+")
	speech := "no speech"
	if rep.SpeechDB > -120 {
		speech = fmt.Sprintf("speech %.1f dBFS", rep.SpeechDB)
	}
	extra := ""
	if rep.MinGainDB != rep.MaxGainDB {
		extra = fmt.Sprintf(" (%+.1f…%+.1f)", rep.MinGainDB, rep.MaxGainDB)
	}
	r.logf("info", "sound: %s, %s over a floor of %.0f dBFS, gain %+.1f dB%s, %d samples limited, %d clipped by the filter",
		desc, speech, rep.FloorDB, rep.GainDB, extra, rep.Limited, rep.Clipped)
	gain := math.Round(rep.GainDB*10) / 10
	r.dsp, r.gainDB = desc, gain
	r.m.update(r, func(s *Snapshot) { s.DSP, s.GainDB = desc, gain })
}

// streamDSP are the stages a streaming speech model's audio goes through:
// the high-pass filter before the gate, the level stage after it; nil
// when the settings turn them off.
func (r *run) streamDSP() (*dsp.HighPass, *dsp.Leveler) {
	dp, ok := r.dspParams()
	if !ok {
		return nil, nil
	}
	var hp *dsp.HighPass
	var lev *dsp.Leveler
	if !dp.HighPassOff {
		hp = dsp.NewHighPass(asr.SampleRate, dp.HighPassHz)
	}
	if !dp.LevelOff {
		vp, _ := r.vadParams()
		lev = dsp.NewLeveler(asr.SampleRate, dp, vp)
	}
	return hp, lev
}

// The loudest sample of a recording from a muted input, and from one that
// was silent all the way through.
const (
	mutedPeak  = 2   // -84 dBFS: digital silence, but for a rounding
	silentPeak = 100 // -50 dBFS
)

// silence is why the recording has nothing in it: a muted input, or near
// silence throughout; nil when it has sound.
func (r *run) silence() *Problem {
	pcm, err := r.pcm.bytes()
	if err != nil || len(pcm) < 2 {
		return nil
	}
	peak := 0
	for i := 0; i+1 < len(pcm); i += 2 {
		v := int(int16(binary.LittleEndian.Uint16(pcm[i:])))
		peak = max(peak, v, -v)
	}
	switch {
	case peak <= mutedPeak:
		return &Problem{Code: ProblemMicMuted}
	case peak <= silentPeak:
		return &Problem{Code: ProblemNoSpeech}
	}
	return nil
}

// endWordless ends a recording without words. Silence leaves no trace. A
// recording with sound in it is kept in the history, for Retry: the voice
// activity detection or the model may be wrong.
func (r *run) endWordless() {
	problem := r.silence()
	if problem == nil && pcmDuration(r.pcm.size()) >= r.m.cfg.MinRecording {
		r.recognitionFailed = true
		r.finish(Done, &Problem{Code: ProblemNoWords}, "", finishOpts{})
		return
	}
	if problem == nil {
		problem = &Problem{Code: ProblemNoSpeech}
	}
	r.logf("info", "nothing heard: %s", problem.Code)
	total := r.now().Sub(r.m.snapshot(r).StartedAt)
	r.m.end(r, Done, func(s *Snapshot) { s.Problem, s.Timings.Total = problem, total }, nil)
}

// pcmDuration is how long n bytes of the recording's PCM play.
func pcmDuration(n int) time.Duration {
	return time.Duration(n/2) * time.Second / asr.SampleRate
}

// isCancelled reports whether a capture error is the end of a job that
// Stop discarded (cancelled after Config.StopGrace).
func isCancelled(err error, stopped bool) bool {
	var pe *proto.Error
	return stopped && errors.As(err, &pe) && pe.Code == proto.CodeCancelled
}
