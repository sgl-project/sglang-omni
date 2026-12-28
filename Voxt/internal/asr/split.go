package asr

import (
	"context"
	"strings"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/sgl-project/sglang-omni/Voxt/internal/vad"
)

// SplitPCM cuts PCM16 mono at rate Hz (0: SampleRate) into pieces of at
// most max bytes. Each cut falls in the quietest 100 ms of the piece's
// last quarter, so it lands in a pause rather than inside a word.
func SplitPCM(pcm []byte, rate, max int) [][]byte {
	if rate <= 0 {
		rate = SampleRate
	}
	max &^= 1
	if max <= 0 {
		return [][]byte{pcm}
	}
	win, n := rate/10, max/2
	var out [][]byte
	for len(pcm) > max {
		cut := max
		if n-n*3/4 >= win {
			cut = vad.Quietest(pcm, n*3/4, n, win) * 2
		}
		out = append(out, pcm[:cut])
		pcm = pcm[cut:]
	}
	return append(out, pcm)
}

// TranscribeInPieces transcribes a PCM recording whose WAV upload would
// pass maxWAV bytes (or req.MaxBytes, when smaller): it splits it with SplitPCM, sends the pieces one by
// one through one, and joins their text. Smaller recordings and other
// formats go to one as they are.
func TranscribeInPieces(ctx context.Context, req FileRequest, maxWAV int, one func(context.Context, FileRequest) (Result, error)) (Result, error) {
	const header = 44
	if req.MaxBytes > header && req.MaxBytes < maxWAV {
		maxWAV = req.MaxBytes
	}
	if req.Format != "pcm" || header+len(req.Audio) <= maxWAV {
		return one(ctx, req)
	}
	start := time.Now()
	var all Result
	var texts []string
	for _, piece := range SplitPCM(req.Audio, req.SampleRate, maxWAV-header) {
		r := req
		r.Audio = piece
		res, err := one(ctx, r)
		if err != nil {
			return Result{}, err
		}
		if t := strings.TrimSpace(res.Text); t != "" {
			texts = append(texts, t)
		}
		if all.Lang == "" {
			all.Lang = res.Lang
		}
		if res.Usage.Seconds <= 0 {
			res.Usage.Seconds = Duration(piece, req.SampleRate).Seconds()
		}
		all.Usage.Parts = append(all.Usage.Parts, res.Usage)
		all.Duration += res.Duration
		all.Model = res.Model
	}
	all.Text = JoinText(texts)
	all.Latency = time.Since(start)
	return all, nil
}

// JoinText joins sentences: with a space between two that meet in a
// spaced script (Latin, Cyrillic…), with nothing where either side is
// Chinese, Japanese or Korean, or full-width punctuation. (Voxt joins
// with a space everywhere, which puts spaces between Chinese sentences.)
func JoinText(parts []string) string {
	var b strings.Builder
	for i, p := range parts {
		if i > 0 {
			last, _ := utf8.DecodeLastRuneInString(b.String())
			first, _ := utf8.DecodeRuneInString(p)
			if !wide(last) && !wide(first) && !unicode.IsSpace(last) {
				b.WriteByte(' ')
			}
		}
		b.WriteString(p)
	}
	return b.String()
}

// wide reports a rune of a script written without spaces, or full-width
// punctuation.
func wide(r rune) bool {
	return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul, unicode.Thai, unicode.Lao, unicode.Khmer, unicode.Myanmar) ||
		(r >= 0x3000 && r <= 0x303F) || (r >= 0xFF00 && r <= 0xFFEF)
}
