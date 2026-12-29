package meeting

import (
	"context"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// inScript writes recognised Chinese in script, "zh-Hans" or "zh-Hant"
// (TrackASR.Script; "" keeps the speech model's), as dictation does
// (#4534): with the language left to it, Whisper mixes the scripts in a
// sentence (11-25: 嵐 and 為 in a Simplified meeting). Text in another
// language stays: said is the language the model reported ("" when it
// did not), and kana marks Japanese either way.
func inScript(text, said, script string) string {
	if script == "" || text == "" {
		return text
	}
	if c := lang.Canonical(said); c != "" && c != "zh" && c != "yue" {
		return text
	}
	if strings.ContainsFunc(text, func(c rune) bool { return unicode.In(c, unicode.Hiragana, unicode.Katakana) }) {
		return text
	}
	return lang.RenderChineseScript(text, script)
}

// spokenAs is recognised text as the track's dictionary writes it
// (TrackASR.Spoken; nil: as recognised).
func spokenAs(text string, spoken func(string) string) string {
	if spoken == nil || text == "" {
		return text
	}
	return spoken(text)
}

// scriptedFile and scriptedDiarizer write their results in script, with
// the dictionary's terms (spoken).
type scriptedFile struct {
	asr.FileTranscriber
	script string
	spoken func(string) string
}

func (s scriptedFile) Transcribe(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	res, err := s.FileTranscriber.Transcribe(ctx, req)
	return resultInScript(res, s.script, s.spoken), err
}

type scriptedDiarizer struct {
	asr.Diarizer
	script string
	spoken func(string) string
}

func (s scriptedDiarizer) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	res, err := s.Diarizer.Diarize(ctx, req)
	return resultInScript(res, s.script, s.spoken), err
}

func resultInScript(res asr.Result, script string, spoken func(string) string) asr.Result {
	res.Text = spokenAs(inScript(res.Text, res.Lang, script), spoken)
	if len(res.Segments) > 0 {
		segs := make([]asr.SpeakerSegment, len(res.Segments))
		for i, s := range res.Segments {
			s.Text = spokenAs(inScript(s.Text, res.Lang, script), spoken)
			segs[i] = s
		}
		res.Segments = segs
	}
	return res
}
