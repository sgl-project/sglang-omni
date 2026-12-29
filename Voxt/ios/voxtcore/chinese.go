package voxtcore

import (
	"cmp"
	"context"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// MethodScript writes text the app recognised itself (Apple Speech, the
// models on the device) in the user's Chinese script; the core's own speech
// calls take the script with the request.
const MethodScript = "text.script"

// ScriptRequest is recognised text and the script to write its Chinese in,
// "zh-Hans" or "zh-Hant" ("": as recognised).
type ScriptRequest struct {
	Text   string `json:"text"`
	Script string `json:"script"`
	// Language is the one the recogniser was set to or reported ("" when
	// unknown): text in another language than Chinese stays.
	Language string `json:"language,omitempty"`
	// Terms are the dictionary's; one written in Script keeps its spelling.
	Terms []Term `json:"terms,omitempty"`
}

type ScriptResult struct {
	Text string `json:"text"`
}

// WriteScript is req's text in req's script.
func WriteScript(req ScriptRequest) ScriptResult {
	return ScriptResult{Text: chineseWriter(req.Script, req.Terms).Write(req.Text, req.Language)}
}

func chineseWriter(script string, list []Term) lang.ChineseWriter {
	words := make([]string, 0, len(list))
	for _, t := range list {
		words = append(words, t.Term)
	}
	return lang.NewChineseWriter(script, words...)
}

// writeSegments writes each speaker's lines in w's script, in place. said is
// the language the service reported ("" when it did not).
func writeSegments(w lang.ChineseWriter, list []SpeakerSegment, said string) []SpeakerSegment {
	texts := make([]string, len(list))
	for i := range list {
		texts[i] = list[i].Text
	}
	said = cmp.Or(said, japaneseTalk(texts))
	for i := range list {
		list[i].Text = w.Write(list[i].Text, said)
	}
	return list
}

// japaneseTalk is "ja" when most of a talk's lines are in Japanese, so that
// its lines without kana (国会) stay too; else "".
func japaneseTalk(lines []string) string {
	japanese := 0
	for _, line := range lines {
		if lang.WrittenInJapanese(line) {
			japanese++
		}
	}
	if 2*japanese > len(lines) {
		return "ja"
	}
	return ""
}

// heardDiarizer notes the languages its service reports.
type heardDiarizer struct {
	asr.Diarizer
	heard *[]string
}

func (d heardDiarizer) Diarize(ctx context.Context, req asr.FileRequest) (asr.Result, error) {
	res, err := d.Diarizer.Diarize(ctx, req)
	if err == nil {
		*d.heard = append(*d.heard, res.Lang)
	}
	return res, err
}

// oneLanguage is the language all parts of a recording were reported in, ""
// when they differ or one was not.
func oneLanguage(heard []string) string {
	if len(heard) == 0 || slices.ContainsFunc(heard, func(l string) bool { return !strings.EqualFold(l, heard[0]) }) {
		return ""
	}
	return heard[0]
}

// forLocalModel is a request and its marked speech as the on-device 4B gets
// them: in Simplified, with a main language that names no script. The 4B's
// own rules (compose's templates/local), and the app's checks of its
// answers, are written in Simplified; transcribe writes the answer in the user's script.
func forLocalModel(req ProcessRequest, marked string) (ProcessRequest, string) {
	if lang.MandarinScript(req.MainLanguage) == "" {
		return req, marked
	}
	req.MainLanguage = lang.Canonical(req.MainLanguage)
	w := lang.NewChineseWriter("zh-Hans")
	list := make([]Term, len(req.Terms))
	for i, t := range req.Terms {
		list[i] = Term{Term: w.Write(t.Term, "")}
		for _, alias := range t.Aliases {
			list[i].Aliases = append(list[i].Aliases, w.Write(alias, ""))
		}
	}
	req.Terms = list
	return req, w.Write(marked, req.SpokenLanguage)
}

// targetWriter writes a translation into target: in the script its tag
// names, else in the user's. Another language's text stays.
func targetWriter(target string, req ProcessRequest) lang.ChineseWriter {
	if lang.Canonical(target) != "zh" {
		return lang.ChineseWriter{}
	}
	return chineseWriter(cmp.Or(lang.ChineseScript(target, nil), lang.MandarinScript(req.MainLanguage)), req.Terms)
}
