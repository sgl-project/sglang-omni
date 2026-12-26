package omni

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// The Speech context of #5224's and #5558's reproductions, and how the
// accurate model writes it back for a sound: with a comma added.
const (
	echoPrompt  = "Speaker is a software engineer discussing SGLang Omni, Voxt, and Apple Silicon MLX inference."
	echoWritten = "Speaker is a software engineer discussing SGLang, Omni, Voxt, and Apple Silicon MLX inference."
)

func TestPromptTail(t *testing.T) {
	// Traditional characters: the model writes the context in the script of its hint.
	chinese := "說話人是軟件工程師，正在討論 SGLang Omni、Voxt 和 Apple Silicon 上的 MLX 推理。"
	twice := echoPrompt + " " + echoWritten
	for _, c := range []struct {
		name, prompt, text string
		cutOff             bool
		kept               string // the text before the echo; the whole text: none
	}{
		{"the context", echoPrompt, echoPrompt, false, ""},
		{"a comma added", echoPrompt, echoWritten, false, ""},
		{"its second half", echoPrompt, "SGLang Omni, Voxt, and Apple Silicon MLX inference.", false, ""},
		{"a word left out", echoPrompt, "SGLang, Voxt, and Apple Silicon MLX inference", false, ""},
		{"after speech", echoPrompt, "Send it. " + echoWritten, false, "Send it."},
		{"twice, after a sentence with a dot in it", echoPrompt, "We use v2.2 now. " + twice, false, "We use v2.2 now."},
		{"until the budget ended it", echoPrompt, twice + " Speaker is a softw", true, ""},
		{"a part of a word when the budget did not end it", echoPrompt, twice + " Speaker is a softw", false, twice + " Speaker is a softw"},
		{"a short context, whole", "Voxt notes", "Voxt notes.", false, "Voxt notes."},
		{"a one-word context", "Voxt", "Voxt.", false, "Voxt."},
		{"Chinese, in the other script", chinese, "说话人是软件工程师，正在讨论 SGLang Omni、Voxt 和 Apple Silicon 上的 MLX 推理。", false, ""},
		{"Chinese, its second half", chinese, "SGLang Omni、Voxt 和 Apple Silicon 上的 MLX 推理。\n", false, ""},
		{"four of its words", echoPrompt, "SGLang, Voxt, and MLX.", false, "SGLang, Voxt, and MLX."},
		{"one of its words", echoPrompt, "Voxt.", false, "Voxt."},
		{"a short context, in part", "Voxt notes", "Voxt.", false, "Voxt."},
		{"its words in another order", echoPrompt, "Inference of Apple Silicon is a speaker.", false, "Inference of Apple Silicon is a speaker."},
		{"a word that is not its own", echoPrompt, "I am a software engineer discussing SGLang Omni.", false, "I am a software engineer discussing SGLang Omni."},
		{"not at the end", echoPrompt, "I read it aloud. " + echoPrompt + " That was it.", false, "I read it aloud. " + echoPrompt + " That was it."},
		{"words of the model's own", echoPrompt, "Oh.", false, "Oh."},
		{"no context", "", echoPrompt, false, echoPrompt},
	} {
		kept := c.text
		if cut, _ := promptTail(c.text, c.prompt, c.cutOff); cut >= 0 {
			kept = strings.TrimSpace(c.text[:cut])
		}
		if kept != c.kept {
			t.Errorf("%s: promptTail(%q) keeps %q, want %q", c.name, c.text, kept, c.kept)
		}
	}
}

func TestSaidToo(t *testing.T) {
	said := echoWords(echoPrompt)
	for _, c := range []struct {
		plain, kept string
		want        bool
	}{
		// What the models wrote without the context for a chime, a door and voices in the background.
		{"Oh.", "", false},
		{"", "", false},
		{"Thump. Thump. Thump. Thump. Thump. Thump. Thump. Thump.", "", false},
		{"We're going to have a great time.", "", false},
		// And for the context read aloud: the names spelled apart or misheard.
		{"Speaker is a software engineer discussing SG Lang Omni, Voxed, and Apple Silicon MLX inference.", "", true},
		{"Sclonomine, plus an apple silicon emulsion.", "", false},
		// The text before the context is not counted as the context.
		{"We use it now. Speaker is a software engineer discussing Scan Omni, Vox, and Apple Silicon M1X inference.", "We use it now.", true},
		{"Speaker is a software engineer.", "Speaker is a software engineer.", false},
	} {
		if got := saidToo(said, c.plain, c.kept); got != c.want {
			t.Errorf("saidToo(%q after %q) = %v, want %v", c.plain, c.kept, got, c.want)
		}
	}
	if half := echoWords("SGLang Omni, Voxt, and Apple Silicon MLX inference."); !saidToo(half, "Sclonomine, plus an apple silicon emulsion.", "") {
		t.Error("the second half of the context, said 50 dB down, counts as said")
	}
	if names := echoWords("SGLang, Voxt, MLX."); !saidToo(names, "S. G. Lang, Vox, M. L. X.", "") {
		t.Error("names spelled apart count as said")
	}
	if first := echoWords("I work on LLM serving."); !saidToo(first, "Work on LLM serving.", "") {
		t.Error("a misheard single-letter first word does not match inside a later word and hide the rest")
	}
	prefix := "We discussed SGLang Omni Voxt and Apple Silicon MLX inference."
	if suffix := echoWords("and Apple Silicon MLX inference."); saidToo(suffix, prefix, prefix) {
		t.Error("when plain equals kept, kept's own tail does not corroborate an invented suffix")
	}
	if tail := echoWords("and Apple Silicon MLX inference."); !saidToo(tail, "We talked about in France. And Apple Silicon MLX inference.", "We talked about inference.") {
		t.Error("an unmatched word in kept does not jump across the next sentence to consume it")
	}
}

// TestFinalPromptEcho: the Speech context the model wrote for a sound
// that is not speech goes (#5558), on Silero's own answer when it hears
// no speech in the audio, else on the same audio recognised without the
// context. The context stays when it was said.
func TestFinalPromptEcho(t *testing.T) {
	// The fake Silero takes a tone for speech; its own tuning leaves out
	// one shorter than 250 ms, as the real one does a chime.
	sound := append(tone(150*time.Millisecond, 0.3), silence(2*time.Second)...)
	speech := tone(2*time.Second, 0.3)
	type result struct {
		text   string
		finals []omnitest.Record
		asked  []omnitest.Record // of Silero
	}
	transcribeWith := func(t *testing.T, o omnitest.Opts, withVAD bool, audio []byte, hints ...string) result {
		t.Helper()
		f := newFake(t, o, nil)
		a := f.asr(t, ASRAccurate)
		if withVAD {
			a = qwenWithVAD(t, f)
		}
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: audio, Format: "pcm", SampleRate: sampleRate, Lang: "en", Prompt: echoPrompt, Hints: hints})
		if err != nil {
			t.Fatal(err)
		}
		return result{res.Text, f.records("final"), f.records("vad-timestamps")}
	}

	t.Run("a sound Silero does not take for speech", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: echoWritten, NoPromptText: "Oh."}, true, sound, "SGLang", "Voxt")
		if r.text != "" || len(r.finals) != 1 {
			t.Errorf("%q, %d Final requests, want no text and no second request", r.text, len(r.finals))
		}
		// Asked twice: before the request with no shortest speech, about the answer at its own tuning.
		if len(r.asked) != 2 || r.asked[0].Fields["min_speech_duration_ms"] != "0" || r.asked[1].Fields["min_speech_duration_ms"] != "250" || r.asked[1].Fields["threshold"] != "0.5" {
			t.Errorf("Silero was asked %+v", r.asked)
		}
	})
	t.Run("a sound Silero takes for speech", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: echoWritten, NoPromptText: "Oh."}, true, speech, "SGLang", "Voxt")
		if r.text != "" || len(r.finals) != 2 || r.finals[1].Fields["prompt"] != "" || r.finals[1].Samples != r.finals[0].Samples {
			t.Errorf("%q, Final requests %+v, want no text and the same audio asked again without the context", r.text, r.finals)
		}
	})
	t.Run("without Silero", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: echoWritten, NoPromptText: "Oh."}, false, sound)
		if r.text != "" || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want no text on the second request's evidence", r.text, len(r.finals))
		}
	})
	t.Run("the context read aloud", func(t *testing.T) {
		said := "Speaker is a software engineer discussing SG Lang Omni, Voxed, and Apple Silicon MLX inference."
		r := transcribeWith(t, omnitest.Opts{Text: echoPrompt, NoPromptText: said}, true, speech)
		if r.text != echoPrompt || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want the context kept after a second request", r.text, len(r.finals))
		}
	})
	t.Run("speech, then the context", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: "Send it. " + echoWritten, NoPromptText: "Send it."}, true, speech)
		if r.text != "Send it." || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want the speech kept", r.text, len(r.finals))
		}
	})
	t.Run("the context, then its terms", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: echoWritten + " SGLang, Voxt.", NoPromptText: "Oh."}, true, speech, "SGLang", "Voxt")
		if r.text != "" || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want no text on one second request for both checks", r.text, len(r.finals))
		}
	})
	t.Run("the context until the budget ends it", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: echoPrompt + " " + echoWritten + " Speaker is a softw", NoPromptText: "Oh.", TokenLimit: true}, true, speech)
		if r.text != "" || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want no text", r.text, len(r.finals))
		}
	})
	t.Run("four words of the context", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: "SGLang, Voxt, and MLX.", NoPromptText: "Oh."}, true, speech)
		if r.text != "SGLang, Voxt, and MLX." || len(r.finals) != 1 || len(r.asked) != 1 {
			t.Errorf("%q, %d Final requests, Silero asked %d times, want the text and nothing asked about it", r.text, len(r.finals), len(r.asked))
		}
	})
	t.Run("speech that is not the context", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: "I am a software engineer.", NoPromptText: "Oh."}, true, speech, "SGLang", "Voxt")
		if r.text != "I am a software engineer." || len(r.finals) != 1 || len(r.asked) != 1 {
			t.Errorf("%q, %d Final requests, Silero asked %d times, want the text and nothing asked about it", r.text, len(r.finals), len(r.asked))
		}
	})
	t.Run("the second request fails", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: echoWritten, FailAt: 2}, true, speech)
		if r.text != echoWritten || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want the text kept: there is no evidence against it", r.text, len(r.finals))
		}
	})
	t.Run("short context under five words is skipped", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "Voxt.", NoPromptText: "Walks."}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: sound, Format: "pcm", SampleRate: sampleRate, Lang: "en", Prompt: "Voxt"})
		if err != nil {
			t.Fatal(err)
		}
		if res.Text != "Voxt." || len(f.records("final")) != 1 || len(f.records("vad-timestamps")) != 1 {
			t.Errorf("%q, %d Final requests, %d VAD requests, want short context kept without checking", res.Text, len(f.records("final")), len(f.records("vad-timestamps")))
		}
	})
	t.Run("short spoken context sentence before echoed context", func(t *testing.T) {
		r := transcribeWith(t, omnitest.Opts{Text: "SGLang Omni. " + echoPrompt, NoPromptText: "SGLang Omni."}, true, speech)
		if r.text != "SGLang Omni." || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want the spoken sentence kept and the echo dropped", r.text, len(r.finals))
		}
	})
	t.Run("spoken context repeated by model keeps confirmed copy", func(t *testing.T) {
		repeated := strings.Join([]string{echoPrompt, echoPrompt, echoPrompt, echoPrompt, echoPrompt}, " ")
		r := transcribeWith(t, omnitest.Opts{Text: repeated, NoPromptText: echoPrompt}, true, speech)
		if r.text != echoPrompt || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want one confirmed copy kept and repetitions dropped", r.text, len(r.finals))
		}
	})
	t.Run("invented suffix matching kept tail when plain equals kept", func(t *testing.T) {
		kept := "We discussed SGLang Omni Voxt and Apple Silicon MLX inference."
		r := transcribeWith(t, omnitest.Opts{Text: kept + " And Apple Silicon MLX inference.", NoPromptText: kept}, true, speech)
		if r.text != kept || len(r.finals) != 2 {
			t.Errorf("%q, %d Final requests, want only kept", r.text, len(r.finals))
		}
	})
	t.Run("misheard first word keeps spoken context sentence", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: "I work on LLM serving.", NoPromptText: "Work on LLM serving."}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: speech, Format: "pcm", SampleRate: sampleRate, Lang: "en", Prompt: "I work on LLM serving."})
		if err != nil {
			t.Fatal(err)
		}
		if res.Text != "I work on LLM serving." || len(f.records("final")) != 2 {
			t.Errorf("%q, %d Final requests, want spoken sentence kept", res.Text, len(f.records("final")))
		}
	})
	t.Run("KeepSilence skips Silero-only drop and checks second recognition", func(t *testing.T) {
		f := newFake(t, omnitest.Opts{Text: echoPrompt, NoPromptText: echoPrompt}, nil)
		a := qwenWithVAD(t, f)
		res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: sound, Format: "pcm", SampleRate: sampleRate, Lang: "en", Prompt: echoPrompt, KeepSilence: true})
		if err != nil {
			t.Fatal(err)
		}
		if res.Text != echoPrompt || len(f.records("final")) != 2 || len(f.records("vad-timestamps")) != 0 {
			t.Errorf("%q, %d Final requests, %d VAD requests, want straight to second recognition when KeepSilence is set", res.Text, len(f.records("final")), len(f.records("vad-timestamps")))
		}
	})
	t.Run("when Silero does not answer", func(t *testing.T) {
		gate := newPieceTestGate(t)
		f := newFake(t, omnitest.Opts{Text: echoWritten, NoPromptText: "Oh.", GateURL: gate.server.URL}, nil)
		a := qwenWithVAD(t, f)
		type out struct {
			text string
			err  error
		}
		done := make(chan out, 1)
		go func() {
			res, err := a.Transcribe(context.Background(), asr.FileRequest{Audio: sound, Format: "pcm", SampleRate: sampleRate, Lang: "en", Prompt: echoPrompt})
			done <- out{res.Text, err}
		}()
		// First VAD check (speechFree) passes; first Final returns echoWritten.
		if held := gate.next(t); held.eventKind != "vad" {
			t.Fatalf("first request is %q, want vad", held.eventKind)
		} else {
			held.allow()
		}
		gate.waitForFinal(t).allow()
		// Second VAD check (noSpeech) hangs until vad.ModelTimeout cancels it,
		// then trimPrompt falls through to context-free recognition.
		if held := gate.next(t); held.eventKind != "vad" {
			t.Fatalf("third request is %q, want vad", held.eventKind)
		}
		gate.waitForCancellation(t, "vad")
		gate.waitForFinal(t).allow()
		if r := <-done; r.err != nil || r.text != "" {
			t.Errorf("%q, %v, want echo dropped after Silero timeout falls through", r.text, r.err)
		}
		if finals := f.records("final"); len(finals) != 2 {
			t.Errorf("%d Final requests, want 2", len(finals))
		}
	})
}
