package omni

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/omni/omnitest"
)

// TestContextEcho: sentences of the recognition context that the model wrote
// go when the same audio recognised without the context does not have them.
// What the user said stays as it was recognised with the context.
func TestContextEcho(t *testing.T) {
	const role, mail = "我是产品经理。", "我每天打开邮箱查看邮件。"
	said := tone(2*time.Second, 0.3)
	// Silero's own tuning finds no speech in a click, which is still sent.
	click := slices.Concat(silence(300*time.Millisecond), tone(100*time.Millisecond, 0.3), silence(300*time.Millisecond))
	for _, c := range []struct {
		name, prompt string
		hints        []string
		text, plain  string // recognised with the context, and without ("-": fails)
		pcm          []byte
		want         string
		finals       int
	}{
		{"noise", role, nil, role, "Okay.", click, "", 2},
		{"noise, nothing heard", role, nil, role, "嗯。", said, "", 2},
		{"noise, half a sentence", mail, nil, "查看邮件。", " ", said, "", 2},
		{"in place of what was said", role, nil, role, "Open reminder.", said, "Open reminder.", 2},
		{"in place of the end of what was said", role, nil, "先开会。" + role, "先开会。然后把报告发给小李。", said, "先开会。然后把报告发给小李。", 2},
		{"in place of the start of what was said", role, nil, role + "明天再说。", "把报告发给小李。明天再说。", said, "把报告发给小李。明天再说。", 2},
		{"after names that are spelled out without it", role, nil, "用 SGLang 和 vLLM 部署。" + role, "用 S G 浪和 V L L M 部署。", said, "用 SGLang 和 vLLM 部署。", 2},
		{"more words without the context, but no speech", role, nil, "嗨。" + role, "Okay, thank you very much.", click, "嗨。", 2},
		{"after what was said", role, nil, "用 SGLang 部署。" + role, "用 S G 浪部署。", said, "用 SGLang 部署。", 2},
		{"before what was said", role, nil, role + "用 SGLang 部署。", "用 S G 浪部署。", said, "用 SGLang 部署。", 2},
		{"twice, said once", role, nil, role + role, "我是产品经理。", said, role, 2},
		{"with a short sentence", "谢谢你。" + role, nil, "谢谢你。" + role, " ", said, "", 2},
		{"with a short sentence that was said", "谢谢你。" + role, nil, "谢谢你。" + role, "谢谢你。", said, "谢谢你。", 2},
		{"then a term", role, []string{"SGLive"}, role + "SGLive", " ", said, "", 2},
		{"after a term", role, []string{"SGLive"}, "SGLive。" + role, " ", said, "", 2},
		{"after a term that was said", role, []string{"SGLive"}, "SGLive。" + role, "SGLive。", said, "SGLive。", 2},
		{"read aloud", role, nil, role, "我是产品经历。", said, role, 2},
		{"a command the context has", mail, nil, "打开邮箱", "打开油箱", said, "打开邮箱", 2},
		{"a word of the context", "SGLive is a voice assistant.", nil, "SGLive", " ", said, "SGLive", 1},
		{"other speech", role, nil, "他是产品经理。", " ", said, "他是产品经理。", 1},
		{"the check fails beside speech", role, nil, "先开会。" + role, "-", said, "先开会。", 2},
		{"the check fails on noise", role, nil, role, "-", click, "", 2},
		{"the check fails on speech", role, nil, role, "-", said, "error", 2},
	} {
		t.Run(c.name, func(t *testing.T) {
			o := omnitest.Opts{Text: c.text, NoPromptText: c.plain}
			if c.plain == "-" {
				o.FailAt = 2
			}
			f := newFake(t, o, nil)
			res, err := qwenWithVAD(t, f).Transcribe(context.Background(), asr.FileRequest{
				Audio: c.pcm, Format: "pcm", SampleRate: sampleRate, Lang: "zh", Prompt: c.prompt, Hints: c.hints})
			got := res.Text
			if err != nil {
				got = "error"
			}
			if finals := f.records("final"); got != c.want || len(finals) != c.finals {
				t.Errorf("%q (%v) after %d requests, want %q after %d", got, err, len(finals), c.want, c.finals)
			}
		})
	}
}

// TestContextEchoKeepsHints: the chunk after an echo is recognised with the
// language and the context again.
func TestContextEchoKeepsHints(t *testing.T) {
	const prompt = "我是产品经理。"
	f := newFake(t, omnitest.Opts{Text: prompt, NoPromptText: "好的。"}, nil)
	res, err := f.asr(t, ASRFast).Transcribe(context.Background(), asr.FileRequest{
		Audio: tone(100*time.Second, 0.3), Format: "pcm", SampleRate: sampleRate, Lang: "zh", Prompt: prompt})
	finals := f.records("final")
	if err != nil || res.Text != "好的。好的。" || len(finals) != 4 {
		t.Fatalf("%q, %v, %d requests", res.Text, err, len(finals))
	}
	if second := finals[2].Fields; second["prompt"] != prompt || second["language"] == "" {
		t.Errorf("the second chunk's request: %v", second)
	}
}

// TestMossContextEcho: MOSS's hotwords echoed on noise go too.
func TestMossContextEcho(t *testing.T) {
	f := newFake(t, omnitest.Opts{Text: "Zephyria, Voxt, SGLang, Omni.", NoPromptText: "Okay."}, withServers(t, "moss_transcribe_diarize_server"))
	res, err := f.asr(t, ASRMoss).Transcribe(context.Background(), asr.FileRequest{
		Audio: tone(time.Second, 0.3), Format: "pcm", SampleRate: sampleRate, Lang: "en", Hints: []string{"Zephyria", "Voxt", "SGLang", "Omni"}})
	if finals := f.records("final"); err != nil || res.Text != "Okay." || len(finals) != 2 {
		t.Errorf("%q, %v, %d requests", res.Text, err, len(finals))
	}
}

// TestTermRunEcho: a run of dictionary terms at the end, after a comma as well,
// goes when the same audio recognised again has speech in its place. Names that
// the user said stay, also when they are misspelled without the context.
func TestTermRunEcho(t *testing.T) {
	terms := []string{"SGLang", "SGLang Omni", "SGLive", "vLLM", "vLLM Omni", "Voxt"}
	const said = "以及我觉得，S G live有一个非常需要提升体验的地方，就是启动速度。"
	const names = "SGLang、SGLang Omni、SGLive、vLLM、vLLM Omni、Voxt。"
	speech := tone(2*time.Second, 0.3)
	click := slices.Concat(silence(300*time.Millisecond), tone(100*time.Millisecond, 0.3), silence(300*time.Millisecond))
	for _, c := range []struct {
		name        string
		text, plain string // recognised with the terms, and without ("-": fails)
		echo        bool   // the terms follow text, in the order they are sent
		pcm         []byte
		want        string
		finals      int
	}{
		// Jiaxin Deng's three.
		{"after a comma", "以及我觉得，SGLang Omni 、SGLive、vLLM、vLLM Omni，Voxt。", said, false, speech, said, 2},
		{"after a full stop", "以及我觉得。SGLang Omni、SGLive、vLLM、vLLM Omni、Voxt。", said, false, speech, said, 2},
		{"a list in the speech", "我们支持SGLang、SGLang Omni、SGLive、vLLM。", "我们支持S G 浪、S G 浪 Omni、S G live、V L L M。", false, speech, "我们支持SGLang、SGLang Omni、SGLive、vLLM。", 2},

		{"the whole list after a comma", "以及我觉得，", said, true, speech, said, 2},
		{"after no mark", "以及我觉得", said, true, speech, said, 2},
		{"part of the list", "以及我觉得，SGLive、vLLM、vLLM Omni。", said, false, speech, said, 2},
		{"in the place of all of the speech", " ", said, true, speech, said, 2},
		{"after all of the speech", "先开会。", "先开会。", true, speech, "先开会。", 3},
		{"after all of the speech, which has a name", "先看 SGLive。", "先看 S G live。", true, speech, "先看 SGLive。", 3},
		{"after a name that was said", "以及我觉得，Voxt，", said, true, speech, said, 2},
		{"on noise", " ", "Okay.", true, click, "", 3},
		{"on noise that is heard as words", " ", "在《西游记》中，孙悟空是齐天大圣。", true, click, "", 3},

		{"only the names, misspelled without the context", names, "S G 浪、S G 浪 Omni、S G live、V L L M、V L L M Omni、Vox T。", false, speech, names, 2},
		{"only the names, in Chinese without the context", names, "爱思吉浪、爱思吉浪、爱思吉来福、威艾艾姆。", false, speech, names, 2},
		// The speaker read a list of names, as in Shuo Wu's runs of the real
		// model: in the other order the model hears the names in the user's.
		{"only the names, heard in part with the terms reversed", names, "爱思吉浪、爱思吉浪、爱思吉来福、威艾艾姆。", false, speech, names, 2},
		{"names after speech, heard in part with the terms reversed", "以及我觉得，SGLang Omni、SGLive、vLLM、Voxt。", "以及我觉得，飞呀飞呀飞呀飞呀。", false, speech, "以及我觉得，SGLang Omni、SGLive、vLLM、Voxt。", 2},
		{"names heard again with the terms reversed", "以及我觉得，SGLang Omni、SGLive、vLLM、Voxt。", "以及我觉得，飞呀飞呀飞呀飞呀。", false, speech, "以及我觉得，SGLang Omni、SGLive、vLLM、Voxt。", 2},
		{"the check with the terms reversed fails", "以及我觉得，SGLive、vLLM、vLLM Omni。", said, false, speech, "以及我觉得，SGLive、vLLM、vLLM Omni。", 2},
		{"names in another order", "我们支持vLLM、SGLive、SGLang。", said, false, speech, "我们支持vLLM、SGLive、SGLang。", 1},
		{"two names", "我们支持SGLang、SGLive。", said, false, speech, "我们支持SGLang、SGLive。", 1},
		{"names before the end", "SGLang、SGLive、vLLM 都要更新。", said, false, speech, "SGLang、SGLive、vLLM 都要更新。", 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			o := omnitest.Opts{Text: c.text, NoPromptText: c.plain, Echo: c.echo}
			prompt := "我是产品经理。"
			if c.echo { // the terms alone
				prompt = ""
			}
			switch {
			case c.name == "the check with the terms reversed fails":
				o.FailAt = 2
			case strings.HasSuffix(c.name, "heard in part with the terms reversed"):
				o.Answers = []string{c.text, "SGLang Omni、SGLive、vLLM、Voxt。"}
			case c.name == "names heard again with the terms reversed":
				o.Answers = []string{c.text, "以及我觉得，Voxt、vLLM、SGLive、SGLang Omni。"}
			case c.finals == 2 && c.want != c.text: // the turned terms are heard properly
				o.SentPrompt = strings.TrimSpace(prompt + "\n" + strings.Join(terms, "\n"))
			}
			f := newFake(t, o, nil)
			res, err := qwenWithVAD(t, f).Transcribe(context.Background(), asr.FileRequest{
				Audio: c.pcm, Format: "pcm", SampleRate: sampleRate, Lang: "zh", Prompt: prompt, Hints: terms})
			finals := f.records("final")
			if err != nil || res.Text != c.want || len(finals) != c.finals {
				t.Fatalf("%q (%v) after %d requests, want %q after %d", res.Text, err, len(finals), c.want, c.finals)
			}
			if c.finals > 2 {
				sent := strings.TrimSpace(prompt + "\nVoxt\nvLLM Omni\nvLLM\nSGLive\nSGLang Omni\nSGLang")
				if got := finals[1].Fields["prompt"]; got != sent {
					t.Errorf("the second request's context: %q", got)
				}
				if finals[2].Fields["prompt"] != "" || finals[1].Samples != finals[0].Samples {
					t.Errorf("the other requests: %+v", finals[1:])
				}
			}
		})
	}
}

// TestLiveTermRunEcho: the pieces of a live recording and its rest are checked
// the same way, and the checks leave the session's position alone.
func TestLiveTermRunEcho(t *testing.T) {
	const said = "这一段说的是启动速度。"
	var twoPieces func(*testing.T)
	f := newFake(t, omnitest.Opts{Text: "这一段，", NoPromptText: said, Echo: true, SentPrompt: "SGLang\nSGLive\nVoxt"}, func(c *Config) { twoPieces = watchLog(c, "piece 2 of the recording") })
	st, err := piecesASR(t, f).Open(context.Background(), asr.StreamRequest{SampleRate: sampleRate, Lang: "zh", Hints: []string{"SGLang", "SGLive", "Voxt"}})
	if err != nil {
		t.Fatal(err)
	}
	sendAll(t, st, speechAndPauses(3))
	twoPieces(t)
	if err := st.Finish(); err != nil {
		t.Fatal(err)
	}
	evs := drain(t, st)
	if last := evs[len(evs)-1]; last.Kind != asr.EventFinal || last.Text != strings.Repeat(said, 3) {
		t.Fatalf("final %+v", last)
	}
	for _, r := range f.records("final") {
		if r.Fields["prompt"] != "SGLang\nSGLive\nVoxt" && (r.Fields["realtime_session"] != "" || r.Fields["realtime_piece_end"] != "") {
			t.Errorf("a check goes through the session: %v", r.Fields)
		}
	}
}
