package omni

import (
	"context"
	"slices"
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
