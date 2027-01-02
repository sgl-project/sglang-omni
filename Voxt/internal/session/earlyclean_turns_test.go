package session

import (
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
	"github.com/sgl-project/sglang-omni/Voxt/internal/compose"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm/llmtest"
)

// hasTurnsNote says whether a system prompt closes with the note of a
// dictation cleaned as one conversation (compose.TurnsNote).
func hasTurnsNote(system string) bool {
	for _, set := range []string{compose.English, compose.Chinese} {
		if strings.HasSuffix(system, "\n\n"+compose.TurnsNote(set)) {
			return true
		}
	}
	return false
}

// newLongHeadRun is a head-start run with a recording to which the test
// adds audio (record).
func newLongHeadRun(t *testing.T, model LLM) *run {
	t.Helper()
	r := newHeadRun(t, model)
	r.pcm = newPCMBuffer()
	return r
}

// record adds d of audio to the recording.
func record(r *run, d time.Duration) {
	r.pcm.append(make([]byte, int(d/time.Second)*asr.SampleRate*2))
}

// waitCleaned waits until the early clean-up has published every
// stretch queued (waitEarly sees an answer before its stretch is).
func waitCleaned(t *testing.T, r *run) {
	t.Helper()
	e := r.earlyCleanup()
	cleaned := make(chan struct{})
	go func() {
		defer close(cleaned)
		e.mu.Lock()
		defer e.mu.Unlock()
		for !e.broken && len(e.segs) < len(e.jobs) && e.ctx.Err() == nil {
			e.cond.Wait()
		}
	}()
	select {
	case <-cleaned:
	case <-time.After(5 * time.Second):
		t.Fatal("the stretches were not cleaned")
	}
}

// ownMessages are the request text's single part makes alone, as main
// sends it.
func ownMessages(t *testing.T, r *run, text string) []llm.Message {
	t.Helper()
	parts, err := compose.BuildParts(r.transcribeInput(text))
	if err != nil || len(parts) != 1 {
		t.Fatalf("parts of %q: %d, %v", text, len(parts), err)
	}
	return llmMessages(parts[0].Output)
}

// checkConversation fails unless msgs are the conversation of the user
// messages of texts and their answers, then text's request.
func checkConversation(t *testing.T, name string, msgs []llm.Message, texts, answers []string, text string) {
	t.Helper()
	if len(msgs) != 2+2*len(texts) || msgs[0].Role != llm.System || !hasTurnsNote(msgs[0].Content) ||
		msgs[len(msgs)-1] != (llm.Message{Role: llm.User, Content: compose.UserMessage(text)}) {
		t.Fatalf("%s: %d messages, system note %t, last %+v; want the note, %d turns, then %q", name, len(msgs), hasTurnsNote(msgs[0].Content), msgs[len(msgs)-1], 2*len(texts), text)
	}
	for i := range texts {
		if user, answer := msgs[1+2*i], msgs[2+2*i]; user != (llm.Message{Role: llm.User, Content: compose.UserMessage(texts[i])}) ||
			answer != (llm.Message{Role: llm.Assistant, Content: answers[i]}) {
			t.Errorf("%s: turn %d is %+v, %+v; want %q answered %q", name, i+1, user, answer, texts[i], answers[i])
		}
	}
}

// TestEarlyCleanCatchesUpAt45Seconds: with the head start, the stretches
// are cleaned from the first piece that comes at 45 s or later; the pieces
// before it are cleaned then, each a stretch of its own, in order, and
// every stretch's request is a turn of one conversation that says so even
// when it is the first.
func TestEarlyCleanCatchesUpAt45Seconds(t *testing.T) {
	answers := []string{"<output>\nOne two.\n</output>", "<output>\nThree four.\n</output>", "<output>\nFive six.\n</output>"}
	model := &fakeLLM{texts: answers}
	r := newLongHeadRun(t, model)
	record(r, 20*time.Second)
	r.hearPiece("one two.")
	record(r, 24*time.Second)
	r.hearPiece("one two. three four.")
	if r.earlyCleanup().working() || len(model.requests()) != 0 {
		t.Fatalf("%d requests before 45 s, want none", len(model.requests()))
	}
	record(r, time.Second)
	r.hearPiece("one two. three four. five six.")
	waitEarly(t, model, 3)
	reqs := model.requests()
	if len(reqs) != 3 {
		t.Fatalf("%d requests, want one per piece", len(reqs))
	}
	stretches := []string{"one two.", "three four.", "five six."}
	for i, req := range reqs {
		checkConversation(t, "stretch "+stretches[i], req.Messages, stretches[:i], answers[:i], stretches[i])
	}
	llmtest.Conversation(t, reqs)
}

// TestEarlyCleanKeepsTheSpaces: the stretches cleaned while the recording
// goes on, and the text after them, join with the white space that the text
// has between them, in a script other than Latin too.
func TestEarlyCleanKeepsTheSpaces(t *testing.T) {
	for _, said := range [][]string{
		{"हम मंगलवार को मिले।", " फिर हम घर गए।", " कल बात करेंगे।"},
		{"हम मंगलवार को मिले।", "फिर हम घर गए।", "कल बात करेंगे।"},
		{"हम मंगलवार को मिले।", "\nफिर हम घर गए।"},
	} {
		full := strings.Join(said, "")
		for stretches := 1; stretches <= len(said); stretches++ {
			if strings.HasPrefix(said[stretches-1], "\n") {
				continue // a line break comes only before the rest
			}
			model := &fakeLLM{texts: append(slices.Clone(said[:stretches]), strings.Join(said[stretches:], ""))}
			r := newLongHeadRun(t, model)
			record(r, 50*time.Second)
			for i := range stretches {
				r.hearPiece(strings.Join(said[:i+1], ""))
				waitEarly(t, model, i+1)
			}
			waitCleaned(t, r)
			if stretches == len(said) {
				if out, _, ok := r.earlyCleanup().completedCompatible(full, r.now().Add(time.Hour)); !ok || out.text != full {
					t.Errorf("all of it cleaned while recording: %t, %q, want %q", ok, out.text, full)
				}
			} else if out := r.cleanUpFirst(full); out.err != nil || out.text != full {
				t.Errorf("%d stretches and the rest: %q, %v, want %q", stretches, out.text, out.err, full)
			}
		}
	}
}

// TestEarlyCleanShortRecordingAsMain: a recording stopped before 45 s
// sends main's one request of the whole text, without the conversation.
func TestEarlyCleanShortRecordingAsMain(t *testing.T) {
	model := &fakeLLM{text: "<output>\nOne two. Three four. Five six.\n</output>"}
	r := newLongHeadRun(t, model)
	record(r, 20*time.Second)
	r.hearPiece("one two.")
	record(r, 20*time.Second)
	r.hearPiece("one two. three four.")
	full := "one two. three four. five six."
	if output := r.cleanUpFirst(full); output.err != nil || output.text != "One two. Three four. Five six." {
		t.Fatalf("output %q, %v", output.text, output.err)
	}
	reqs := model.requests()
	if len(reqs) != 1 || !slices.Equal(reqs[0].Messages, ownMessages(t, r, full)) {
		t.Fatalf("requests %+v, want main's one request of the whole text", reqs)
	}
}

// TestEarlyCleanConversationJoins: once a stretch is cleaned, the head
// start's requests and Stop's are the next message of the stretches'
// conversation; before, they are main's. An empty answer is an empty
// output in the conversation. A Rethink asks about the whole text alone.
func TestEarlyCleanConversationJoins(t *testing.T) {
	model := &fakeLLM{texts: []string{"", "<output>\nThree four.\n</output>", "<output>\nFive six.\n</output>", "<output>\nAll of it.\n</output>"}}
	r := newLongHeadRun(t, model)
	full := "one two. three four. five six."
	plan, ok, _ := r.head.prepare(full)
	if !ok || len(plan.parts) != 1 || !slices.Equal(plan.parts[0].req.Messages, ownMessages(t, r, full)) {
		t.Fatalf("head start plan %+v, %t; want main's request with no stretch cleaned", plan, ok)
	}

	record(r, 50*time.Second)
	r.hearPiece("one two.")
	waitEarly(t, model, 1)
	r.hearPiece("one two. three four.")
	waitEarly(t, model, 2)
	waitCleaned(t, r)
	stretches := []string{"one two.", "three four."}
	turnAnswers := []string{"<output>\n</output>", "<output>\nThree four.\n</output>"}
	checkConversation(t, "the second stretch", model.requests()[1].Messages, stretches[:1], turnAnswers[:1], stretches[1])

	plan, ok, _ = r.head.prepare(full)
	if !ok || len(plan.parts) != 1 {
		t.Fatalf("head start plan %+v, %t", plan, ok)
	}
	checkConversation(t, "the head start", plan.parts[0].req.Messages, stretches, turnAnswers, "five six.")
	if !slices.Equal(plan.parts[0].own, ownMessages(t, r, "five six.")) {
		t.Errorf("the head start's own messages are %+v, want the tail's request alone", plan.parts[0].own)
	}

	output := r.cleanUpFirst(full)
	if output.err != nil {
		t.Fatal(output.err)
	}
	reqs := model.requests()
	if len(reqs) != 3 {
		t.Fatalf("%d requests, want the two stretches and the tail", len(reqs))
	}
	checkConversation(t, "Stop's tail", reqs[2].Messages, stretches, turnAnswers, "five six.")
	llmtest.Conversation(t, reqs)

	r.head.drop()
	if output := r.cleanUpOutput(full, cleanupRequest{ctx: r.currentLLMContext()}); output.err != nil || output.text != "All of it." {
		t.Fatalf("Rethink output %q, %v", output.text, output.err)
	}
	if reqs = model.requests(); len(reqs) != 4 || !slices.Equal(reqs[3].Messages, ownMessages(t, r, full)) {
		t.Errorf("the Rethink asked %+v, want the whole text alone", reqs[len(reqs)-1].Messages)
	}
}

// TestHeadStartMatchesWithoutTurns: a part's request asked ahead with
// fewer turns, while a stretch was still being cleaned, is taken for the
// same part with more; another part's is not.
func TestHeadStartMatchesWithoutTurns(t *testing.T) {
	model := &fakeLLM{text: "<output>\nFive six.\n</output>"}
	r := newHeadRun(t, model)
	parts, err := compose.BuildParts(r.transcribeInput("five six."))
	if err != nil || len(parts) != 1 {
		t.Fatalf("parts: %d, %v", len(parts), err)
	}
	turn := []llm.Message{{Role: llm.User, Content: compose.UserMessage("one two.")}, {Role: llm.Assistant, Content: "<output>\nOne two.\n</output>"}}
	more := append(slices.Clone(turn), llm.Message{Role: llm.User, Content: compose.UserMessage("three four.")}, llm.Message{Role: llm.Assistant, Content: "<output>\nThree four.\n</output>"})
	early := r.partRequest("one two. three four. five six.", parts[0], turn, nil, nil)
	r.head.submit(headPlan{rest: "five six.", parts: []headPart{{partAsk: early}}}, false)
	late := r.partRequest("one two. three four. five six.", parts[0], more, nil, nil)
	if slices.Equal(early.req.Messages, late.req.Messages) || r.head.find(late) == nil {
		t.Fatal("the request with more turns did not find the one asked ahead")
	}
	resp, err := r.askPart(r.ctx, late)
	if err != nil || resp.Text != "<output>\nFive six.\n</output>" || len(model.requests()) != 1 {
		t.Errorf("answer %q, %v after %d requests; want the one asked ahead", resp.Text, err, len(model.requests()))
	}
	other, err := compose.BuildParts(r.transcribeInput("seven eight."))
	if err != nil {
		t.Fatal(err)
	}
	if r.head.find(r.partRequest("one two. three four. seven eight.", other[0], more, nil, nil)) != nil {
		t.Error("another part's request matched")
	}
	r.head.drop()
}
