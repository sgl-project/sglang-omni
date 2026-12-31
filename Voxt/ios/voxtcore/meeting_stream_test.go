package voxtcore

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
)

func TestMeetingSummarizeStreamPollLifecycle(t *testing.T) {
	chunk2Gate := make(chan struct{})
	finishGate := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)

		writeDelta := func(delta string) {
			payload, _ := json.Marshal(map[string]any{
				"id":      "cmpl-1",
				"model":   "fake-stream-llm",
				"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": delta}}},
			})
			_, _ = fmt.Fprintf(w, "data: %s\n\n", payload)
			if flusher != nil {
				flusher.Flush()
			}
		}

		writeDelta(`{"transcript_summary":{"title":"Q3 Sync","summary":"Discussed roadmap`)
		<-chunk2Gate
		writeDelta(` and pricing.","takeaways":["Lock price by Friday","Ship iOS beta"]},"todo_list":["Alice: send quote"]}`)
		<-finishGate
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	calls := &Calls{HTTP: srv.Client()}
	startParams, _ := json.Marshal(MeetingSummaryRequest{
		Segments: []SpeakerSegment{
			{ID: "seg-1", Speaker: "s1", StartMS: 1000, EndMS: 5000, Text: "Let's lock Q3 pricing by Friday.", Final: true},
		},
		SpeakerNames: map[string]string{"s1": "Alice"},
		TemplateID:   "executive",
		Instruction:  "highlight deadlines",
		Notes: []SessionNote{
			{TimestampMS: 3000, Kind: "bookmark"},
			{TimestampMS: 4000, Kind: "note", Text: "Confirm Friday deadline"},
		},
		Provider: Provider{Preset: "custom", BaseURL: srv.URL, Model: "fake-stream-llm", Key: "test-key"},
	})

	startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("ms-start", MethodMeetingSummarizeStart, startParams))
	if startErr != nil || startRes.JobID == "" {
		t.Fatalf("start failed: res=%+v err=%+v", startRes, startErr)
	}

	// Poll 1: wait for first incremental draft
	poll1Params, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: 0, WaitMS: 2000})
	poll1, err1 := decodeReply[MeetingSummaryPollResult](t, calls.Call("ms-p1", MethodMeetingSummarizePoll, poll1Params))
	if err1 != nil {
		t.Fatalf("poll1 error: %+v", err1)
	}
	if poll1.Done || poll1.Seq == 0 || poll1.Draft == nil {
		t.Fatalf("expected in-progress draft on poll1, got %+v", poll1)
	}
	if poll1.Draft.Title != "Q3 Sync" || !strings.Contains(poll1.Draft.Body, "Discussed roadmap") {
		t.Fatalf("unexpected poll1 draft: %+v", poll1.Draft)
	}

	// Release second chunk with takeaways + todos
	close(chunk2Gate)
	poll2Params, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: poll1.Seq, WaitMS: 2000})
	poll2, err2 := decodeReply[MeetingSummaryPollResult](t, calls.Call("ms-p2", MethodMeetingSummarizePoll, poll2Params))
	if err2 != nil {
		t.Fatalf("poll2 error: %+v", err2)
	}
	if poll2.Seq <= poll1.Seq || poll2.Draft == nil {
		t.Fatalf("expected seq advance and draft on poll2, got %+v", poll2)
	}
	if !slices.Equal(poll2.Draft.Takeaways, []string{"Lock price by Friday", "Ship iOS beta"}) {
		t.Fatalf("unexpected poll2 takeaways: %#v", poll2.Draft.Takeaways)
	}
	if !slices.Equal(poll2.Draft.Todos, []string{"Alice: send quote"}) {
		t.Fatalf("unexpected poll2 todos: %#v", poll2.Draft.Todos)
	}

	// Finish stream and poll for final result
	close(finishGate)
	poll3Params, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: poll2.Seq, WaitMS: 2000})
	poll3, err3 := decodeReply[MeetingSummaryPollResult](t, calls.Call("ms-p3", MethodMeetingSummarizePoll, poll3Params))
	if err3 != nil {
		t.Fatalf("poll3 error: %+v", err3)
	}
	if !poll3.Done || poll3.Result == nil || poll3.Error != "" {
		t.Fatalf("expected final result on poll3, got %+v", poll3)
	}
	if poll3.Result.Title != "Q3 Sync" || !slices.Equal(poll3.Result.Takeaways, []string{"Lock price by Friday", "Ship iOS beta"}) || len(poll3.Result.Todos) != 1 {
		t.Fatalf("unexpected final result: %+v", poll3.Result)
	}
}

func TestMeetingSummarizeStreamCancel(t *testing.T) {
	started := make(chan struct{})
	cancelled := make(chan struct{})

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		_, _ = fmt.Fprint(w, ": keepalive\n\n")
		if flusher != nil {
			flusher.Flush()
		}
		close(started)
		<-r.Context().Done()
		close(cancelled)
	}))
	defer srv.Close()

	calls := &Calls{HTTP: srv.Client()}
	startParams, _ := json.Marshal(MeetingSummaryRequest{
		Transcript: "Alice：We need to finalize the launch plan.",
		Provider:   Provider{Preset: "custom", BaseURL: srv.URL, Model: "fake-stream-llm", Key: "test-key"},
	})
	startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("msc-start", MethodMeetingSummarizeStart, startParams))
	if startErr != nil || startRes.JobID == "" {
		t.Fatalf("start failed: %+v %+v", startRes, startErr)
	}

	<-started

	cancelParams, _ := json.Marshal(MeetingSummaryCancelRequest{JobID: startRes.JobID})
	cancelRes, cancelErr := decodeReply[MeetingSummaryCancelResult](t, calls.Call("msc-cancel", MethodMeetingSummarizeCancel, cancelParams))
	if cancelErr != nil || !cancelRes.Cancelled {
		t.Fatalf("cancel failed: res=%+v err=%+v", cancelRes, cancelErr)
	}

	<-cancelled
}

func TestMeetingFollowUpRPCMultiTurnCJK(t *testing.T) {
	var capturedBody string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, _ := io.ReadAll(r.Body)
		capturedBody = string(b)
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{
			"model":"qwen-plus",
			"choices":[{"message":{"content":"张总确认企业版预算上限为五十万元，并在周五前完成法务审核。"}}]
		}`))
	}))
	defer srv.Close()

	calls := &Calls{HTTP: srv.Client()}
	reqParams, _ := json.Marshal(MeetingFollowUpRequest{
		Segments: []SpeakerSegment{
			{ID: "seg-1", Speaker: "s1", StartMS: 0, EndMS: 4000, Text: "我们先看一下今年的整体发布节奏。", Final: true},
			{ID: "seg-2", Speaker: "s2", StartMS: 4500, EndMS: 9000, Text: "企业版预算上限是五十万元，周五前法务必须审核完。", Final: true},
		},
		SpeakerNames: map[string]string{"s1": "李经理", "s2": "张总"},
		SummaryTitle: "季度预算评审",
		SummaryBody:  "讨论了发布节奏和企业版预算。",
		Todos:        []string{"周五前完成法务审核"},
		History: []MeetingFollowUpMessage{
			{Role: "user", Content: "谁负责这次预算评审？"},
			{Role: "assistant", Content: "由李经理和张总共同讨论。"},
		},
		Question:     "企业版预算上限是多少？什么时候审核完？",
		MainLanguage: "Chinese",
		Provider:     Provider{Preset: "custom", BaseURL: srv.URL, Model: "qwen-plus", Key: "test-key"},
	})

	res, rpcErr := decodeReply[MeetingFollowUpResult](t, calls.Call("mf1", MethodMeetingFollowUp, reqParams))
	if rpcErr != nil {
		t.Fatalf("followup error: %+v", rpcErr)
	}
	if !strings.Contains(res.Answer, "五十万元") {
		t.Fatalf("unexpected followup answer: %+v", res)
	}
	if res.Model != "qwen-plus" {
		t.Fatalf("expected model qwen-plus, got %q", res.Model)
	}
	// Verify system prompt contains CJK transcript with speaker names, summary, and multi-turn history
	for _, want := range []string{"张总：企业版预算上限是五十万元", "季度预算评审", "谁负责这次预算评审", "由李经理和张总共同讨论", "企业版预算上限是多少"} {
		if !strings.Contains(capturedBody, want) {
			t.Fatalf("LLM request missing %q:\n%s", want, capturedBody)
		}
	}
}

func TestMeetingSummarizeStreamDraftThrottledAndFinalPreserved(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		flusher, _ := w.(http.Flusher)
		writeDelta := func(delta string) {
			payload, _ := json.Marshal(map[string]any{
				"id":      "cmpl-throttle",
				"model":   "fake-stream-llm",
				"choices": []map[string]any{{"index": 0, "delta": map[string]any{"content": delta}}},
			})
			_, _ = fmt.Fprintf(w, "data: %s\n\n", payload)
			if flusher != nil {
				flusher.Flush()
			}
		}

		// Burst 20 rapid updates within a few milliseconds.
		writeDelta(`{"transcript_summary":{"title":"Burst","summary":"`)
		for i := 0; i < 20; i++ {
			writeDelta(fmt.Sprintf("w%d ", i))
		}
		writeDelta(`end","takeaways":["T1"]},"todo_list":["A1"]}`)
		_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
		if flusher != nil {
			flusher.Flush()
		}
	}))
	defer srv.Close()

	calls := &Calls{HTTP: srv.Client()}
	startParams, _ := json.Marshal(MeetingSummaryRequest{
		Transcript: "Alice: quick burst test.",
		Provider:   Provider{Preset: "custom", BaseURL: srv.URL, Model: "fake-stream-llm", Key: "test-key"},
	})
	startRes, startErr := decodeReply[MeetingSummaryStartResult](t, calls.Call("tb-start", MethodMeetingSummarizeStart, startParams))
	if startErr != nil || startRes.JobID == "" {
		t.Fatalf("start failed: %+v %+v", startRes, startErr)
	}

	var wakeups int
	var afterSeq uint64
	var last MeetingSummaryPollResult
	for i := 0; i < 40; i++ {
		p, _ := json.Marshal(MeetingSummaryPollRequest{JobID: startRes.JobID, AfterSeq: afterSeq, WaitMS: 2000})
		res, err := decodeReply[MeetingSummaryPollResult](t, calls.Call("tb-poll", MethodMeetingSummarizePoll, p))
		if err != nil {
			t.Fatalf("poll error: %+v", err)
		}
		afterSeq = res.Seq
		last = res
		if res.Done {
			break
		}
		wakeups++
	}

	if !last.Done || last.Result == nil {
		t.Fatalf("expected final done result, got %+v", last)
	}
	if !strings.Contains(last.Result.Body, "w19 end") {
		t.Fatalf("final result lost trailing tokens: %+v", last.Result)
	}
	if wakeups > 4 {
		t.Fatalf("expected rapid draft burst to be throttled (<=4 wakeups), got %d", wakeups)
	}
}
