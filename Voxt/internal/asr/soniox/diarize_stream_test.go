package soniox

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/coder/websocket"
	"github.com/sgl-project/sglang-omni/Voxt/internal/asr"
)

func TestStreamSpeakerDiarizationHandshakeAndSegments(t *testing.T) {
	var gotCfg map[string]any
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		conn, err := websocket.Accept(w, r, nil)
		if err != nil {
			return
		}
		defer conn.Close(websocket.StatusNormalClosure, "done")
		_, cfgBytes, err := conn.Read(r.Context())
		if err != nil {
			return
		}
		_ = json.Unmarshal(cfgBytes, &gotCfg)

		// Send partial with speaker 1 (string) and speaker 2 (integer)
		msg1 := `{"tokens":[{"text":"Hello ","is_final":true,"speaker":"1","start_ms":100,"end_ms":600},{"text":"team.","is_final":true,"speaker":"1","start_ms":600,"end_ms":1100},{"text":"Hi there","is_final":false,"speaker":2,"start_ms":1500,"end_ms":2200}]}`
		_ = conn.Write(r.Context(), websocket.MessageText, []byte(msg1))

		// Wait for finish empty text frame
		for {
			typ, data, err := conn.Read(r.Context())
			if err != nil {
				return
			}
			if typ == websocket.MessageText && len(data) == 0 {
				break
			}
		}
		msg2 := `{"tokens":[{"text":"Hi there!","is_final":true,"speaker":2,"start_ms":1500,"end_ms":2400}],"finished":true}`
		_ = conn.Write(r.Context(), websocket.MessageText, []byte(msg2))
	}))
	defer srv.Close()

	wsURL := "ws" + strings.TrimPrefix(srv.URL, "http")
	client, err := New(asr.Config{Endpoint: wsURL, Model: "stt-rt-v4", Key: "test-key", HTTPClient: srv.Client()})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	st, err := client.Open(ctx, asr.StreamRequest{
		SampleRate:               16000,
		EnableSpeakerDiarization: true,
	})
	if err != nil {
		t.Fatalf("Open: %v", err)
	}
	defer st.Close()

	_ = st.Send(make([]byte, 3200))
	var partials []asr.Event
	var finalEv *asr.Event

	// Wait for first partial before finishing
	select {
	case ev := <-st.Events():
		if ev.Kind != asr.EventPartial {
			t.Fatalf("expected partial, got %+v", ev)
		}
		partials = append(partials, ev)
	case <-ctx.Done():
		t.Fatal("timed out waiting for partial")
	}

	if err := st.Finish(); err != nil {
		t.Fatalf("Finish: %v", err)
	}
	for ev := range st.Events() {
		if ev.Kind == asr.EventPartial {
			partials = append(partials, ev)
		} else if ev.Kind == asr.EventFinal {
			cp := ev
			finalEv = &cp
		}
	}

	if v, _ := gotCfg["enable_speaker_diarization"].(bool); !v {
		t.Fatalf("expected enable_speaker_diarization=true in handshake, got %+v", gotCfg)
	}
	if len(partials) == 0 || len(partials[0].Result.Segments) != 2 {
		t.Fatalf("expected 2 live speaker segments in partial, got %+v", partials)
	}
	if partials[0].Result.Segments[0].Speaker != "s1" || partials[0].Result.Segments[1].Speaker != "s2" {
		t.Fatalf("unexpected partial speakers: %+v", partials[0].Result.Segments)
	}
	if finalEv == nil || len(finalEv.Result.Segments) != 2 {
		t.Fatalf("expected 2 final speaker segments, got %+v", finalEv)
	}
	if finalEv.Result.Segments[0].Text != "Hello team." || finalEv.Result.Segments[1].Text != "Hi there!" {
		t.Fatalf("unexpected final segment texts: %+v", finalEv.Result.Segments)
	}
	if finalEv.Result.Segments[1].Start != 1500*time.Millisecond || finalEv.Result.Segments[1].End != 2400*time.Millisecond {
		t.Fatalf("unexpected segment timestamps: %+v", finalEv.Result.Segments[1])
	}
}

func TestStreamSpeakerSegmentsPreserveFinalAndProvisionalTail(t *testing.T) {
	// Settled tokens for s1 followed by provisional tail tokens for the SAME speaker s1
	// must NOT merge provisional into settled so Tier-1 finalized turns stay immutable.
	settled := []serverToken{
		{Text: "First sentence.", IsFinal: true, Speaker: "1", StartMS: 100, EndMS: 900},
	}
	provisionalSameSpeaker := []serverToken{
		{Text: " Still speaking", IsFinal: false, Speaker: "1", StartMS: 950, EndMS: 1400},
	}
	segs := buildSpeakerSegments(settled, provisionalSameSpeaker)
	if len(segs) != 2 {
		t.Fatalf("expected 2 segments (settled + provisional tail), got %d: %+v", len(segs), segs)
	}
	if !segs[0].Final || segs[0].Speaker != "s1" || segs[0].Text != "First sentence." {
		t.Fatalf("expected settled segment with Final=true, got %+v", segs[0])
	}
	if segs[1].Final || segs[1].Speaker != "s1" || segs[1].Text != "Still speaking" {
		t.Fatalf("expected provisional tail segment with Final=false, got %+v", segs[1])
	}

	// Changing only Final (provisional -> settled with identical text) must change speakerSegmentsKey
	// so live stream emits an update flipping Final from false to true.
	allSettled := buildSpeakerSegments(append(settled, serverToken{Text: " Still speaking", IsFinal: true, Speaker: "1", StartMS: 950, EndMS: 1400}), nil)
	if len(allSettled) != 1 || !allSettled[0].Final {
		t.Fatalf("expected merged settled segment with Final=true, got %+v", allSettled)
	}
	if speakerSegmentsKey(segs) == speakerSegmentsKey(allSettled) {
		t.Fatalf("expected speakerSegmentsKey to differ between provisional and settled states")
	}

	// Different speaker provisional tail also stays Final=false while settled stays Final=true.
	provisionalOther := []serverToken{
		{Text: "Reply in progress", IsFinal: false, Speaker: "2", StartMS: 1500, EndMS: 2000},
	}
	segsOther := buildSpeakerSegments(settled, provisionalOther)
	if len(segsOther) != 2 || !segsOther[0].Final || segsOther[1].Final {
		t.Fatalf("expected [Final=true, Final=false], got %+v", segsOther)
	}
}
