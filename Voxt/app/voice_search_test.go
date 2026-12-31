package main

import (
	"context"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/websearch"
)

func TestSearchRequiresSecondTap(t *testing.T) {
	for _, stopped := range []bool{false, true} {
		a := &app{}
		a.web = &searchBridge{out: make(chan any, 4), recording: "mine", stopped: stopped}
		a.searchSpeech(session.Snapshot{ID: "other", State: session.Done, Raw: "private"})
		if len(a.web.out) != 0 {
			t.Fatal("unrelated speech leaked")
		}
		end := session.Snapshot{ID: "mine", State: session.Done, Raw: "spoken", Result: "changed"}
		a.searchSpeech(end)
		a.searchSpeech(end)
		if len(a.web.out) != 1 {
			t.Fatal("expected exactly one event")
		}
		got := (<-a.web.out).(searchReply)
		if stopped && (got.Op != "recognized" || got.Text != "spoken") || !stopped && got.Op != "error" {
			t.Fatal(got)
		}
	}
}

func TestSearchRoutingIdentity(t *testing.T) {
	a := &app{}
	a.prefs.Providers.LLM = []settings.Provider{{ID: "one", Endpoint: "https://old.example", Model: "A"}}
	before := a.searchModelID("one")
	a.prefs.Providers.LLM[0].Endpoint = "https://new.example"
	if before == a.searchModelID("one") {
		t.Fatal("a new recipient must be reselected")
	}
	x := websearch.Config{Service: "Custom", Endpoint: "https://a.example"}
	y := websearch.Config{Service: "Custom", Endpoint: "https://b.example"}
	if searchSecret(x).Account == searchSecret(y).Account {
		t.Fatal("custom credentials collide")
	}
}

func TestSearchMicReadiness(t *testing.T) {
	for _, heard := range []bool{false, true} {
		a := &app{web: &searchBridge{recording: "voice", out: make(chan any, 5)}}
		s := session.Snapshot{ID: "voice", State: session.Recording, CapturedAt: time.Now()}
		a.searchSpeech(s)
		if len(a.web.out) != 0 {
			t.Fatal("silent frames marked ready")
		}
		want := "noInput"
		if heard {
			s.HeardAt = time.Now()
			a.searchSpeech(s)
			a.searchSpeech(s)
			if len(a.web.out) != 1 || (<-a.web.out).(searchReply).Op != "micReady" {
				t.Fatal("expected one ready event")
			}
			want = "noWords"
		}
		a.web.stopped = true
		s.State = session.Done
		s.Problem = &session.Problem{Code: session.ProblemNoWords}
		a.searchSpeech(s)
		if len(a.web.out) != 1 || (<-a.web.out).(searchReply).Op != want {
			t.Fatal(want)
		}
	}
}

func TestSearchDisconnectedPanel(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()
	b := &searchBridge{out: make(chan any, 2), cancel: cancel, recording: "mine"}
	a := &app{web: b}
	for range 10 {
		a.searchSpeech(session.Snapshot{ID: "mine", State: session.Recording, Partial: "hello"})
	}
	if len(b.out) != 1 {
		t.Fatal("partial updates did not reserve room for the final event")
	}
	b.stopped = true
	a.searchSpeech(session.Snapshot{ID: "mine", State: session.Done, Raw: "hello"})
	if len(b.out) != 2 || a.web == nil {
		t.Fatal("final event lost")
	}
	a.openSearch()
	if a.web != nil || ctx.Err() == nil {
		t.Fatal("stalled panel still owns the search")
	}
}
