package main

import (
	"strconv"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// TestTabHintIsLearnt: the pill's "Tab to switch mode" shows in the first
// five recordings that can switch, or until two switches, and the count
// is the settings': a restart does not teach it again.
func TestTabHintIsLearnt(t *testing.T) {
	var saved settings.Setup
	var h tabHintCount
	see := func(s session.Snapshot) bool {
		show, recording, switched := h.see(s, saved)
		if recording {
			saved.TabHintRecordings++
		}
		if switched {
			saved.TabHintSwitches++
		}
		return show
	}
	rec := func(id string, kind store.Kind) session.Snapshot {
		return session.Snapshot{ID: id, Kind: kind, State: session.Recording, Switchable: true}
	}
	for i := range 5 {
		id := "r" + strconv.Itoa(i)
		if !see(rec(id, store.KindTranscribe)) || !see(rec(id, store.KindTranscribe)) {
			t.Fatalf("recording %d: no hint", i+1)
		}
	}
	if see(rec("r5", store.KindTranscribe)) {
		t.Fatal("the sixth recording still shows the hint")
	}

	saved, h = settings.Setup{}, tabHintCount{}
	if !see(rec("s0", store.KindTranscribe)) || !see(rec("s0", store.KindTranslate)) {
		t.Fatal("one switch hid the hint")
	}
	if see(rec("s0", store.KindRewrite)) {
		t.Fatal("the second switch left the hint")
	}
	if saved.TabHintSwitches != 2 || saved.TabHintRecordings != 1 {
		t.Fatalf("saved %+v", saved)
	}

	h = tabHintCount{} // a restart: the settings remember
	if see(rec("after", store.KindTranscribe)) {
		t.Fatal("the hint came back after a restart")
	}
}
