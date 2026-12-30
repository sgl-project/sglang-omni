//go:build windows

package main

import (
	"bufio"
	"encoding/json"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestOwningApp: a recording made in a browser's audio service (a child
// chrome.exe) or in an app's WebView2 (msedgewebview2 under ms-teams) counts
// for the app; a process of another program records for itself.
func TestOwningApp(t *testing.T) {
	table := map[uint32]processEntry{
		1:   {parent: 0, program: "explorer"},
		10:  {parent: 1, program: "chrome"},
		11:  {parent: 10, program: "chrome"}, // the audio service
		20:  {parent: 1, program: "ms-teams"},
		21:  {parent: 20, program: "msedgewebview2"},
		22:  {parent: 21, program: "msedgewebview2"},
		30:  {parent: 1, program: "zoom"},
		40:  {parent: 41, program: "loop"},
		41:  {parent: 40, program: "loop"}, // reused pids in a cycle
		50:  {parent: 999, program: "orphan"},
		60:  {parent: 1, program: "voxt"},
		61:  {parent: 60, program: "voxtnew-helper"},
		100: {parent: 100, program: "self"},
	}
	for pid, want := range map[uint32]uint32{11: 10, 10: 10, 22: 20, 21: 20, 30: 30, 50: 50, 61: 61, 100: 100, 7: 7} {
		if got := owningApp(pid, table); got != want {
			t.Errorf("owningApp(%d) = %d, want %d", pid, got, want)
		}
	}
	if got := owningApp(40, table); got != 40 && got != 41 {
		t.Errorf("owningApp in a cycle = %d", got)
	}
	if programName("POWERPNT.EXE") != "powerpnt" || programName("ms-teams.exe") != "ms-teams" {
		t.Error("programName")
	}
}

// TestMicWatchSendsChanges: mic.watch answers the apps recording now and,
// while on, sends mic.changed only when they change; off, it stops reading.
func TestMicWatchSendsChanges(t *testing.T) {
	wire := &lockedBuffer{}
	server := &helperServer{output: bufio.NewWriter(wire), shutdown: make(chan struct{})}
	defer close(server.shutdown)
	watch := newMicWatch(server)
	tick := make(chan time.Time)
	watch.ticks = func() (<-chan time.Time, func()) { return tick, func() {} }
	// read sends one tick, then another: the loop takes the second only
	// once it is done with the first.
	read := func() { tick <- time.Now(); tick <- time.Now() }
	var mu sync.Mutex
	apps := []proto.App{{PID: 30, BundleID: "win32.zoom", Name: "Zoom"}}
	reads := 0
	watch.generate = func(params proto.MicWatchParams) proto.MicUsers {
		mu.Lock()
		defer mu.Unlock()
		reads++
		return proto.MicUsers{Apps: append([]proto.App{}, apps...)}
	}
	server.mic = watch
	first := watch.set(proto.MicWatchParams{On: true})
	if len(first.Apps) != 1 || first.Apps[0].Name != "Zoom" {
		t.Fatalf("answer %+v", first)
	}
	changes := func() []string {
		var out []string
		for _, line := range strings.Split(strings.TrimSpace(wire.String()), "\n") {
			if strings.Contains(line, `"method":"`+proto.MethodMicChanged+`"`) {
				out = append(out, line)
			}
		}
		return out
	}
	read()
	if n := len(changes()); n != 0 {
		t.Fatalf("%d mic.changed with nothing changed", n)
	}
	mu.Lock()
	apps = nil // Zoom let go of the microphone
	mu.Unlock()
	read()
	sent := changes()
	if len(sent) != 1 {
		t.Fatalf("%d mic.changed after Zoom stopped, want 1", len(sent))
	}
	var message struct {
		Params proto.MicUsers `json:"params"`
	}
	if err := json.Unmarshal([]byte(sent[0]), &message); err != nil || message.Params.Apps == nil || len(message.Params.Apps) != 0 {
		t.Errorf("mic.changed %q: %v", sent[0], err)
	}
	watch.set(proto.MicWatchParams{On: false})
	mu.Lock()
	before := reads
	mu.Unlock()
	// The loop sees the watch off and ends: at this tick, or already while
	// it finished the last one, when nothing takes the tick.
	select {
	case tick <- time.Now():
	case <-time.After(time.Second):
	}
	select {
	case tick <- time.Now():
		t.Error("the watch still reads after it went off")
	case <-time.After(200 * time.Millisecond):
	}
	mu.Lock()
	after := reads
	mu.Unlock()
	if after != before {
		t.Errorf("off: %d more reads", after-before)
	}
}

// TestMicUsersNowLive reads this computer's recording apps, without
// recording: VOXTNEW_MIC_LIVE=1 while an app such as Teams, Zoom or a
// browser's meeting uses the microphone.
func TestMicUsersNowLive(t *testing.T) {
	if os.Getenv("VOXTNEW_MIC_LIVE") == "" {
		t.Skip("set VOXTNEW_MIC_LIVE=1 while an app records from the microphone")
	}
	var users proto.MicUsers
	if err := inMTA(func() { users = micUsersNow(proto.MicWatchParams{On: true, Slides: []string{"powerpnt"}}) }); err != nil {
		t.Fatal(err)
	}
	t.Logf("in a call: %v", othersPlayingNow().Others)
	t.Logf("recording: %+v, presenting %q", users.Apps, users.Presenting)
	if len(users.Apps) == 0 {
		t.Error("no app records from the microphone")
	}
}

// TestOthersInCall: an app is in a call when it records and plays, also
// through its helper processes (Teams' WebView2 plays, Teams records); the
// helper and Voxt are not, nor an app that only plays.
func TestOthersInCall(t *testing.T) {
	table := map[uint32]processEntry{
		10: {parent: 1, program: "voxt"}, 11: {parent: 10, program: "voxtnew-helper"},
		20: {parent: 1, program: "ms-teams"}, 21: {parent: 20, program: "msedgewebview2"},
		30: {parent: 1, program: "spotify"},
	}
	for _, tc := range []struct {
		name               string
		recording, playing []uint32
		want               bool
	}{
		{"Teams records, its WebView2 plays", []uint32{20}, []uint32{21}, true},
		{"only music plays", []uint32{}, []uint32{30}, false},
		{"Voxt records and plays its cues", []uint32{11}, []uint32{10}, false},
		{"Teams records, Spotify plays", []uint32{20}, []uint32{30}, false},
	} {
		if got := othersInCall(tc.recording, tc.playing, table, 11); got != tc.want {
			t.Errorf("%s: %v, want %v", tc.name, got, tc.want)
		}
	}
}
