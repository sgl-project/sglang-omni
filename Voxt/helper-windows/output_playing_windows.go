//go:build windows

package main

// output.playing on Windows, as the Mac helper's othersPlaying: whether an
// app other than the helper and Voxt is in a call, recording and playing
// at once. WASAPI's active sessions say which processes record and play;
// an app's helper processes (a browser's audio service, Teams' WebView2)
// count for the app, as in mic.watch.

import (
	"os"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

func othersPlayingNow() proto.OutputPlayingResult {
	var others bool
	_ = inMTA(func() { // nothing read: none in a call
		recording, err := activeSessionProcesses(dataFlowCapture)
		if err != nil || len(recording) == 0 {
			return
		}
		playing, err := activeSessionProcesses(dataFlowRender)
		if err != nil {
			return
		}
		others = othersInCall(recording, playing, processTable(), uint32(os.Getpid()))
	})
	return proto.OutputPlayingResult{Others: others}
}

// othersInCall: an app that records and plays, the helper (self) and its
// parent aside.
func othersInCall(recording, playing []uint32, table map[uint32]processEntry, self uint32) bool {
	own := map[uint32]bool{self: true, table[self].parent: true}
	records := map[uint32]bool{}
	for _, pid := range recording {
		if owner := owningApp(pid, table); !own[pid] && !own[owner] {
			records[owner] = true
		}
	}
	for _, pid := range playing {
		if owner := owningApp(pid, table); !own[pid] && !own[owner] && records[owner] {
			return true
		}
	}
	return false
}
