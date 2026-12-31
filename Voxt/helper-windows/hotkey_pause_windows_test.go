//go:build windows

package main

import (
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// TestHotkeyPause: while Settings records a shortcut, a bound shortcut
// fires nothing; it fires again once the recording ends and every key is
// up, not before. An older request changes nothing.
func TestHotkeyPause(t *testing.T) {
	server := &helperServer{shutdown: make(chan struct{}), jobs: map[string]*helperJob{}, follow: &inputFollow{}}
	server.follow.forget()
	loop, err := startWindowsEventLoop(func(uintptr) {})
	if err != nil {
		t.Fatal(err)
	}
	defer loop.close()
	server.events = loop
	registeredNow := map[int]bool{1: true}
	register, unregister := registerHotKey, unregisterHotKey
	t.Cleanup(func() { registerHotKey, unregisterHotKey = register, unregister })
	registerHotKey = func(id, _ int, _ uint16) error { registeredNow[id] = true; return nil }
	unregisterHotKey = func(id int) { delete(registeredNow, id) }
	var held atomic.Bool
	manager := &windowsHotkeys{
		server: server, loop: loop, recognizer: newHotkeyRecognizer(),
		registered: map[int]string{1: "transcribe/0"}, physicalKeys: map[uint16]bool{}, physicalModifiers: map[modifierMask]bool{},
		outgoing: make(chan proto.HotkeyEventParams, 16), done: make(chan struct{}),
		keysHeld: held.Load,
	}
	key, swallow := 0x4B, false // K, a key RegisterHotKey can hold
	manager.recognizer.config.bindings = []recognizedBinding{{HotkeyBinding: proto.HotkeyBinding{ID: "transcribe/0", Key: &key, Behavior: proto.BehaviorTap, Swallow: &swallow}}}
	press := func() int {
		loop.callAndWait(func() { manager.registeredHotkey(1) })
		fired := 0
		for len(manager.outgoing) > 0 {
			<-manager.outgoing
			fired++
		}
		return fired
	}
	paused := func() (p bool) {
		loop.callAndWait(func() { p = manager.pauseGate.paused })
		return p
	}

	if press() != 1 {
		t.Fatal("the shortcut does not fire before the pause")
	}
	manager.pause(proto.HotkeyPauseParams{Paused: true, Sequence: 1})
	if press() != 0 {
		t.Fatal("the shortcut fired while a shortcut was recorded")
	}
	if registeredNow[1] {
		t.Fatal("Windows still holds the shortcut for the helper: Settings cannot record it")
	}
	held.Store(true) // the keys that ended the recording are still down
	manager.pause(proto.HotkeyPauseParams{Paused: false, Sequence: 2})
	if press() != 0 || !paused() {
		t.Fatal("resumed while a key was still held")
	}
	manager.pause(proto.HotkeyPauseParams{Paused: true, Sequence: 1}) // older: ignored
	held.Store(false)
	deadline := time.After(5 * time.Second)
	tick := time.NewTicker(10 * time.Millisecond)
	defer tick.Stop()
	for paused() {
		select {
		case <-deadline:
			t.Fatal("still paused after every key was released")
		case <-tick.C:
		}
	}
	if press() != 1 || !registeredNow[1] {
		t.Fatal("the shortcut does not fire after the recording")
	}
}
