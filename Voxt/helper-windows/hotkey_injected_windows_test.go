//go:build windows

package main

import (
	"testing"
	"time"
	"unsafe"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
)

// injectedHotkeys has shortcuts on Control+W, one that Voxt swallows and one that
// Windows watches, without any hook in Windows.
func injectedHotkeys(t *testing.T) *windowsHotkeys {
	t.Helper()
	server := &helperServer{started: time.Now(), follow: &inputFollow{}}
	server.follow.forget()
	key, swallow, pass := 13, true, false
	config, err := makeRecognizerConfig(proto.HotkeyConfigureParams{Bindings: []proto.HotkeyBinding{
		{ID: "swallowed", Key: &key, Modifiers: map[string]string{proto.ModControl: proto.SideAny}, Behavior: proto.BehaviorTap, Swallow: &swallow},
		{ID: "registered", Key: &key, Modifiers: map[string]string{proto.ModOption: proto.SideAny}, Behavior: proto.BehaviorTap, Swallow: &pass},
	}}, 500)
	if err != nil {
		t.Fatal(err)
	}
	manager := &windowsHotkeys{
		server: server, recognizer: newHotkeyRecognizer(), registered: map[int]string{1: "registered"},
		physicalKeys: map[uint16]bool{}, physicalModifiers: map[modifierMask]bool{},
		outgoing: make(chan proto.HotkeyEventParams, 8), done: make(chan struct{}),
	}
	manager.recognizer.configure(config)
	t.Cleanup(func() {
		if manager.timer != nil {
			manager.timer.Stop()
		}
	})
	return manager
}

func (manager *windowsHotkeys) types(extraInfo uintptr, virtualKeys ...uint32) (swallowed bool) {
	for _, message := range []uintptr{windowKeyDown, windowKeyUp} {
		for _, virtualKey := range virtualKeys {
			data := lowLevelKeyboardData{virtualKey: virtualKey, extraInfo: extraInfo}
			manager.server.follow.keyboardHookCallback(0, message, unsafe.Pointer(&data))
			swallowed = manager.keyboardHookCallback(0, message, unsafe.Pointer(&data)) == 1 || swallowed
		}
	}
	return swallowed
}

func TestSGLiveKeysFireNoShortcut(t *testing.T) {
	manager := injectedHotkeys(t)
	if manager.types(sgliveInputMarker, testKeyLeftControl, testKeyW) || len(manager.outgoing) != 0 {
		t.Error("a key of SGLive fired a shortcut")
	}
	if !manager.types(0, testKeyLeftControl, testKeyW) || len(manager.outgoing) == 0 {
		t.Error("the same key of the user fired none")
	}
}

func TestSGLiveKeysFireNoRegisteredShortcut(t *testing.T) {
	manager := injectedHotkeys(t)
	manager.types(sgliveInputMarker, 0xa4, testKeyW)
	manager.registeredHotkey(1)
	if len(manager.outgoing) != 0 {
		t.Error("a key of SGLive fired a shortcut")
	}
	manager.types(0, 0xa4, testKeyW)
	for len(manager.outgoing) > 0 {
		<-manager.outgoing
	}
	manager.registeredHotkey(1)
	if len(manager.outgoing) != 1 {
		t.Error("the same key of the user fired none")
	}
}

func TestSGLiveKeysAreNotRecorded(t *testing.T) {
	manager := injectedHotkeys(t)
	manager.recording = &windowsHotkeyRecording{}
	if manager.types(sgliveInputMarker, testKeyLeftControl, testKeyW) || manager.recording == nil {
		t.Error("the recorder took a key of SGLive")
	}
}
