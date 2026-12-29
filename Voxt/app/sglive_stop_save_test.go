package main

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// keysHelper keeps the configurations sent.
type keysHelper struct {
	helper.Supervisor
	mu   sync.Mutex
	sent []proto.HotkeyConfigureParams
}

func (h *keysHelper) Call(ctx context.Context, id, method string, params any, notify func(proto.Message)) (json.RawMessage, error) {
	if p, ok := params.(proto.HotkeyConfigureParams); ok {
		h.mu.Lock()
		h.sent = append(h.sent, p)
		h.mu.Unlock()
	}
	return h.Supervisor.Call(ctx, id, method, params, notify)
}

func (h *keysHelper) has(binding string) bool {
	h.mu.Lock()
	defer h.mu.Unlock()
	return len(h.sent) > 0 && slices.ContainsFunc(h.sent[len(h.sent)-1].Bindings, func(b proto.HotkeyBinding) bool { return b.ID == binding })
}

func (b *barApp) watchKeys() *keysHelper {
	h := &keysHelper{Supervisor: b.host.sup}
	b.host.sup = h
	return h
}

// lostSave writes nothing, with or without an error.
type lostSave struct {
	settings.Service
	err error
}

func (s lostSave) Update(context.Context, func(*settings.Settings)) error { return s.err }

// TestSGLiveStopWhileSaving: one shortcut opens and toggles the microphone, and
// only the one that opens is changed. The other stays in view, so it stops whatever
// the save does.
func TestSGLiveStopWhileSaving(t *testing.T) {
	const both = "Control+Option+S"
	for _, failed := range []bool{false, true} {
		t.Run(map[bool]string{false: "slow", true: "failed"}[failed], func(t *testing.T) {
			b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.StopShortcut.Keys = both })
			b.openSGLive(false)
			b.phase(sgliveOpen)
			b.said(stopLine(both), 1)
			old := proto.HotkeyEventParams{Binding: hotkey.SGLiveOpen(both, true), Phase: proto.PhaseTrigger, Generation: b.hotkeyGen}
			keys := b.watchKeys()
			if failed {
				b.settings = lostSave{b.settings, errors.New("the disk is full")}
			} else {
				b.settings = lostSave{b.settings, nil}
				b.sgliveEdits = append(b.sgliveEdits, func(*settings.SGLive) {}) // so that the save stays unfinished
			}

			b.saveKeys(hotkey.SGLive, 0, "F6")
			b.hotkeyFired(old)
			b.said(`{"stop":true}`, 1)
			if failed {
				b.pump("the shortcut as it was", func() bool { return b.prefs.Features.SGLive.Shortcut.Keys == both })
				b.pump("the helper to know", func() bool { return keys.has(hotkey.SGLiveOpen(both, true)) })
				b.press()
				b.said(`{"mic":true}`, 1)
			} else {
				b.pump("the helper to know", func() bool { return keys.has(hotkey.SGLiveStop) && keys.has(hotkey.SGLiveOpen("F6", false)) })
				b.fire(hotkey.SGLiveStop, proto.PhaseTrigger)
				b.said(`{"stop":true}`, 2)
				b.hotkeyFired(old)
				b.said(`{"stop":true}`, 3)
			}
			if said := b.gateway.Said(t); slices.ContainsFunc(said, func(line string) bool { return strings.HasPrefix(line, `{"stop_or_mic"`) }) {
				t.Errorf("a microphone key still asked the gateway to stop the task: %q", said)
			}
		})
	}
}

// TestSGLiveStopBeforeTheHelperKnows: the bar shows, and the gateway obeys, the
// earlier keys until the helper watches the new ones.
func TestSGLiveStopBeforeTheHelperKnows(t *testing.T) {
	for _, from := range []string{"", "Control+Option+S"} { // the second also opens SGLive
		t.Run("from "+from, func(t *testing.T) {
			b := newBarApp(t, "", func(s *settings.Settings) { s.Features.SGLive.StopShortcut.Keys = from })
			b.openSGLive(false)
			b.phase(sgliveOpen)
			press := escapeKey
			if from != "" {
				b.said(stopLine(from), 1)
				press = proto.HotkeyEventParams{Binding: hotkey.SGLiveOpen(from, true), Phase: proto.PhaseTrigger, Generation: b.hotkeyGen}
			}
			b.saveKeys(hotkey.SGLiveStop, 0, "Option+Escape")
			if b.bar.stopKeys != from { // the answer of the helper waits in the queue
				t.Fatalf("the gateway was told of %q before the helper watched it", b.bar.stopKeys)
			}
			b.hotkeyFired(press)
			b.said(`{"stop":true}`, 1)
			b.said(stopLine("Option+Escape"), 1)
		})
	}
}

// TestSGLiveStopTakesTheOpenKeys: only the stop shortcut changes, to the keys that
// already open SGLive, and back to Esc. The helper watches the same keys all along.
func TestSGLiveStopTakesTheOpenKeys(t *testing.T) {
	const keys = "Control+Option+S"
	b := newBarApp(t, "")
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.drain(50 * time.Millisecond) // the helper answers
	before := b.hotkeyGen
	b.saveKeys(hotkey.SGLiveStop, 0, keys)
	b.said(stopLine(keys), 1)
	if b.hotkeyGen == before {
		t.Error("the same configuration for keys that stop now")
	}
	b.hotkeyFired(proto.HotkeyEventParams{Binding: hotkey.SGLiveOpen(keys, false), Phase: proto.PhaseTrigger, Generation: before})
	b.said(`{"stop":true}`, 1)

	late := proto.HotkeyEventParams{Binding: b.openID(), Phase: proto.PhaseTrigger, Generation: b.hotkeyGen}
	b.saveKeys(hotkey.SGLiveStop, 0, "")
	b.said(`{"stop_keys":""}`, 1)
	b.hotkeyFired(late)
	b.said(`{"stop":true}`, 2)
	b.said(`{"mic":true}`, 0)
	b.drain(50 * time.Millisecond)
	b.press()
	b.said(`{"mic":true}`, 1)

	b.closeSGLive()
	b.saveKeys(hotkey.SGLiveStop, 0, keys)
	b.openSGLive(false)
	b.phase(sgliveOpen)
	b.said(stopLine(keys), 2) // once to each process
}
