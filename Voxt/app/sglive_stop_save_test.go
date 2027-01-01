package main

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/helper"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/sglive/sglivetest"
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

func (h *keysHelper) sends(keys string) bool {
	chord, err := hotkey.Parse(keys)
	h.mu.Lock()
	defer h.mu.Unlock()
	return err == nil && len(h.sent) > 0 && slices.ContainsFunc(h.sent[len(h.sent)-1].Bindings, func(b proto.HotkeyBinding) bool { return b.ID == hotkey.SGLive && b.Key != nil && *b.Key == chord.Code })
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

// TestSGLiveStopWhileSaving: SGLive's shortcut changes while a task runs. A press of
// the earlier keys and the keys in view stop the task whatever the save does.
func TestSGLiveStopWhileSaving(t *testing.T) {
	const from = "Control+Option+S"
	for _, failed := range []bool{false, true} {
		t.Run(map[bool]string{false: "slow", true: "failed"}[failed], func(t *testing.T) {
			b := newBarApp(t, sglivetest.ModeBusy)
			b.openSGLive(false)
			b.phase(sgliveOpen)
			b.drain(50 * time.Millisecond) // the helper answers
			old := proto.HotkeyEventParams{Binding: hotkey.SGLive, Phase: proto.PhaseTrigger, Generation: b.hotkeyGen}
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
			want := "F6"
			if failed {
				want = from
				b.pump("the shortcut as it was", func() bool { return b.prefs.Features.SGLive.Shortcut.Keys == from })
			}
			b.pump("the helper to know", func() bool { return keys.sends(want) })
			b.press()
			b.said(`{"stop_or_mic":true}`, 1)
		})
	}
}
