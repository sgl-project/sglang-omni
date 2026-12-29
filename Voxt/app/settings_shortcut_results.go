package main

import (
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"maps"
	"os"
	"path/filepath"
	"sync"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/hotkey"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

type probeResult string

const (
	probePassed    probeResult = "matched"
	probeUnmatched probeResult = "unmatched"
	probeSkipped   probeResult = "skipped"
	retestID                   = "retest"
	resultsFile                = "shortcut-tests.json"
)

func (r probeResult) pending() bool { return r == probeUnmatched || r == probeSkipped }

// Identify the configured shortcut independently of row order and language.
// Never store the user's actual test input, listener names or typed text.
func (row settingsShortcutRowViewState) resultKey(f settings.Features) string {
	bindings := hotkey.HotkeysOf(f, row.Feature)
	if !row.HasShortcut || row.Index >= len(bindings) {
		return ""
	}
	keys := bindings[row.Index].Keys
	if c, err := hotkey.Parse(keys); err == nil {
		keys = c.String()
	}
	return fmt.Sprintf("%x", sha256.Sum256([]byte(fmt.Sprintf("%s/%s/%d", row.Feature, keys, row.Trigger))))
}

type shortcutResults struct {
	entries  map[string]probeResult
	revision uint64
	writes   sync.WaitGroup
	mu       sync.Mutex
	written  uint64
}

// Called before showing the first window. Keep the results outside settings
// export: a successful shortcut on this Mac may fail on another one.
func (a *app) loadShortcutResults() {
	data, err := os.ReadFile(filepath.Join(a.home(), resultsFile))
	if errors.Is(err, os.ErrNotExist) {
		return
	}
	var entries map[string]probeResult
	if err == nil {
		err = json.Unmarshal(data, &entries)
	}
	if err != nil {
		log.Printf("load shortcut tests: %v", err)
		return
	}
	a.keyRec.history = &shortcutResults{entries: entries}
	a.pruneShortcutResults()
}

func (a *app) pruneShortcutResults() {
	h := a.keyRec.history
	if h == nil || len(h.entries) == 0 {
		return
	}
	valid := make(map[string]bool)
	for _, row := range a.shortcutsSettingsModel().Rows {
		if row.HasShortcut {
			valid[row.resultKey(a.prefs.Features)] = true
		}
	}
	before := len(h.entries)
	maps.DeleteFunc(h.entries, func(key string, r probeResult) bool { return !valid[key] || r != probePassed && !r.pending() })
	if before != len(h.entries) {
		a.saveShortcutResults()
	}
}

func (a *app) rememberShortcut(s *shortcutStep, result probeResult) {
	if s == nil || s.key == "" {
		return
	}
	if a.keyRec.history == nil {
		a.keyRec.history = &shortcutResults{}
	}
	h := a.keyRec.history
	if h.entries == nil {
		h.entries = make(map[string]probeResult)
	}
	if h.entries[s.key] == result {
		return
	}
	h.entries[s.key] = result
	a.saveShortcutResults()
}

// Serialize snapshots and ignore late older writes. Quit waits for pending
// saves, including a match followed immediately by closing the app.
func (a *app) saveShortcutResults() {
	h := a.keyRec.history
	h.revision++
	revision, entries := h.revision, maps.Clone(h.entries)
	path := filepath.Join(a.home(), resultsFile)
	h.writes.Add(1)
	a.async(func() {
		defer h.writes.Done()
		h.mu.Lock()
		defer h.mu.Unlock()
		if h.written >= revision {
			return
		}
		h.written = revision
		if err := datadir.WriteJSON(path, entries); err != nil {
			log.Printf("save shortcut tests: %v", err)
		}
	})
}
