package main

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctxapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

// Driving setRules through its 400ms debounced-save path blocks command-line
// updates until the latest scheduled save completes, without manually poking
// aeSavePending.
func TestCommandWaitsForDebouncedAppEnhancementSave(t *testing.T) {
	a, _, tt := aeTester(t)
	ctx := context.Background()
	savedJSON := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"Saved","enabled":true,"prompt":"Saved prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
	if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
		t.Fatal(err)
	}
	frames(tt)

	var pending []func()
	var delays []time.Duration
	a.aeSaveAfter = func(d time.Duration, fn func()) {
		delays = append(delays, d)
		pending = append(pending, fn)
	}

	incoming := []byte(`{"version":1,"groups":[{"id":"g-cmd","name":"FromCLI","enabled":true,"prompt":"CLI prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)

	// First UI edit schedules a 400ms debounced save; aeUI is synced via frames
	// so only the pending debounced save blocks setRulesForCommand.
	a.setAppEnhancementGroupEnabled("g-chat", false)
	frames(tt)
	if len(pending) != 1 || delays[0] != 400*time.Millisecond {
		t.Fatalf("scheduled callbacks = %d delays = %v, want 1 at 400ms", len(pending), delays)
	}
	if !a.aeSavePending {
		t.Fatal("aeSavePending = false after debounced setRules, want true")
	}
	if _, err := a.setRulesForCommand(ctx, incoming, false); err == nil || !strings.Contains(err.Error(), "being edited") {
		t.Fatalf("while debounced save pending: err = %v, want being edited refusal", err)
	}
	if stored := storedRules(t, a); len(stored.Groups) != 1 || !stored.Groups[0].Enabled {
		t.Fatalf("store changed before debounced save ran: %+v", stored.Groups)
	}

	// A second UI edit supersedes the first callback with a distinct name.
	a.aeUI.name = "Final UI Name"
	a.setAppEnhancementGroupName("g-chat", "Final UI Name")
	frames(tt)
	if len(pending) != 2 {
		t.Fatalf("scheduled callbacks = %d, want 2", len(pending))
	}

	// Firing the stale first callback must keep aeSavePending true, not write
	// to the store, and keep refusing CLI writes.
	pending[0]()
	if !a.aeSavePending {
		t.Fatal("stale debounced callback cleared aeSavePending")
	}
	if stored := storedRules(t, a); len(stored.Groups) != 1 || stored.Groups[0].Name != "Saved" || !stored.Groups[0].Enabled {
		t.Fatalf("store changed after stale callback: %+v", stored.Groups)
	}
	if _, err := a.setRulesForCommand(ctx, incoming, false); err == nil || !strings.Contains(err.Error(), "being edited") {
		t.Fatalf("after stale callback: err = %v, want being edited refusal", err)
	}

	// Firing the latest callback persists the distinct latest UI edit, clears
	// aeSavePending, and unblocks CLI writes.
	pending[1]()
	if a.aeSavePending {
		t.Fatal("aeSavePending stayed true after latest debounced save completed")
	}
	if stored := storedRules(t, a); len(stored.Groups) != 1 || stored.Groups[0].ID != "g-chat" || stored.Groups[0].Name != "Final UI Name" || stored.Groups[0].Enabled {
		t.Fatalf("store after debounced save: %+v", stored.Groups)
	}
	if _, err := a.setRulesForCommand(ctx, incoming, false); err != nil {
		t.Fatalf("setRulesForCommand after debounced save completed: %v", err)
	}
	frames(tt)
	if stored := storedRules(t, a); len(stored.Groups) != 1 || stored.Groups[0].ID != "g-cmd" {
		t.Fatalf("store after unblocked CLI write: %+v", stored.Groups)
	}

	// If a debounced UI save fails in the store, aeSavePending stays true so
	// subsequent CLI writes cannot overwrite the unpersisted UI edit.
	a.aeUI.name = "Unsaved on disk"
	a.setAppEnhancementGroupName("g-cmd", "Unsaved on disk")
	frames(tt)
	a.lib.close()
	pending[len(pending)-1]()
	if !a.aeSavePending {
		t.Fatal("failed debounced save cleared aeSavePending")
	}
	if _, err := a.setRulesForCommand(ctx, savedJSON, false); err == nil || !strings.Contains(err.Error(), "being edited") {
		t.Fatalf("CLI write after failed UI save: err = %v, want being edited refusal", err)
	}
}

// Concurrent UI edits interleaved with setRulesForCommand never report success
// when the command's rules do not win, never publish unapproved candidate rules
// to dictation sessions, never log a misleading saved message, and never leave
// the store or ruleBook split from aeRules.
func TestCommandRefusesConcurrentAppEnhancementEdit(t *testing.T) {
	savedJSON := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"Saved","enabled":true,"prompt":"Saved prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
	incomingJSON := []byte(`{"version":1,"groups":[{"id":"g-cmd","name":"FromCLI","enabled":true,"prompt":"CLI prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)

	assertConflictLogs := func(t *testing.T, a *app, before int) {
		t.Helper()
		entries := a.logs.Tail(50, appEnhanceSource)
		if len(entries) <= before {
			t.Fatalf("expected warning log entry, had %d before and %d after", before, len(entries))
		}
		var sawWarning bool
		for _, entry := range entries[before:] {
			if entry.Level == core.SeverityInfo && (strings.Contains(entry.Message, "saved App enhancement") || strings.Contains(entry.Message, "merged App enhancement")) {
				t.Errorf("misleading info log written on conflict: %+v", entry)
			}
			if entry.Level == core.SeverityWarning {
				sawWarning = true
			}
		}
		if !sawWarning {
			t.Errorf("no warning log written on conflict: %+v", entries[before:])
		}
	}

	t.Run("UI setRules between docs.Put and final post", func(t *testing.T) {
		a, _, tt := aeTester(t)
		ctx := context.Background()
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)

		var pending []func()
		a.aeSaveAfter = func(_ time.Duration, fn func()) { pending = append(pending, fn) }
		beforeLogs := len(a.logs.Tail(50, appEnhanceSource))

		var postCalls int
		a.postQueue = func(fn func()) {
			postCalls++
			if postCalls == 2 {
				// Strictly after docs.Put and before final main-thread commit:
				// store has candidate g-cmd, but dictation sessions must STILL
				// see the previously approved g-chat rules.
				if got := storedRules(t, a); len(got.Groups) != 1 || got.Groups[0].ID != "g-cmd" {
					t.Errorf("expected docs.Put to have written g-cmd before final post, got %+v", got.Groups)
				}
				if live, _ := a.sceneConfig().Rules(); len(live.Groups) != 1 || live.Groups[0].ID != "g-chat" {
					t.Errorf("dictation session observed unapproved candidate rules before commit: %+v", live.Groups)
				}
				a.setAppEnhancementGroupName("g-chat", "Edited in UI")
			}
			fn()
		}

		_, err := a.setRulesForCommand(ctx, incomingJSON, false)
		a.postQueue = nil
		if err == nil || !strings.Contains(err.Error(), "being edited") {
			t.Fatalf("setRulesForCommand err = %v, want being edited refusal", err)
		}
		assertConflictLogs(t, a, beforeLogs)

		// Even BEFORE the UI's 400ms debounced save fires, rollback must have
		// evicted rejected g-cmd from SQLite so quitting immediately cannot
		// resurrect the rejected CLI rules.
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" || got.Groups[0].Name != "Edited in UI" {
				t.Errorf("%s retained rejected CLI rules before debounced save: %+v", label, got.Groups)
			}
		}

		if len(pending) != 1 {
			t.Fatalf("expected 1 debounced UI save, got %d", len(pending))
		}
		pending[0]()
		if a.aeSavePending {
			t.Fatal("aeSavePending stayed true after UI debounced save ran")
		}
	})

	t.Run("UI draft edit between docs.Put and final post rolls back store and book", func(t *testing.T) {
		a, _, tt := aeTester(t)
		ctx := context.Background()
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		beforeLogs := len(a.logs.Tail(50, appEnhanceSource))

		var postCalls int
		a.postQueue = func(fn func()) {
			postCalls++
			if postCalls == 2 {
				if got := storedRules(t, a); len(got.Groups) != 1 || got.Groups[0].ID != "g-cmd" {
					t.Errorf("expected docs.Put to have written g-cmd before final post, got %+v", got.Groups)
				}
				if live, _ := a.sceneConfig().Rules(); len(live.Groups) != 1 || live.Groups[0].ID != "g-chat" {
					t.Errorf("dictation session observed unapproved candidate rules before commit: %+v", live.Groups)
				}
				// User begins typing a draft without changing aeSaveSeq.
				a.aeUI.urlIn = "slack.com"
			}
			fn()
		}

		_, err := a.setRulesForCommand(ctx, incomingJSON, false)
		a.postQueue = nil
		if err == nil || !strings.Contains(err.Error(), "being edited") {
			t.Fatalf("setRulesForCommand err = %v, want being edited refusal", err)
		}
		assertConflictLogs(t, a, beforeLogs)
		if a.aeUI.urlIn != "slack.com" {
			t.Errorf("draft urlIn = %q, want slack.com", a.aeUI.urlIn)
		}
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" || got.Groups[0].Name != "Saved" {
				t.Errorf("%s left split after draft conflict rollback: %+v", label, got.Groups)
			}
		}
	})

	t.Run("UI setRules with identical content between precheck and docs.Put", func(t *testing.T) {
		a, _, tt := aeTester(t)
		ctx := context.Background()
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		beforeLogs := len(a.logs.Tail(50, appEnhanceSource))

		var triggered bool
		a.postQueue = func(fn func()) {
			fn()
			if !triggered {
				triggered = true
				// Simulate a UI edit that normalizes to the same rules content
				// (bumping aeSaveSeq and book.gen) before docs.Put runs.
				a.setRules(cloneRules(a.aeRules))
			}
		}

		_, err := a.setRulesForCommand(ctx, incomingJSON, false)
		a.postQueue = nil
		if err == nil || !strings.Contains(err.Error(), "being edited") {
			t.Fatalf("setRulesForCommand err = %v, want being edited refusal", err)
		}
		assertConflictLogs(t, a, beforeLogs)
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" || got.Groups[0].Name != "Saved" {
				t.Errorf("%s changed after stale generation refusal: %+v", label, got.Groups)
			}
		}
	})

	t.Run("settings transfer between docs.Put and final post", func(t *testing.T) {
		a, _, tt := aeTester(t)
		ctx := context.Background()
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		beforeLogs := len(a.logs.Tail(50, appEnhanceSource))

		settingsRaw, _, err := a.lib.store.Documents().Get(ctx, settings.Key)
		if err != nil {
			t.Fatal(err)
		}
		beforeRaw, _, err := a.lib.store.Documents().Get(ctx, appctx.Key)
		if err != nil {
			t.Fatal(err)
		}
		transferredJSON := []byte(`{"version":1,"groups":[{"id":"g-sync","name":"FromSync","enabled":true,"prompt":"Synced","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)

		var postCalls int
		a.postQueue = func(fn func()) {
			postCalls++
			if postCalls == 2 {
				plan := transfer.Plan{
					Before: transfer.Data{Docs: map[string]string{settings.Key: string(settingsRaw), appctx.Key: string(beforeRaw)}},
					After:  transfer.Data{Docs: map[string]string{settings.Key: string(settingsRaw), appctx.Key: string(transferredJSON)}},
				}
				if wErr := a.transferWriter()(plan, func() error {
					return a.lib.store.Documents().Put(ctx, appctx.Key, transferredJSON)
				}); wErr != nil {
					t.Errorf("transferWriter: %v", wErr)
				}
				a.transferRefresh(plan)
			}
			fn()
		}

		_, err = a.setRulesForCommand(ctx, incomingJSON, false)
		a.postQueue = nil
		if err == nil || !strings.Contains(err.Error(), "being edited") {
			t.Fatalf("setRulesForCommand err = %v, want being edited refusal", err)
		}
		assertConflictLogs(t, a, beforeLogs)
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-sync" || got.Groups[0].Name != "FromSync" {
				t.Errorf("%s diverged after concurrent transfer: %+v", label, got.Groups)
			}
		}
	})

	t.Run("rollback store failure propagates error and keeps aeSavePending set", func(t *testing.T) {
		a, _, tt := aeTester(t)
		ctx := context.Background()
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)

		var postCalls int
		a.postQueue = func(fn func()) {
			postCalls++
			if postCalls == 2 {
				// First Put succeeded; now trigger a draft conflict AND close the
				// store so the compensating rollback Put fails.
				a.aeUI.urlIn = "slack.com"
				a.lib.close()
			}
			fn()
		}

		_, err := a.setRulesForCommand(ctx, incomingJSON, false)
		a.postQueue = nil
		if err == nil || !strings.Contains(err.Error(), "being edited") || !strings.Contains(err.Error(), "restoring stored rules failed") {
			t.Fatalf("setRulesForCommand err = %v, want rollback failure propagated", err)
		}
		if !a.aeSavePending {
			t.Fatal("aeSavePending = false after failed rollback, want true")
		}
	})

	t.Run("canceled context before final post rolls back store and prevents late publish", func(t *testing.T) {
		a, _, tt := aeTester(t)
		ctx := context.Background()
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		beforeLogs := len(a.logs.Tail(50, appEnhanceSource))

		reqCtx, cancel := context.WithCancel(ctx)
		var postCalls int
		var lateCommit func()
		a.postQueue = func(fn func()) {
			postCalls++
			if postCalls == 2 {
				// Pause final main-thread commit and cancel the request first.
				lateCommit = fn
				cancel()
				return
			}
			fn()
		}

		_, err := a.setRulesForCommand(reqCtx, incomingJSON, false)
		a.postQueue = nil
		if !errors.Is(err, context.Canceled) {
			t.Fatalf("setRulesForCommand err = %v, want context.Canceled", err)
		}
		// Rollback must have already restored SQLite before setRulesForCommand returned,
		// without waiting for the paused main-thread callback.
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" {
				t.Errorf("%s changed after canceled command before late callback: %+v", label, got.Groups)
			}
		}
		if lateCommit == nil {
			t.Fatal("expected paused final post callback")
		}
		lateCommit()
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" {
				t.Errorf("%s published canceled candidate rules on late callback: %+v", label, got.Groups)
			}
		}
		for _, entry := range a.logs.Tail(50, appEnhanceSource)[beforeLogs:] {
			if entry.Level == core.SeverityInfo && strings.Contains(entry.Message, "saved App enhancement") {
				t.Errorf("misleading saved info log after cancellation: %+v", entry)
			}
		}
	})
}

func TestCommandRespectsLLMDebugDraftAndLastGroupDeleteAndLimits(t *testing.T) {
	ctx := context.Background()
	savedJSON := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"Saved","enabled":true,"prompt":"Saved prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
	updatedJSON := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"Updated","enabled":true,"prompt":"CLI prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)

	t.Run("LLM debug unsaved group prompt blocks CLI and saving keeps page drafts", func(t *testing.T) {
		a, _, tt := aeTester(t)
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)

		var groupPreset llmDebugPreset
		for _, p := range a.llmDebugPresets() {
			if p.group == "g-chat" {
				groupPreset = p
				break
			}
		}
		if groupPreset.group == "" {
			t.Fatal("missing g-chat preset in llmDebugPresets")
		}
		a.llmDbg.preset = groupPreset.title
		a.llmDbg.filled = groupPreset.title
		a.llmDbg.filledGroup = groupPreset.group
		a.llmDbg.filledPrompt = "Saved prompt"
		a.llmDbg.prompt = "Unsaved LLM debug draft"

		if _, err := a.setRulesForCommand(ctx, updatedJSON, false); err == nil || !strings.Contains(err.Error(), "being edited") {
			t.Fatalf("with unsaved LLM debug draft: err = %v, want being edited refusal", err)
		}

		// Saving the prompt from LLM debug keeps other App enhancement page
		// drafts intact while syncing aeUI.prompt.
		a.aeUI.urlIn = "keep.example.com"
		a.aeUI.keyCustom = true
		a.useLLMDebugPrompt(groupPreset)
		frames(tt)
		if a.aeUI.urlIn != "keep.example.com" || !a.aeUI.keyCustom || a.aeUI.prompt != "Unsaved LLM debug draft" {
			t.Fatalf("useLLMDebugPrompt lost drafts or failed to sync prompt: urlIn=%q keyCustom=%v prompt=%q", a.aeUI.urlIn, a.aeUI.keyCustom, a.aeUI.prompt)
		}

		// Once those unrelated drafts are cleared, CLI is unblocked (stale
		// aeUI.prompt does not linger) and llmDbg baseline resets for reload.
		a.aeUI.urlIn, a.aeUI.keyCustom = "", false
		if _, err := a.setRulesForCommand(ctx, updatedJSON, false); err != nil {
			t.Fatalf("after useLLMDebugPrompt: err = %v, want nil", err)
		}
		if a.llmDbg.filled != "" || a.llmDbg.filledGroup != "" {
			t.Errorf("llmDbg baseline not cleared: filled=%q filledGroup=%q", a.llmDbg.filled, a.llmDbg.filledGroup)
		}

		// Visiting LLM debug without modifying the prompt, then saving a new
		// prompt in App enhancement page must not trigger a false conflict.
		a.llmDbg.filled = groupPreset.title
		a.llmDbg.filledGroup = groupPreset.group
		a.llmDbg.filledPrompt = "CLI prompt"
		a.llmDbg.prompt = "CLI prompt"
		frames(tt)
		a.aeUI.prompt = "Edited on page"
		a.setAppEnhancementGroupPrompt("g-chat", "Edited on page")
		frames(tt)
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatalf("stale unchanged LLM debug cache falsely blocked CLI: %v", err)
		}
	})

	t.Run("deleting last group clears stale url and autoKey drafts", func(t *testing.T) {
		a, _, tt := aeTester(t)
		if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
			t.Fatal(err)
		}
		frames(tt)

		a.aeUI.urlIn = "draft.example.com"
		a.aeUI.keyCustom = true
		a.deleteAppEnhancementGroup("g-chat")
		frames(tt)

		if _, err := a.setRulesForCommand(ctx, updatedJSON, false); err != nil {
			t.Fatalf("CLI write after deleting last group failed: %v", err)
		}
	})

	t.Run("merge exceeding 1 MB formatted output is refused", func(t *testing.T) {
		a, _, _ := aeTester(t)
		bigPrompt := strings.Repeat("a", 600*1024)
		first, err := appctx.Format(appctx.Rules{
			Version: appctx.Version,
			Groups:  []appctx.Group{{ID: "g-1", Name: "One", Enabled: true, Prompt: bigPrompt, Features: appctx.DefaultFeatures}},
		})
		if err != nil {
			t.Fatal(err)
		}
		second, err := appctx.Format(appctx.Rules{
			Version: appctx.Version,
			Groups:  []appctx.Group{{ID: "g-2", Name: "Two", Enabled: true, Prompt: bigPrompt, Features: appctx.DefaultFeatures}},
		})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := a.setRulesForCommand(ctx, first, false); err != nil {
			t.Fatalf("first 600KB set: %v", err)
		}
		if _, err := a.setRulesForCommand(ctx, second, true); err == nil || !strings.Contains(err.Error(), "1 MB") {
			t.Fatalf("oversize merge: err = %v, want 1 MB refusal", err)
		}
		if len(a.aeRules.Groups) != 1 || a.aeRules.Groups[0].ID != "g-1" {
			t.Fatalf("rules changed after oversize merge: %+v", a.aeRules.Groups)
		}
	})

	t.Run("RemoveExcept keeps active app-enhancement socket", func(t *testing.T) {
		dir := t.TempDir()
		sock := filepath.Join(dir, appctxapi.SocketName)
		oldFile := filepath.Join(dir, "old.db")
		if err := os.WriteFile(sock, []byte("endpoint"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(oldFile, []byte("old"), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := datadir.RemoveExcept(dir, appctxapi.SocketName); err != nil {
			t.Fatalf("RemoveExcept: %v", err)
		}
		if _, err := os.Stat(sock); err != nil {
			t.Errorf("socket removed: %v", err)
		}
		if _, err := os.Stat(oldFile); !os.IsNotExist(err) {
			t.Errorf("old file still exists: %v", err)
		}
	})
}
