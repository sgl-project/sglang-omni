package main

// The socket of `Voxt app-enhancement rules` (appenhance_cli.go,
// internal/appctxapi): open while the app runs, in the default data folder,
// 0600 on Unix (authenticated loopback endpoint on Windows). It returns the
// App enhancement rules JSON or updates the store, the sessions' rule book,
// and an open App enhancement page without a restart.

import (
	"context"
	"errors"
	"fmt"
	"log"
	"path/filepath"
	"reflect"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctxapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
)

// appEnhanceSource is the logs' source of command-line rule updates.
const appEnhanceSource = "app-enhancement"

type appEnhanceSocketState struct {
	appEnhanceStop context.CancelFunc
}

// openAppEnhancementSocket runs once, when the app is ready.
func (a *app) openAppEnhancementSocket() {
	ln, err := historyapi.Listen(filepath.Join(a.home(), appctxapi.SocketName))
	if err != nil {
		log.Printf("app enhancement socket: %v", err)
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	srv := &appctxapi.Server{Rules: a.rulesForCommand, SetRules: a.setRulesForCommand}
	go func() {
		if err := srv.Serve(ctx, ln); err != nil {
			log.Printf("app enhancement socket: %v", err)
		}
	}()
	a.appEnhanceStop = cancel
}

// closeAppEnhancementSocket ends the socket when quitting.
func (a *app) closeAppEnhancementSocket() {
	if a.appEnhanceStop != nil {
		a.appEnhanceStop()
	}
}

// appEnhancementEditing reports whether the App enhancement page holds an
// unsaved edit or open draft that a command-line update would overwrite.
func (a *app) appEnhancementEditing() bool {
	if a.aeSavePending {
		return true
	}
	if strings.TrimSpace(a.aeUI.urlIn) != "" || a.aeUI.keyCustom || a.aeUI.delAsk {
		return true
	}
	if a.aeUI.appsOpen && strings.TrimSpace(a.aeUI.bundleIn) != "" {
		return true
	}
	if a.aeUI.editFor != "" {
		if g, ok := a.aeRules.Group(a.aeUI.editFor); ok && (strings.TrimSpace(a.aeUI.name) != g.Name || a.aeUI.prompt != g.Prompt) {
			return true
		}
	}
	return false
}

// rulesForCommand reads the current App enhancement rules on the main
// thread and formats them as JSON.
func (a *app) rulesForCommand(ctx context.Context) ([]byte, error) {
	type snapshot struct {
		rules appctx.Rules
		err   string
	}
	got := make(chan snapshot, 1)
	a.post(func() { got <- snapshot{rules: cloneRules(a.aeRules), err: a.aeErr} })
	select {
	case snap := <-got:
		if snap.err != "" {
			return nil, fmt.Errorf("could not read App enhancement rules: %s", snap.err)
		}
		return appctx.Format(snap.rules)
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// setRulesForCommand validates, persists, and live-reloads App enhancement
// rules from the command line, refusing when the page holds an unsaved edit.
func (a *app) setRulesForCommand(ctx context.Context, data []byte, merge bool) (appctxapi.SetResult, error) {
	incoming, err := appctx.ParseStrict(data)
	if err != nil {
		return appctxapi.SetResult{}, err
	}
	if a.lib == nil || a.lib.store == nil || a.aeBook == nil {
		return appctxapi.SetResult{}, errors.New("App enhancement rules are unavailable")
	}

	type precheck struct {
		base    appctx.Rules
		baseSeq int
		err     error
	}
	editingErr := errors.New("App enhancement is being edited in Voxt; finish the edit there, then run the command again")
	preCh := make(chan precheck, 1)
	a.post(func() {
		if a.appEnhancementEditing() {
			a.logs.Append(core.LogEntry{
				Time:    time.Now(),
				Level:   core.SeverityWarning,
				Source:  appEnhanceSource,
				Message: "App enhancement rules were not saved for the command line: they are being edited",
			})
			preCh <- precheck{err: editingErr}
			return
		}
		if merge && a.aeErr != "" {
			preCh <- precheck{err: fmt.Errorf("cannot merge App enhancement rules: existing rules could not be read (%s)", a.aeErr)}
			return
		}
		preCh <- precheck{base: cloneRules(a.aeRules), baseSeq: a.aeSaveSeq}
	})
	var pre precheck
	select {
	case pre = <-preCh:
	case <-ctx.Done():
		return appctxapi.SetResult{}, ctx.Err()
	}
	if pre.err != nil {
		return appctxapi.SetResult{}, pre.err
	}

	next := incoming
	res := appctxapi.SetResult{Groups: len(next.Groups)}
	if merge {
		merged, added, updated := appctx.Merge(pre.base, incoming)
		next = merged
		res = appctxapi.SetResult{Groups: len(next.Groups), Added: added, Updated: updated, Merged: true}
	}
	raw, err := next.Marshal()
	if err != nil {
		return appctxapi.SetResult{}, err
	}

	book, docs := a.aeBook, a.lib.store.Documents()
	saveCtx, cancel := context.WithTimeout(ctx, 5*time.Second)
	defer cancel()
	book.saveMu.Lock()
	book.mu.Lock()
	stale := !reflect.DeepEqual(cloneRules(pre.base), cloneRules(book.rules))
	if !stale {
		err = docs.Put(saveCtx, appctx.Key, raw)
		if err == nil {
			book.rules = cloneRules(next)
		}
	}
	book.mu.Unlock()
	book.saveMu.Unlock()
	if stale {
		return appctxapi.SetResult{}, editingErr
	}
	if err != nil {
		return appctxapi.SetResult{}, err
	}

	done := make(chan struct{}, 1)
	a.post(func() {
		if a.aeSaveSeq == pre.baseSeq {
			a.aeRules = cloneRules(next)
			a.aeSaveSeq++
			a.aeCache.valid = false
			a.aeUI.editFor = ""
			a.aeErr = ""
		}
		msg := fmt.Sprintf("saved App enhancement rules for the command line: %d groups, %d bytes", len(next.Groups), len(raw))
		if res.Merged {
			msg = fmt.Sprintf("merged App enhancement rules for the command line: %d added, %d updated, %d groups total, %d bytes", res.Added, res.Updated, len(next.Groups), len(raw))
		}
		a.logs.Append(core.LogEntry{Time: time.Now(), Level: core.SeverityInfo, Source: appEnhanceSource, Message: msg})
		done <- struct{}{}
	})
	select {
	case <-done:
		return res, nil
	case <-ctx.Done():
		return appctxapi.SetResult{}, ctx.Err()
	}
}
