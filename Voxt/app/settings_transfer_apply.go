package main

import (
	"errors"
	"reflect"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

func ruleSnapshot(d transfer.Data) (appctx.Rules, error) {
	raw := d.Docs[appctx.Key]
	if raw == "" {
		return appctx.Rules{Version: appctx.Version}, nil
	}
	return appctx.Parse([]byte(raw))
}

// Keep the dictionary lock order used by file import. Delayed saves of an
// app-rule edit must either reach the database first or stop this import.
func (a *app) transferWriter() func(transfer.Plan, func() error) error {
	lib, book, saves := a.lib, a.aeBook, &a.snip.saves
	return func(p transfer.Plan, commit func() error) error {
		if lib == nil || lib.settings == nil || lib.store == nil {
			return errors.New("library unavailable")
		}
		return lib.settings.ApplyExternal(p.After.Docs[settings.Key], func() error {
			return withDictionaryLock(lib.store.Dictionary(), func() error {
				rulesChanged := p.Before.Docs[appctx.Key] != p.After.Docs[appctx.Key]
				var next appctx.Rules
				if rulesChanged && book != nil {
					prev, err := ruleSnapshot(p.Before)
					if err != nil {
						return err
					}
					next, err = ruleSnapshot(p.After)
					if err != nil {
						return err
					}
					book.saveMu.Lock()
					defer book.saveMu.Unlock()
					book.mu.Lock()
					defer book.mu.Unlock()
					if !reflect.DeepEqual(cloneRules(prev), cloneRules(book.rules)) {
						return transfer.ErrStale
					}
				}
				if p.Before.Docs[snippet.Key] != p.After.Docs[snippet.Key] {
					saves.mu.Lock()
					defer saves.mu.Unlock()
					if saves.next != saves.written {
						return transfer.ErrStale
					}
				}
				if err := commit(); err != nil {
					return err
				}
				if rulesChanged && book != nil {
					book.rules = cloneRules(next)
					book.gen++
					book.savedGen++
				}
				return nil
			})
		})
	}
}

func (a *app) transferRefresh(p transfer.Plan) {
	a.loadDictionaryProfiles()
	a.loadDict()
	if p.Before.Docs[appctx.Key] != p.After.Docs[appctx.Key] && a.aeBook != nil {
		a.aeRules = a.aeBook.get()
		a.aeCache.valid = false
		a.aeUI.editFor = ""
		a.aeErr = ""
	}
	if p.Before.Docs[snippet.Key] != p.After.Docs[snippet.Key] {
		a.snip.loaded = false
		a.loadSnippets()
	}
	a.storageInvalidated()
}
