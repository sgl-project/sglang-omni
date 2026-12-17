package main

import (
	"context"
	"encoding/base64"
	"errors"
	"maps"
	"slices"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

type transferCredential interface {
	Get() (string, error)
	Set(string) error
	Delete() error
}

var transferSecret = func(id string) transferCredential {
	return secrets.Key("settings-sync."+id, "Voxt settings sync")
}

func (a *app) loadTransferPreferences() {
	x := &a.transferUI
	if x.busy || x.loaded {
		return
	}
	x.busy = true
	n := x.generation
	db := a.transferPath()
	a.async(func() {
		p, err := transfer.LoadPreferences(db)
		loaded := err == nil
		stopping := loaded && !p.Enabled && p.Account != ""
		var pass []byte
		if err == nil && p.Enabled {
			var encoded string
			encoded, err = transferSecret(p.Account).Get()
			if err == nil && encoded == "" {
				// The password was revoked even though saving "off" failed.
				stopping = true
			} else if err == nil {
				pass, err = base64.StdEncoding.DecodeString(encoded)
				if err == nil && !transfer.ValidPassword(pass) {
					err = transfer.ErrPassword
				}
			}
		}
		if stopping {
			p, err = stopAutomaticSync(db, p)
		}
		a.post(func() {
			if x.generation != n {
				clear(pass)
				return
			}
			x.loaded = loaded && (err == nil || stopping)
			x.config = p
			x.mappings = maps.Clone(p.Mappings)
			x.defaults()
			if stopping {
				x.finishStop(p, err)
				return
			}
			x.message("", err)
			if err != nil {
				clear(pass)
				return
			}
			if p.Enabled {
				x.password = pass
				a.startTransferWatch()
			}
		})
	})
}

func (a *app) stopTransferWatch() {
	x := &a.transferUI
	x.generation++
	if x.cancelOperation != nil {
		x.cancelOperation()
		x.cancelOperation = nil
	}
	if x.cancel != nil {
		x.cancel()
		x.cancel = nil
	}
	x.queued = false
	clear(x.password)
	x.password = nil
	x.clearDraft()
}

func (a *app) startTransferWatch() {
	x := &a.transferUI
	if x.cancel != nil {
		x.cancel()
	}
	x.generation++
	n := x.generation
	x.status = i18n.T("Encrypted sync is on.")
	if a.win == nil {
		return
	}
	db, folder := a.transferPath(), x.config.Folder
	ctx, cancel := context.WithCancel(context.Background())
	x.cancel = cancel
	a.async(func() {
		run := func() error {
			if ctx.Err() != nil {
				return ctx.Err()
			}
			a.post(func() {
				if x.generation == n {
					a.transferTick()
				}
			})
			return nil
		}
		notify := func(err error) {
			if ctx.Err() != nil {
				return
			}
			a.post(func() {
				if x.generation == n {
					x.status = transferError(err)
					x.warning = true
				}
			})
		}
		if err := transfer.Watch(ctx, db, folder, run, notify); err != nil && !errors.Is(err, context.Canceled) {
			notify(err)
		}
	})
}

func (a *app) transferTick() {
	x := &a.transferUI
	if !x.config.Enabled || x.stopPending || len(x.password) == 0 {
		return
	}
	if x.busy || x.draft != nil || a.moving || a.erasing || a.dv.importing {
		x.queued = true
		return
	}
	x.queued = false
	if len(a.aeCatalog.apps) == 0 && !a.aeCatalog.loading && a.helperReady() {
		a.loadApps()
	}
	a.performSync(transferDraft{kind: "sync", options: a.transferOptions(), pass: slices.Clone(x.password)}, true)
}

func (a *app) transferRequest(d transferDraft, preview bool) transfer.SyncRequest {
	x := &a.transferUI
	req := transfer.SyncRequest{SourceVersion: a.version, Folder: x.config.Folder, Mode: x.config.Mode, Options: d.options, Password: slices.Clone(d.pass),
		Ignored: slices.Clone(x.config.Ignored), Expect: d.sync.Token, PreviewOnly: preview, Apply: a.transferWriter()}
	if !preview {
		req.Review = d.plan.Token
	}
	return req
}

// Verify the credential store before changing the library or publishing
// a file. A locked store must leave both devices untouched.
func syncWithPassword(ctx context.Context, db string, cfg transfer.PreferencesFile, req transfer.SyncRequest) (transfer.SyncResult, transfer.PreferencesFile, error) {
	cfg.Account = transfer.NewAccount()
	cfg.Enabled = true
	key := transferSecret(cfg.Account)
	encoded := base64.StdEncoding.EncodeToString(req.Password)
	if err := key.Set(encoded); err != nil {
		return transfer.SyncResult{}, cfg, err
	}
	stored, err := key.Get()
	if err != nil || stored != encoded {
		return transfer.SyncResult{}, cfg, errors.Join(transfer.ErrPassword, err, key.Delete())
	}
	report, err := transfer.Sync(ctx, db, req)
	if err == nil {
		err = transfer.SavePreferences(db, cfg)
	}
	if err != nil {
		err = errors.Join(err, key.Delete())
	}
	return report, cfg, err
}

func (a *app) performSync(draft transferDraft, automatic bool) {
	x := &a.transferUI
	db := a.transferPath()
	req := a.transferRequest(draft, false)
	cfg := x.config
	cfg.Mappings = maps.Clone(draft.options.MapApps)
	x.busy = true
	if automatic {
		clear(draft.pass)
	}
	ctx, cancel := x.operation()
	n := x.generation
	a.async(func() {
		defer cancel()
		defer clear(req.Password)
		var report transfer.SyncResult
		var err error
		if draft.kind == "enable" {
			report, cfg, err = syncWithPassword(ctx, db, cfg, req)
		} else {
			report, err = transfer.Sync(ctx, db, req)
			if err == nil && cfg.Enabled && !automatic {
				err = transfer.SavePreferences(db, cfg)
			}
		}
		a.post(func() {
			if x.generation != n {
				return
			}
			x.busy = false
			if report.DeviceID != "" {
				x.device = report.DeviceID
				x.devices = report.Devices
			}
			if report.Changed {
				a.transferRefresh(report.Plan)
				x.history = nil
			}
			if errors.Is(err, transfer.ErrConflict) {
				x.message("", err)
				x.draft = &transferDraft{kind: draft.kind, options: draft.options, pass: slices.Clone(draft.pass), sync: report, plan: report.Plan}
				if automatic {
					x.draft.pass = slices.Clone(x.password)
				}
				x.page = 0
				if !x.expanded {
					a.toast(x.status)
				}
				return
			}
			if err != nil {
				x.message("", err)
				if !automatic {
					x.clearDraft()
				}
				if report.Changed {
					x.status = i18n.T("Local changes were saved. Sync needs attention. %s", x.status)
				}
				if automatic && (errors.Is(err, transfer.ErrStale) || errors.Is(err, transfer.ErrBusy)) {
					n := x.generation
					time.AfterFunc(transfer.QuietPeriod, func() {
						a.post(func() {
							if x.generation == n {
								a.transferTick()
							}
						})
					})
				}
				return
			}
			if draft.kind == "enable" {
				x.loaded = true
				x.config = cfg
				x.password = slices.Clone(draft.pass)
				a.startTransferWatch()
			}
			maps.Copy(x.mappings, draft.options.MapApps)
			x.config.Mappings = maps.Clone(x.mappings)
			x.clearDraft()
			x.last = i18n.T("Last sync · %s", time.Now().Format("2006-01-02 15:04:05"))
			x.message(i18n.T("Sync complete."), nil)
			if report.Pending > 0 {
				x.warning = true
				x.status = i18n.T("%d items need attention. Choose Review sync.", report.Pending)
			}
			if report.Warning != "" {
				x.status = i18n.T("Changes applied. Some old restore points could not be removed.")
				x.warning = true
			}
			if x.queued {
				a.transferTick()
			}
		})
	})
}

// Each operation can stop automatic sync independently. Keep the account
// reference until deletion succeeds so a locked store can be retried.
func stopAutomaticSync(db string, cfg transfer.PreferencesFile) (transfer.PreferencesFile, error) {
	off := cfg
	off.Enabled = false
	var revoke error
	if cfg.Account != "" {
		revoke = transferSecret(cfg.Account).Delete()
		if revoke == nil {
			off.Account = ""
		}
	}
	if err := transfer.SavePreferences(db, off); err != nil {
		if revoke != nil && cfg.Enabled {
			err = errors.Join(err, transfer.PauseAccount(db, cfg.Account))
		}
		return cfg, errors.Join(err, revoke)
	}
	return off, revoke
}

func (x *transferController) finishStop(saved transfer.PreferencesFile, err error) {
	x.config = saved
	x.stopPending = err != nil
	x.message(i18n.T("Automatic sync is off. Shared files were kept."), err)
	if err != nil {
		x.status = i18n.T("Sync is off. Retry removing the saved password.")
		if saved.Enabled {
			x.status = i18n.T("Sync is paused. Retry before restart because automatic sync may resume.")
		}
	}
}

func (a *app) disableTransfer() {
	x := &a.transferUI
	cfg := x.config
	db := a.transferPath()
	a.stopTransferWatch()
	n := x.generation
	x.busy = true
	a.async(func() {
		saved, err := stopAutomaticSync(db, cfg)
		a.post(func() {
			if x.generation == n {
				x.finishStop(saved, err)
			}
		})
	})
}

func (a *app) toggleTransferDevice(id string) {
	x := &a.transferUI
	cfg := x.config
	cfg.Ignored = toggleTransfer(cfg.Ignored, id)
	db := a.transferPath()
	x.busy = true
	a.async(func() {
		var err error
		if cfg.Enabled {
			err = transfer.SavePreferences(db, cfg)
		}
		a.post(func() {
			x.message("", err)
			if err == nil {
				x.config = cfg
				if cfg.Enabled {
					a.transferTick()
				}
			}
		})
	})
}
