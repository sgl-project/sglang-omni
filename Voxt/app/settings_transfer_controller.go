package main

import (
	"context"
	"errors"
	"maps"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/local"
	"github.com/sgl-project/sglang-omni/Voxt/internal/models"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

const transferPageSize = 4

type transferController struct {
	expanded, busy, warning, loaded bool
	status, device, last            string
	page                            int
	config                          transfer.PreferencesFile
	history                         []transfer.Version
	devices                         []transfer.Device
	draft                           *transferDraft
	password                        []byte
	legacyPath                      string
	needsPassword                   bool
	cancel                          context.CancelFunc
	cancelOperation                 context.CancelFunc
	generation                      int
	queued, stopPending             bool
	mappings                        map[string]appctx.App
}

type transferDraft struct {
	kind, file, id     string
	document           transfer.Document
	plan               transfer.Plan
	options            transfer.Options
	sync               transfer.SyncResult
	pass               []byte
	valid, unencrypted bool
}

func (a *app) transferPath() string { return filepath.Join(a.dataDir(), transfer.DBName) }

func (x *transferController) defaults() {
	if x.config.Mode == "" {
		x.config.Mode = transfer.Both
		x.config.Sections = slices.Clone(transfer.Defaults)
	}
	if x.mappings == nil {
		x.mappings = map[string]appctx.App{}
	}
}

func (x *transferController) operation() (context.Context, context.CancelFunc) {
	if x.cancelOperation != nil {
		x.cancelOperation()
	}
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	x.cancelOperation = cancel
	return ctx, cancel
}

func (x *transferController) clearDraft() {
	if x.draft != nil {
		clear(x.draft.pass)
	}
	x.draft = nil
	x.page = 0
}

func (x *transferController) message(text string, err error) {
	x.busy = false
	x.warning = err != nil
	x.status = text
	if err != nil {
		x.status = transferError(err)
	}
}

func (a *app) transferOptions() transfer.Options {
	x := &a.transferUI
	x.defaults()
	o := transfer.Options{Sections: slices.Clone(x.config.Sections), Choices: map[string]string{}, MapApps: maps.Clone(x.mappings),
		Approved: map[string]string{}, Available: map[string]string{}}
	for _, kind := range []local.Kind{local.ASR, local.LLM} {
		for _, model := range a.installed(kind) {
			windows := runtime.GOOS == "windows"
			if windows && kind == local.ASR && model.ID != models.ASRAccurate {
				if _, localModel := models.Lookup(model.ID); localModel {
					continue
				}
			}
			for _, feature := range []string{"transcribe", "translate", "rewrite", "meeting"} {
				if !model.For(feature) {
					continue
				}
				base := feature + "/" + string(kind) + "."
				o.Available[base+model.ID] = model.ID
				if windows && kind == local.ASR && model.ID == models.ASRAccurate {
					o.Available[base+models.ASRQwen6bit] = model.ID
				}
			}
		}
	}
	for _, info := range a.aeCatalog.apps {
		if info.BundleID != "" && info.Name != "" {
			o.Apps = append(o.Apps, appctx.App{Name: info.Name, BundleID: info.BundleID})
		}
	}
	o.Vacant = func(account string) bool {
		return secrets.Key(account, "").Vacant()
	}
	return o
}

var chooseSettingsFile = func(a *app, then func(string)) {
	win := a.win
	a.async(func() {
		files, err := mygo.Dialog.Open(mygo.OpenDialogOptions{Parent: win, Title: i18n.T("Import settings…"),
			Filters: []mygo.FileFilter{{Name: i18n.T("Voxt settings or library"), Extensions: []string{"voxtsettings", "voxtlibrary"}}}})
		if err != nil {
			a.post(func() { a.transferUI.message("", err) })
			return
		}
		if len(files) > 0 {
			a.post(func() { then(files[0]) })
		}
	})
}

func toggleTransfer(list []string, key string) []string {
	result := slices.Clone(list)
	if slices.Contains(result, key) {
		return slices.DeleteFunc(result, func(v string) bool { return v == key })
	}
	return append(result, key)
}

// A storage operation must not copy a partially committed sync state
// or allow a pending import to race a library replacement.
func (a *app) canChangeLibrary(destination string) bool {
	if a.transferUI.busy || a.moving || a.erasing || a.dv.importing {
		a.toast(transferError(transfer.ErrBusy))
		return false
	}
	if destination != "" {
		if err := transfer.CheckMove(destination, a.transferUI.config.Folder); err != nil {
			a.toast(transferError(err))
			return false
		}
	}
	return true
}

func (a *app) manageTransfer(in settingsTransferIntent) {
	x := &a.transferUI
	if x.busy || a.moving || a.erasing {
		return
	}
	if x.stopPending && in.Op != "open" && in.Op != "close" && in.Op != "stop" {
		return
	}
	needsPassword := in.Op == "export" || in.Op == "import" ||
		((in.Op == "sync" || in.Op == "enable") && !x.config.Enabled)
	if needsPassword && !transfer.ValidPassword([]byte(in.Password)) {
		x.message("", transfer.ErrPassword)
		return
	}
	x.defaults()
	switch in.Op {
	case "open":
		x.expanded = true
		if len(a.aeCatalog.apps) == 0 && a.helperReady() {
			a.loadApps()
		}
		if !x.loaded && !x.stopPending {
			a.loadTransferPreferences()
		}
	case "close", "cancel":
		if in.Op == "cancel" && x.draft != nil {
			x.needsPassword = !x.draft.unencrypted
		}
		x.clearDraft()
		x.expanded = in.Op == "cancel"
		if in.Op == "close" {
			x.legacyPath, x.needsPassword = "", false
		}
		if x.stopPending || (!x.loaded && x.warning) {
			return
		}
		x.warning = false
		x.status = ""
		if x.queued {
			a.transferTick()
		}
	case "toggle":
		if !x.config.Enabled && slices.Contains(transfer.Sections, in.Key) {
			x.config.Sections = toggleTransfer(x.config.Sections, in.Key)
		}
	case "mode":
		if x.config.Enabled {
			return
		}
		for _, m := range []string{transfer.Both, transfer.Send, transfer.Receive} {
			if transferModeLabel(m) == in.Value {
				x.config.Mode = m
			}
		}
	case "folder":
		if x.config.Enabled {
			return
		}
		chooseDir(a, i18n.T("Select a sync folder"), i18n.T("Use this folder"), func(path string) {
			x.config.Folder = path
			x.devices = nil
			x.device = ""
			x.last = ""
			x.config.Ignored = nil
		})
	case "export":
		name := "Voxt-" + time.Now().Format("2006-01-02") + ".voxtsettings"
		chooseExportFile(a, i18n.T("Export settings…"), name, func(path string) { a.exportSettings(path, []byte(in.Password)) })
	case "import", "import-unencrypted":
		unencrypted := in.Op == "import-unencrypted"
		if unencrypted && in.Password != "" {
			x.message("", transfer.ErrUnencrypted)
			return
		}
		if x.legacyPath != "" && (in.Op == "import" || in.Op == "import-unencrypted") {
			a.importSettings(x.legacyPath, []byte(in.Password), unencrypted)
			return
		}
		chooseSettingsFile(a, func(path string) { a.importSettings(path, []byte(in.Password), unencrypted) })
	case "history":
		if len(x.history) > 0 {
			x.history = nil
			return
		}
		db := a.transferPath()
		x.busy = true
		a.async(func() {
			list, err := transfer.History(db)
			a.post(func() {
				x.history = list
				x.message(i18n.T("Local restore points, up to 10 versions"), err)
				if err == nil && len(list) == 0 {
					x.status = i18n.T("No restore points yet.")
				}
			})
		})
	case "restore":
		a.reviewTransfer(transferDraft{kind: "restore", id: in.Key, options: a.transferOptions()})
	case "sync", "enable":
		pass := []byte(in.Password)
		if x.config.Enabled {
			pass = slices.Clone(x.password)
		}
		a.reviewTransfer(transferDraft{kind: in.Op, pass: pass, options: a.transferOptions()})
	case "stop":
		a.disableTransfer()
	case "device":
		a.toggleTransferDevice(in.Key)
	case "prev":
		x.page = max(0, x.page-1)
	case "next":
		x.page++
	case "scan":
		a.loadApps()
	case "local", "remote", "local-all", "remote-all", "profile", "map", "approve":
		if x.draft == nil {
			return
		}
		draft := *x.draft
		opts := draft.options
		draft.options = a.transferOptions()
		draft.options.Approved = maps.Clone(opts.Approved)
		draft.options.Choices = maps.Clone(opts.Choices)
		draft.options.MapApps = maps.Clone(opts.MapApps)
		draft.options.Profile = opts.Profile
		switch in.Op {
		case "local-all", "remote-all":
			for _, c := range draft.plan.Changes {
				if c.Action == transfer.Conflict {
					draft.options.Choices[c.Key] = strings.TrimSuffix(in.Op, "-all")
				}
			}
			x.page = 0
		case "profile":
			draft.options.Profile = in.Value
			if in.Value == i18n.T("All dictionaries") {
				draft.options.Profile = ""
			}
			x.page = 0
		case "map":
			for _, app := range draft.options.Apps {
				if transferAppLabel(app.Name, app.BundleID) == in.Value {
					draft.options.MapApps[in.Key] = app
				}
			}
		case "approve":
			draft.options.Approved[strings.TrimPrefix(in.Key, "provider/")] = in.Value
		default:
			draft.options.Choices[in.Key] = in.Op
		}
		a.reviewTransfer(draft)
	case "confirm":
		if x.draft != nil && x.draft.valid {
			a.confirmTransfer(*x.draft)
		}
	}
}

func (a *app) exportSettings(path string, pass []byte) {
	x := &a.transferUI
	if x.busy {
		return
	}
	x.busy = true
	db := a.transferPath()
	src := transfer.Source{Sections: slices.Clone(x.config.Sections), Version: a.version}
	a.async(func() {
		defer clear(pass)
		ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
		defer cancel()
		raw, err := transfer.Read(ctx, db)
		var doc transfer.Document
		if err == nil {
			doc, err = transfer.Export(raw, src)
			if err == nil {
				err = transfer.WriteFile(path, doc, pass)
			}
		}
		a.post(func() {
			x.message(i18n.T("Settings exported to %s", filepath.Base(path)), err)
			if err == nil && doc.ExcludedServices > 0 {
				x.warning = true
				x.status = i18n.T("%s. %s", x.status, i18n.T("%d services stayed on the source device.", doc.ExcludedServices))
			}
			if x.queued && err == nil {
				a.transferTick()
			}
		})
	})
}

func (a *app) importSettings(path string, pass []byte, unencrypted bool) {
	x := &a.transferUI
	if x.busy {
		clear(pass)
		return
	}
	x.busy = true
	opt := a.transferOptions()
	a.async(func() {
		defer clear(pass)
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
		defer cancel()
		source := transfer.Source{Sections: opt.Sections}
		var doc transfer.Document
		var err error
		if unencrypted && len(pass) == 0 {
			doc, err = transfer.ReadUnencryptedFile(ctx, path, source)
		} else {
			doc, err = transfer.ReadFile(ctx, path, pass, source)
		}
		a.post(func() {
			x.needsPassword = errors.Is(err, transfer.ErrPassword)
			if err != nil {
				x.message("", err)
				return
			}
			if x.legacyPath == path {
				opt.Sections = slices.Clone(doc.Sections)
			}
			a.reviewTransfer(transferDraft{kind: "import", file: filepath.Base(path), document: doc, options: opt, unencrypted: unencrypted})
		})
	})
}

func (a *app) reviewTransfer(draft transferDraft) {
	x := &a.transferUI
	x.busy = true
	db := a.transferPath()
	req := a.transferRequest(draft, true)
	ctx, cancel := x.operation()
	n := x.generation
	a.async(func() {
		defer clear(req.Password)
		defer cancel()
		var err error
		switch draft.kind {
		case "import":
			base := draft.plan.Before
			if base.Version == 0 {
				base, err = transfer.Read(ctx, db)
			}
			if err == nil {
				draft.plan, err = transfer.Preview(base, draft.document, draft.options)
			}
		case "restore":
			draft.plan, err = transfer.RestorePlan(ctx, db, draft.id, draft.options)
		case "sync", "enable":
			draft.sync, err = transfer.Sync(ctx, db, req)
			draft.plan = draft.sync.Plan
			if errors.Is(err, transfer.ErrConflict) {
				err = nil
			}
		}
		draft.valid = err == nil && draft.plan.Count(transfer.Conflict) == 0
		a.post(func() {
			if x.generation != n {
				clear(draft.pass)
				return
			}
			if err != nil {
				clear(draft.pass)
				x.clearDraft()
				x.message("", err)
				return
			}
			x.draft = &draft
			x.message(i18n.T("Review the changes before applying."), nil)
			if !draft.valid {
				x.message("", transfer.ErrConflict)
			}
			if draft.sync.DeviceID != "" {
				x.devices = draft.sync.Devices
			}
			x.page = min(x.page, max(0, (len(draft.plan.Changes)-1)/transferPageSize))
		})
	})
}

func (a *app) confirmTransfer(draft transferDraft) {
	x := &a.transferUI
	if draft.kind == "sync" || draft.kind == "enable" {
		a.performSync(draft, false)
		return
	}
	x.busy = true
	db := a.transferPath()
	writer := a.transferWriter()
	cfg := x.config
	cfg.Mappings = maps.Clone(draft.options.MapApps)
	saveMappings := !maps.Equal(cfg.Mappings, x.mappings)
	ctx, cancel := x.operation()
	n := x.generation
	a.async(func() {
		defer cancel()
		var r transfer.Result
		var err error
		if draft.kind == "import" {
			err = draft.document.CheckSource()
		}
		if err == nil {
			err = writer(draft.plan, func() error {
				var err error
				r, err = transfer.Commit(ctx, db, draft.plan)
				return err
			})
		}
		var mapErr error
		if err == nil && saveMappings {
			mapErr = transfer.SavePreferences(db, cfg)
		}
		a.post(func() {
			if x.generation != n {
				return
			}
			x.clearDraft()
			x.history = nil
			x.message(i18n.T("Settings are up to date."), err)
			if err == nil {
				maps.Copy(x.mappings, draft.options.MapApps)
				x.config.Mappings = maps.Clone(x.mappings)
				if r.Changed {
					a.transferRefresh(draft.plan)
					x.status = i18n.T("Changes applied. A restore point was saved.")
				}
				if mapErr != nil {
					x.message("", mapErr)
				}
				if r.Warning != "" {
					x.message("", errors.New("history cleanup"))
				}
				if x.queued {
					a.transferTick()
				}
			}
		})
	})
}
