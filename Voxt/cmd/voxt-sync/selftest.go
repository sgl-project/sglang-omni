package main

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

// selfTest only opens freshly created, temporary libraries. No home
// directory lookup, provider login, credential access or live service.
func selfTest(ctx context.Context, out io.Writer) (err error) {
	dir, err := os.MkdirTemp("", "voxt-sync-check-")
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, os.RemoveAll(dir)) }()
	// Keep the synthetic recovery keys in their own disposable user profile.
	for _, name := range []string{"HOME", "APPDATA", "XDG_CONFIG_HOME"} {
		value, ok := os.LookupEnv(name)
		if err := os.Setenv(name, filepath.Join(dir, "profile")); err != nil {
			return err
		}
		defer func() {
			if ok {
				err = errors.Join(err, os.Setenv(name, value))
			} else {
				err = errors.Join(err, os.Unsetenv(name))
			}
		}()
	}
	source, err := sample(ctx, filepath.Join(dir, "source"), "source-mic", "source prompt")
	if err != nil {
		return fmt.Errorf("create source: %w", err)
	}
	target, err := sample(ctx, filepath.Join(dir, "target"), "target-mic", "target prompt")
	if err != nil {
		return fmt.Errorf("create target: %w", err)
	}
	pass := []byte(transfer.NewAccount())
	defer clear(pass)
	library := filepath.Join(dir, "backup.voxtlibrary")
	if err := datadir.ExportSnapshot(ctx, source, library); err != nil {
		return fmt.Errorf("online backup: %w", err)
	}
	doc, err := transfer.ReadUnencryptedFile(ctx, library, transfer.Source{})
	if err != nil {
		return fmt.Errorf("read library: %w", err)
	}
	payload, err := transfer.Encode(doc, pass)
	if err != nil {
		return err
	}
	if bytes.Contains(payload, []byte("source prompt")) {
		return errors.New("unencrypted payload")
	}
	doc, err = transfer.Decode(payload, pass)
	if err != nil {
		return fmt.Errorf("decryption: %w", err)
	}
	payload[len(payload)-1] ^= 1
	if _, err := transfer.Decode(payload, pass); !errors.Is(err, transfer.ErrPassword) {
		return errors.New("damaged file accepted")
	}
	live, err := transfer.Read(ctx, target)
	if err != nil {
		return err
	}
	if b, err := json.Marshal(doc); err != nil || bytes.Contains(b, []byte("source-mic")) {
		return errors.New("settings projection failed")
	}
	plan, err := transfer.Preview(live, doc, transfer.Options{})
	if err != nil || plan.Count(transfer.Conflict) != 1 {
		return errors.New("missing prompt conflict")
	}
	plan, err = transfer.Preview(live, doc, transfer.Options{Policy: transfer.Remote})
	if err != nil {
		return err
	}
	result, err := transfer.Commit(ctx, target, plan)
	if err != nil {
		return fmt.Errorf("apply: %w", err)
	}
	check := func(prompt string) error {
		d, err := transfer.Read(ctx, target)
		if err != nil {
			return err
		}
		var p settings.Settings
		if err := json.Unmarshal([]byte(d.Docs[settings.Key]), &p); err != nil {
			return err
		}
		if p.Features.Rewrite.Prompt != prompt || !slices.Equal(p.Audio.Devices, []string{"target-mic"}) {
			return errors.New("prompt or local microphone mismatch")
		}
		return nil
	}
	if err := check("source prompt"); err != nil {
		return err
	}
	undo, err := transfer.RestorePlan(ctx, target, result.Backup, transfer.Options{})
	if err != nil {
		return fmt.Errorf("read restore point: %w", err)
	}
	if _, err := transfer.Commit(ctx, target, undo); err != nil {
		return fmt.Errorf("restore: %w", err)
	}
	if err := check("target prompt"); err != nil {
		return err
	}
	folder := filepath.Join(dir, "shared")
	if err := os.Mkdir(folder, 0700); err != nil {
		return err
	}
	req := transfer.SyncRequest{Folder: folder, Mode: transfer.Send, Password: pass}
	r, err := transfer.Sync(ctx, source, req)
	if err != nil {
		return fmt.Errorf("publish: %w", err)
	}
	if !r.Published || r.Changed {
		return errors.New("send mode failed")
	}
	req.Mode = transfer.Receive
	req.Options.Policy = transfer.Remote
	r, err = transfer.Sync(ctx, target, req)
	if err != nil {
		return fmt.Errorf("receive: %w", err)
	}
	if !r.Changed || r.Published {
		return errors.New("receive mode failed")
	}
	if err := check("source prompt"); err != nil {
		return err
	}
	r, err = transfer.Sync(ctx, target, req)
	if err != nil {
		return err
	}
	if r.Changed || r.Published {
		return errors.New("duplicate change on second sync")
	}
	return json.NewEncoder(out).Encode(map[string]any{
		"result": "PASS", "os": runtime.GOOS, "architecture": runtime.GOARCH,
		"databaseVersion": doc.DatabaseVersion, "settingsVersion": doc.SettingsVersion,
		"checks": []string{"backup", "encryption", "integrity", "conflict", "import", "local-device", "undo", "send", "receive", "no-echo"},
	})
}

func sample(ctx context.Context, dir, audio, prompt string) (string, error) {
	st, err := sqlitestore.Open(ctx, dir)
	if err != nil {
		return "", err
	}
	p := settings.Defaults()
	p.Features.Rewrite.Prompt = prompt
	p.Audio.Devices = []string{audio}
	b, err := json.Marshal(p)
	if err == nil {
		err = st.Documents().Put(ctx, settings.Key, b)
	}
	return st.Path(), errors.Join(err, st.Close())
}
