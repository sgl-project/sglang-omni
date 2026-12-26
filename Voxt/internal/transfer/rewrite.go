// Package transfer exchanges selected Voxt settings without copying the library.
package transfer

import (
	"context"
	"encoding/json/v2"
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

const (
	rewriteID = "features.rewrite.prompt"
	maxPrompt = 1 << 20
	maxFile   = 2 << 20
)

type item struct {
	Kind  string  `json:"kind"`
	ID    string  `json:"id"`
	Value *string `json:"value"`
}

// Only the public fields below can reach the file, even if the local settings grow.
type document struct {
	Format          string    `json:"format"`
	FormatVersion   int       `json:"formatVersion"`
	SettingsVersion int       `json:"settingsVersion"`
	DatabaseVersion int       `json:"databaseVersion"`
	SourcePlatform  string    `json:"sourcePlatform"`
	ExportedAt      time.Time `json:"exportedAt"`
	Sections        []string  `json:"sections"`
	Items           []item    `json:"items"`
}

type Rewrite struct {
	Prompt          string
	settingsVersion int
	databaseVersion int
	raw             []byte
}

func ReadRewrite(ctx context.Context, path string) (Rewrite, error) {
	raw, version, err := sqlitestore.ReadDocument(ctx, path, settings.Key)
	if err != nil {
		return Rewrite{}, err
	}
	var saved struct {
		Version  int `json:"version"`
		Features struct {
			Rewrite struct {
				Prompt string `json:"prompt"`
			} `json:"rewrite"`
		} `json:"features"`
	}
	if raw == nil {
		return Rewrite{settingsVersion: settings.Version, databaseVersion: version}, nil
	}
	if err := json.Unmarshal(raw, &saved); err != nil || saved.Version < 1 || saved.Version > settings.Version {
		return Rewrite{}, errors.New("invalid or unsupported local settings")
	}
	prompt := saved.Features.Rewrite.Prompt
	if len(prompt) > maxPrompt || strings.ContainsRune(prompt, 0) {
		return Rewrite{}, errors.New("invalid local Rewrite prompt")
	}
	return Rewrite{prompt, saved.Version, version, raw}, nil
}

func (r Rewrite) Export(path string, password []byte) (err error) {
	if strings.TrimSpace(r.Prompt) == "" {
		return errors.New("no saved Rewrite prompt to export")
	}
	platform := runtime.GOOS
	if platform == "darwin" {
		platform = "macos"
	}
	doc := document{
		Format: "voxt-settings", FormatVersion: 1, SettingsVersion: r.settingsVersion, DatabaseVersion: r.databaseVersion,
		SourcePlatform: platform, ExportedAt: time.Now().UTC(), Sections: []string{"prompts"},
		Items: []item{{Kind: "option", ID: rewriteID, Value: &r.Prompt}},
	}
	raw, err := json.Marshal(doc)
	if err != nil {
		return errors.New("cannot encode Rewrite prompt")
	}
	defer clear(raw)
	data, err := seal(raw, password)
	if err != nil {
		return err
	}
	if len(data) > maxFile {
		return errors.New("encoded prompt is too large")
	}
	if !strings.EqualFold(filepath.Ext(path), ".voxtsettings") {
		return errors.New("choose a .voxtsettings file")
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0600)
	if err != nil {
		return err
	}
	if _, err = f.Write(data); err == nil {
		err = f.Sync()
	}
	if err = errors.Join(err, f.Close()); err != nil {
		return errors.Join(err, os.Remove(path))
	}
	return nil
}

func PreviewRewrite(path string, password []byte) (string, error) {
	data, err := readRewriteFile(path)
	if err != nil {
		return "", err
	}
	return decodeRewrite(data, password)
}

func readRewriteFile(path string) ([]byte, error) {
	st, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !st.Mode().IsRegular() || st.Size() > maxFile {
		return nil, errors.New("expected a regular settings file up to 2 MiB")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	data, err := io.ReadAll(io.LimitReader(f, maxFile+1))
	if err = errors.Join(err, f.Close()); err != nil {
		return nil, err
	}
	if len(data) > maxFile {
		return nil, errors.New("settings file is too large")
	}
	return data, nil
}

func decodeRewrite(data, password []byte) (string, error) {
	raw, err := unseal(data, password)
	if err != nil {
		return "", err
	}
	defer clear(raw)
	var doc document
	if err := json.Unmarshal(raw, &doc, json.RejectUnknownMembers(true)); err != nil ||
		doc.Format != "voxt-settings" || doc.FormatVersion != 1 ||
		doc.SettingsVersion < 1 || doc.SettingsVersion > settings.Version ||
		doc.DatabaseVersion < 1 || doc.DatabaseVersion > sqlitestore.Version() ||
		len(doc.Sections) != 1 || doc.Sections[0] != "prompts" || len(doc.Items) != 1 {
		return "", errors.New("unsupported Rewrite file")
	}
	v := doc.Items[0]
	if v.Kind != "option" || v.ID != rewriteID || v.Value == nil || len(*v.Value) > maxPrompt || strings.ContainsRune(*v.Value, 0) || strings.TrimSpace(*v.Value) == "" {
		return "", errors.New("expected a single Rewrite prompt")
	}
	return *v.Value, nil
}
