// Package transfer exchanges a positive list of Voxt preferences. A portable
// record never doubles as a local settings document or a SQL statement.
package transfer

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"encoding/json/jsontext"
	jsonv2 "encoding/json/v2"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/privatefile"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store/sqlitestore"
)

const (
	Format        = "voxt-settings"
	FormatVersion = 1
	MaxBytes      = sqlitestore.MaxTransferBytes
	maxRecords    = sqlitestore.MaxTransferTerms + 12000
	MaxVersions   = 10
	DBName        = sqlitestore.FileName
)

const (
	Prompts     = "prompts"
	Preferences = "preferences"
	Dictionary  = "dictionary"
	Rules       = "rules"
	Snippets    = "snippets"
	Appearance  = "appearance"
	Services    = "services"
	Models      = "models"
	Shortcuts   = "shortcuts"
)

var Sections = []string{Prompts, Preferences, Dictionary, Rules, Snippets, Appearance, Services, Models, Shortcuts}
var Defaults = []string{Prompts, Preferences, Dictionary, Rules, Snippets}

type Data = sqlitestore.TransferData
type TermRow = sqlitestore.TransferTerm
type ProfileRow = sqlitestore.TransferProfile

type Item struct {
	Kind    string          `json:"kind"`
	ID      string          `json:"id"`
	Profile string          `json:"profile,omitempty"`
	Value   json.RawMessage `json:"value"`
}

func (i Item) Key() string { return i.Kind + "/" + i.ID }
func (i Item) Section() string {
	switch i.Kind {
	case "option":
		return fields[i.ID].section
	case "term", "profile":
		return Dictionary
	case "rule":
		return Rules
	case "snippet":
		return Snippets
	case "provider":
		return Services
	case "keys":
		return Shortcuts
	}
	return ""
}

type Document struct {
	// Local to an open preview. Neither value is serialized or forwarded.
	inputPath, inputHash string
	Format               string            `json:"format"`
	FormatVersion        int               `json:"formatVersion"`
	SettingsVersion      int               `json:"settingsVersion"`
	DatabaseVersion      int               `json:"databaseVersion"`
	SourcePlatform       string            `json:"sourcePlatform"`
	SourceVersion        string            `json:"sourceVersion,omitempty"`
	ExcludedServices     int               `json:"excludedServices,omitempty"`
	ExportedAt           time.Time         `json:"exportedAt"`
	Sections             []string          `json:"sections"`
	Items                []Item            `json:"items"`
	DeviceID             string            `json:"deviceId,omitempty"`
	Revision             uint64            `json:"revision,omitempty"`
	Deleted              []string          `json:"deleted,omitempty"`
	Seen                 map[string]uint64 `json:"seen,omitempty"`
}

type Source struct {
	Platform string
	Version  string
	Sections []string
	Profile  string
}

func platform(s string) string {
	if s == "" {
		s = runtime.GOOS
	}
	if s == "darwin" {
		return "macos"
	}
	return s
}

func validateSections(list []string) error {
	if len(list) == 0 {
		return errors.New("select at least one section")
	}
	for i, v := range list {
		if !slices.Contains(Sections, v) || slices.Contains(list[:i], v) {
			return errors.New("unknown or duplicate section")
		}
	}
	return nil
}

func validateID(id string) bool {
	return len(id) > 0 && len(id) <= 250 && id != "." && id != ".." && !strings.ContainsAny(id, "/\\\x00\r\n")
}

func (doc Document) validate() error {
	if doc.Format != Format || doc.FormatVersion != FormatVersion {
		return errors.New("unsupported settings format")
	}
	if doc.DatabaseVersion < 1 || doc.DatabaseVersion > sqlitestore.Version() || doc.SettingsVersion < 1 || doc.SettingsVersion > maxSettingsVersion {
		return errors.New("newer or invalid settings version")
	}
	if err := validateSections(doc.Sections); err != nil {
		return err
	}
	if len(doc.Items) > maxRecords || len(doc.Deleted) > maxRecords {
		return errors.New("too many records")
	}
	if !slices.Contains([]string{"macos", "windows", "linux", "library"}, doc.SourcePlatform) {
		return errors.New("unknown source platform")
	}
	if len(doc.Seen) > 256 || len(doc.SourceVersion) > 80 || doc.ExcludedServices < 0 || doc.ExcludedServices > maxRecords ||
		(doc.ExcludedServices > 0 && !slices.Contains(doc.Sections, Services)) {
		return errors.New("invalid transfer metadata")
	}
	if doc.DeviceID != "" && !validDevice(doc.DeviceID) {
		return errors.New("invalid sync device")
	}
	seen := map[string]bool{}
	profileIDs := map[string]string{}
	for _, r := range doc.Items {
		if seen[r.Key()] || !slices.Contains(doc.Sections, r.Section()) || r.Section() == "" || len(r.Value) == 0 || len(r.Value) > 2<<20 {
			return errors.New("invalid or duplicate record")
		}
		if r.Kind == "term" {
			pid, tid, ok := strings.Cut(r.ID, "/")
			if !ok || !validateID(pid) || !validateID(tid) || r.Profile == "" {
				return errors.New("invalid dictionary reference")
			}
		} else if !validateID(r.ID) || r.Profile != "" {
			return errors.New("invalid entry identity")
		}
		if err := validateItem(r); err != nil {
			return fmt.Errorf("invalid %s record: %w", r.Kind, err)
		}
		if r.Kind == "profile" {
			profileIDs[r.ID] = as[string](r.Value)
		}
		seen[r.Key()] = true
	}
	for _, r := range doc.Items {
		if r.Kind == "term" {
			pid, _, _ := strings.Cut(r.ID, "/")
			if profileIDs[pid] != r.Profile {
				return errors.New("term references a missing dictionary")
			}
		}
	}
	for _, key := range doc.Deleted {
		if key == "" || len(key) > 530 || seen[key] {
			return errors.New("invalid deletion marker")
		}
		seen[key] = true
	}
	return nil
}

func marshal(value any) json.RawMessage {
	b, err := json.Marshal(value)
	if err != nil {
		return nil
	}
	return b
}

func decode(data []byte, out any) error {
	// A protocol member must match exactly. The legacy encoding/json decoder
	// accepts differently cased aliases and applies the last value.
	if err := jsonv2.Unmarshal(data, out, jsonv2.RejectUnknownMembers(true)); err != nil {
		return errors.New("invalid, duplicate or unexpected JSON field or value")
	}
	return nil
}

// as is used only with validated records or values built in this package.
func as[T any](data []byte) T {
	var out T
	_ = json.Unmarshal(data, &out) // Validated at the file boundary.
	return out
}

func digest(b []byte) string { x := sha256.Sum256(b); return hex.EncodeToString(x[:]) }

// Local clients and third-party JSON writers can serialize identical
// Unicode strings with different escaping, spacing or object key order.
func comparableValue(v json.RawMessage) json.RawMessage {
	if len(v) == 0 {
		return nil
	}
	buf := jsontext.Value(bytes.Clone(v))
	if buf.Canonicalize() != nil {
		return v
	}
	return json.RawMessage(buf)
}

func same(a, b Item) bool {
	return a.Kind == b.Kind && a.Profile == b.Profile && (bytes.Equal(a.Value, b.Value) ||
		bytes.Equal(comparableValue(a.Value), comparableValue(b.Value)))
}
func fingerprint(d Data) string {
	// Reopening SQLite sorts rows by primary key and reads empty aliases
	// as an empty array. Neither distinction is an actual user edit.
	d = d.Clone()
	if len(d.Terms) == 0 {
		d.Terms = nil
	}
	for i := range d.Terms {
		if len(d.Terms[i].Aliases) == 0 {
			d.Terms[i].Aliases = nil
		}
	}
	slices.SortFunc(d.Profiles, func(a, b ProfileRow) int { return strings.Compare(a.ID, b.ID) })
	slices.SortFunc(d.Terms, func(a, b TermRow) int {
		if a.Profile != b.Profile {
			return strings.Compare(a.Profile, b.Profile)
		}
		return strings.Compare(a.ID, b.ID)
	})
	return digest(marshal(d))
}

func Read(ctx context.Context, path string) (Data, error) {
	raw, err := sqlitestore.ReadTransfer(ctx, path)
	if err != nil {
		return Data{}, err
	}
	if _, err := readLocal(raw); err != nil {
		return Data{}, err
	}
	return raw, nil
}

var ErrUnencrypted = errors.New("unencrypted input requires an explicit unencrypted import")

func ReadFile(ctx context.Context, path string, password []byte, sel Source) (Document, error) {
	return readSettingsFile(ctx, path, password, sel, false)
}

// ReadUnencryptedFile is for explicit recovery of a legacy settings file
// or a library. It cannot silently ignore an entered password.
func ReadUnencryptedFile(ctx context.Context, path string, sel Source) (Document, error) {
	return readSettingsFile(ctx, path, nil, sel, true)
}

func readSettingsFile(ctx context.Context, path string, password []byte, sel Source, unencrypted bool) (Document, error) {
	if strings.EqualFold(filepath.Ext(path), ".voxtlibrary") {
		if !unencrypted {
			return Document{}, ErrUnencrypted
		}
		raw, sum, err := datadir.ReadLibraryConfiguration(ctx, path)
		if err != nil {
			return Document{}, err
		}
		if sel.Platform == "" {
			sel.Platform = "library"
		}
		doc, err := Export(raw, sel)
		doc.inputPath, doc.inputHash = path, hex.EncodeToString(sum)
		return doc, err
	}
	b, err := readBounded(path, MaxBytes*2)
	if err != nil {
		return Document{}, err
	}
	var doc Document
	if unencrypted {
		if bytes.HasPrefix(b, []byte(magic)) {
			return Document{}, ErrPassword
		}
		doc, err = decodeDocument(b)
	} else {
		doc, err = Decode(b, password)
	}
	doc.inputPath, doc.inputHash = path, digest(b)
	return doc, err
}

// CheckSource binds the desktop confirmation to the file that was reviewed.
// Only the in-memory snapshot is ever applied, even if a writer races the check.
func (doc Document) CheckSource() error {
	info, err := os.Lstat(doc.inputPath)
	if err != nil || !info.Mode().IsRegular() {
		return ErrStale
	}
	if !strings.EqualFold(filepath.Ext(doc.inputPath), ".voxtlibrary") && info.Size() > MaxBytes*2 {
		return ErrStale
	}
	f, err := os.Open(doc.inputPath)
	if err != nil {
		return ErrStale
	}
	defer f.Close()
	h := sha256.New()
	if _, err := io.Copy(h, io.LimitReader(f, info.Size()+1)); err != nil || hex.EncodeToString(h.Sum(nil)) != doc.inputHash {
		return ErrStale
	}
	return nil
}

func readBounded(path string, limit int64) ([]byte, error) {
	info, err := os.Lstat(path)
	if err != nil {
		return nil, err
	}
	if !info.Mode().IsRegular() || info.Size() > limit {
		return nil, errors.New("expected a regular file within the size limit")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	b, err := io.ReadAll(io.LimitReader(f, limit+1))
	if int64(len(b)) > limit {
		return nil, errors.New("file is too large")
	}
	return b, err
}

func Encode(doc Document, password []byte) ([]byte, error) {
	if err := doc.validate(); err != nil {
		return nil, err
	}
	b, err := json.Marshal(doc)
	if err != nil {
		return nil, err
	}
	if len(b) > MaxBytes {
		return nil, errors.New("configuration is too large")
	}
	return seal(b, password)
}

func Decode(b, password []byte) (Document, error) {
	if len(b) > MaxBytes*2 {
		return Document{}, errors.New("configuration is too large")
	}
	if !bytes.HasPrefix(b, []byte(magic)) {
		return Document{}, ErrUnencrypted
	}
	raw, err := unseal(b, password)
	if err != nil {
		return Document{}, err
	}
	return decodeDocument(raw)
}

func decodeDocument(b []byte) (Document, error) {
	if len(b) > MaxBytes {
		return Document{}, errors.New("configuration is too large")
	}
	var doc Document
	if err := decode(b, &doc); err != nil {
		return Document{}, err
	}
	if err := doc.validate(); err != nil {
		return Document{}, err
	}
	return doc, nil
}

func WriteFile(path string, doc Document, password []byte) error {
	if !strings.EqualFold(filepath.Ext(path), ".voxtsettings") {
		return errors.New("choose a .voxtsettings file")
	}
	data, err := Encode(doc, password)
	if err != nil {
		return err
	}
	return atomicWrite(path, data)
}

func atomicWrite(path string, b []byte) (err error) {
	stage, err := privatefile.TempDir(filepath.Dir(path), ".voxt-write-")
	if err != nil {
		return err
	}
	defer func() {
		if e := os.RemoveAll(stage); e != nil {
			err = errors.Join(err, e)
		}
	}()
	f, err := os.OpenFile(filepath.Join(stage, "settings"), os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o600)
	if err != nil {
		return err
	}
	if err = privatefile.Seal(f.Name()); err == nil {
		_, err = f.Write(b)
	}
	if err == nil {
		err = f.Sync()
	}
	if e := f.Close(); err == nil {
		err = e
	}
	if err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}
