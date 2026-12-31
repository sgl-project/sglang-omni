package main

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dictapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
)

// dictionaryServer serves imp at a short socket path and returns it.
func dictionaryServer(t *testing.T, imp func(ctx context.Context, name string, data []byte, dryRun bool) (dictapi.Result, error)) string {
	t.Helper()
	dir := shortTempDir(t)
	path := filepath.Join(dir, dictapi.SocketName)
	ln, err := historyapi.Listen(path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go (&dictapi.Server{Import: imp}).Serve(ctx, ln)
	return path
}

func runDictionary(socket string, args ...string) (code int, stdout, stderr string) {
	var o, e strings.Builder
	code = dictionaryCLI(args, &o, &e, socket, openDictionaryFile)
	return code, o.String(), e.String()
}

func writeTermsFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestDictionaryCLIImports(t *testing.T) {
	type payload struct {
		name, data string
		dry        bool
	}
	requests := make(chan payload, 3)
	socket := dictionaryServer(t, func(_ context.Context, name string, data []byte, dryRun bool) (dictapi.Result, error) {
		requests <- payload{name, string(data), dryRun}
		return dictapi.Result{Added: 2, Updated: 1}, nil
	})
	file := writeTermsFile(t, "terms.csv", "term,aliases\nSol,Soul\n")

	code, out, errOut := runDictionary(socket, "import", file)
	if code != exitOK || out != "Imported: 2 new, 1 updated, 0 rows skipped.\n" || errOut != "" {
		t.Fatalf("code %d out %q err %q", code, out, errOut)
	}
	if got := <-requests; got != (payload{"terms.csv", "term,aliases\nSol,Soul\n", false}) {
		t.Errorf("app got %+v", got)
	}

	// Options after FILE, a dry run, JSON.
	code, out, _ = runDictionary(socket, "import", file, "--dry-run", "--json")
	if code != exitOK {
		t.Fatalf("code %d", code)
	}
	if got := <-requests; !got.dry {
		t.Fatalf("expected dry run, got %+v", got)
	}
	var res dictapi.Result
	if err := json.Unmarshal([]byte(out), &res); err != nil || res != (dictapi.Result{Added: 2, Updated: 1, DryRun: true}) {
		t.Errorf("json %q: %+v %v", out, res, err)
	}
	code, out, _ = runDictionary(socket, "import", "--dry-run", file)
	if code != exitOK || !strings.HasPrefix(out, "Would import: 2 new") {
		t.Errorf("dry run: code %d out %q", code, out)
	}
}

type dictionaryCountingReader struct {
	remaining int64
	read      int64
}

func (r *dictionaryCountingReader) Read(p []byte) (int, error) {
	if r.remaining == 0 {
		return 0, io.EOF
	}
	if int64(len(p)) > r.remaining {
		p = p[:r.remaining]
	}
	for i := range p {
		p[i] = 'x'
	}
	r.remaining -= int64(len(p))
	r.read += int64(len(p))
	return len(p), nil
}

func (r *dictionaryCountingReader) Close() error { return nil }

func TestReadDictionaryDataStopsAtLimit(t *testing.T) {
	reader := &dictionaryCountingReader{remaining: 2 * dictapi.MaxBytes}
	var stdout, stderr strings.Builder
	code := dictionaryCLI([]string{"import", "terms.csv"}, &stdout, &stderr, "unused", func(string) (io.ReadCloser, error) {
		return reader, nil
	})
	if code != exitInterrupted || !strings.Contains(stderr.String(), "larger than 8 MB") {
		t.Fatalf("code %d, stderr %q, want the oversize-file error", code, stderr.String())
	}
	if reader.read != int64(dictapi.MaxBytes+1) {
		t.Fatalf("read %d bytes, want only the oversize sentinel %d", reader.read, dictapi.MaxBytes+1)
	}
}

type dictionaryErrorWriter struct{}

func (dictionaryErrorWriter) Write([]byte) (int, error) {
	return 0, errors.New("output stopped")
}

func TestDictionaryCLIReportsJSONWriteFailure(t *testing.T) {
	socket := dictionaryServer(t, func(context.Context, string, []byte, bool) (dictapi.Result, error) {
		return dictapi.Result{Added: 1}, nil
	})
	file := writeTermsFile(t, "terms.csv", "Sol\n")
	var stderr strings.Builder
	code := dictionaryCLI([]string{"import", file, "--json"}, dictionaryErrorWriter{}, &stderr, socket, openDictionaryFile)
	if code != exitInterrupted || !strings.Contains(stderr.String(), "Cannot write the import result: output stopped") {
		t.Fatalf("code %d, stderr %q, want the output error", code, stderr.String())
	}
}

func TestDictionaryCLIUsage(t *testing.T) {
	socket := dictionaryServer(t, func(context.Context, string, []byte, bool) (dictapi.Result, error) {
		t.Error("the app was called for a usage error")
		return dictapi.Result{}, nil
	})
	file := writeTermsFile(t, "terms.csv", "Sol\n")
	for _, args := range [][]string{nil, {"export"}, {"import"}, {"import", file, file}, {"import", "--force", file}} {
		if code, _, errOut := runDictionary(socket, args...); code != exitUsage || !strings.Contains(errOut, "usage:") {
			t.Errorf("%q: code %d err %q, want usage", args, code, errOut)
		}
	}
}

func TestDictionaryCLIFailures(t *testing.T) {
	file := writeTermsFile(t, "terms.json", "{")
	if code, _, errOut := runDictionary(filepath.Join(t.TempDir(), "none.sock"), "import", file); code != exitUnavailable || !strings.Contains(errOut, "not running") {
		t.Errorf("no app: code %d err %q", code, errOut)
	}
	if code, _, errOut := runDictionary("unused", "import", filepath.Join(t.TempDir(), "missing.csv")); code != exitUnreadable || !strings.Contains(errOut, "Cannot read") {
		t.Errorf("missing file: code %d err %q", code, errOut)
	}
	socket := dictionaryServer(t, func(context.Context, string, []byte, bool) (dictapi.Result, error) {
		return dictapi.Result{}, errors.New("terms.json is not a dictionary file")
	})
	if code, _, errOut := runDictionary(socket, "import", file); code != exitInterrupted || !strings.Contains(errOut, "not a dictionary file") {
		t.Errorf("app error: code %d err %q", code, errOut)
	}
}

// notesServer serves the personal dictionary kept in *text; setErr, when
// set, is the app's answer to a replacement.
func notesServer(t *testing.T, text *string, setErr error) string {
	t.Helper()
	dir := shortTempDir(t)
	path := filepath.Join(dir, dictapi.SocketName)
	ln, err := historyapi.Listen(path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go (&dictapi.Server{
		Notes: func(context.Context) (string, error) { return *text, nil },
		SetNotes: func(_ context.Context, got string) error {
			if setErr == nil {
				*text = got
			}
			return setErr
		},
	}).Serve(ctx, ln)
	return path
}

func TestDictionaryCLINotes(t *testing.T) {
	text := "| Roth | `wrath` |\n"
	socket := notesServer(t, &text, nil)
	if code, out, errOut := runDictionary(socket, "notes"); code != exitOK || out != text || errOut != "" {
		t.Fatalf("notes: code %d out %q err %q", code, out, errOut)
	}
	want := "| 繁齐 | `凡奇` |\n"
	file := writeTermsFile(t, "notes.md", want)
	if code, out, errOut := runDictionary(socket, "notes", "set", file); code != exitOK || !strings.Contains(out, "Saved") || errOut != "" {
		t.Fatalf("notes set: code %d out %q err %q", code, out, errOut)
	}
	if code, got, msg := runDictionary(socket, "notes"); code != exitOK || got != want || msg != "" {
		t.Errorf("saved notes = %q, code %d, %q, want %q", got, code, msg, want)
	}
	for _, args := range [][]string{{"notes", "get"}, {"notes", "set"}, {"notes", "set", file, file}} {
		if code, _, errOut := runDictionary(socket, args...); code != exitUsage || !strings.Contains(errOut, "usage:") {
			t.Errorf("%q: code %d err %q, want usage", args, code, errOut)
		}
	}
}

func TestDictionaryCLINotesFailures(t *testing.T) {
	file := writeTermsFile(t, "notes.md", "new")
	none := filepath.Join(t.TempDir(), "none.sock")
	for _, args := range [][]string{{"notes"}, {"notes", "set", file}} {
		if code, _, errOut := runDictionary(none, args...); code != exitUnavailable || !strings.Contains(errOut, "not running") {
			t.Errorf("%q with no app: code %d err %q", args, code, errOut)
		}
	}
	if code, _, errOut := runDictionary("unused", "notes", "set", filepath.Join(t.TempDir(), "missing.md")); code != exitUnreadable || !strings.Contains(errOut, "Cannot read") {
		t.Errorf("missing file: code %d err %q", code, errOut)
	}
	text := "kept"
	socket := notesServer(t, &text, errors.New("the personal dictionary is being edited in Voxt"))
	if code, _, errOut := runDictionary(socket, "notes", "set", file); code != exitInterrupted || !strings.Contains(errOut, "being edited") {
		t.Errorf("app error: code %d err %q", code, errOut)
	}
	if text != "kept" {
		t.Errorf("notes %q, want them kept", text)
	}
}
