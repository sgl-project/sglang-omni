package main

// `Voxt dictionary import FILE` (docs/dictionary-import.md): the terms of
// a CSV, text or Voxt 1.x file merged into the dictionary, as Dictionary →
// Import… does. The command reads the file itself, so the app needs no
// access to the user's folders, and sends it to the running app over
// internal/dictapi's socket. `Voxt dictionary notes` prints the personal
// dictionary's Markdown, and `Voxt dictionary notes set FILE` replaces it.
// Their messages are English, as the app's other developer commands.

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/dictapi"
)

const dictionaryUsage = `usage:
  Voxt dictionary import [--dry-run] [--json] FILE
FILE is CSV (term, aliases, note, enabled), text (.txt: a term per line,
"Term = alias, alias") or a Voxt 1.x dictionary export (.json).
--dry-run says what the import would do and saves nothing.
  Voxt dictionary notes
  Voxt dictionary notes set FILE
notes prints the personal dictionary's Markdown; notes set replaces it
with FILE.`

func runDictionaryCLI(args []string) int {
	return dictionaryCLI(args, os.Stdout, os.Stderr, filepath.Join(filepath.Dir(historySocketPath()), dictapi.SocketName), openDictionaryFile)
}

func openDictionaryFile(path string) (io.ReadCloser, error) {
	return os.Open(path)
}

func readDictionaryData(reader io.Reader) ([]byte, error) {
	return io.ReadAll(io.LimitReader(reader, dictapi.MaxBytes+1))
}

// readDictionaryFile reads the command's FILE, with its message on stderr
// when it cannot.
func readDictionaryFile(in string, stderr io.Writer, openFile func(string) (io.ReadCloser, error)) ([]byte, bool) {
	file, err := openFile(in)
	if err == nil {
		var data []byte
		data, err = readDictionaryData(file)
		if closeErr := file.Close(); err == nil {
			err = closeErr
		}
		if err == nil {
			return data, true
		}
	}
	fmt.Fprintf(stderr, "Cannot read %s: %v\n", in, err)
	return nil, false
}

// dictionaryNotesCLI is `Voxt dictionary notes [set FILE]`.
func dictionaryNotesCLI(args []string, stdout, stderr io.Writer, socket string, openFile func(string) (io.ReadCloser, error)) int {
	var err error
	switch {
	case len(args) == 0:
		var text string
		if text, err = dictapi.Notes(socket); err == nil {
			_, err = io.WriteString(stdout, text)
		}
	case len(args) == 2 && args[0] == "set":
		data, ok := readDictionaryFile(args[1], stderr, openFile)
		if !ok {
			return exitUnreadable
		}
		if err = dictapi.SetNotes(socket, data); err == nil {
			fmt.Fprintln(stdout, "Saved the personal dictionary.")
		}
	default:
		fmt.Fprintln(stderr, dictionaryUsage)
		return exitUsage
	}
	switch {
	case errors.Is(err, dictapi.ErrUnavailable):
		fmt.Fprintln(stderr, "Voxt is not running. Open Voxt, then run the command again.")
		return exitUnavailable
	case err != nil:
		fmt.Fprintf(stderr, "The command stopped: %v\n", err)
		return exitInterrupted
	}
	return exitOK
}

func dictionaryCLI(args []string, stdout, stderr io.Writer, socket string, openFile func(string) (io.ReadCloser, error)) int {
	if len(args) > 0 && args[0] == "notes" {
		return dictionaryNotesCLI(args[1:], stdout, stderr, socket, openFile)
	}
	if len(args) == 0 || args[0] != "import" {
		fmt.Fprintln(stderr, dictionaryUsage)
		return exitUsage
	}
	fs := flag.NewFlagSet("dictionary import", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dryRun := fs.Bool("dry-run", false, "")
	asJSON := fs.Bool("json", false, "")
	// Options may come after FILE too: flag stops at the first argument.
	var files []string
	for rest := args[1:]; ; {
		if err := fs.Parse(rest); err != nil {
			fmt.Fprintln(stderr, dictionaryUsage)
			return exitUsage
		}
		if fs.NArg() == 0 {
			break
		}
		files, rest = append(files, fs.Arg(0)), fs.Args()[1:]
	}
	if len(files) != 1 {
		fmt.Fprintln(stderr, dictionaryUsage)
		return exitUsage
	}
	in := files[0]
	data, ok := readDictionaryFile(in, stderr, openFile)
	if !ok {
		return exitUnreadable
	}
	res, err := dictapi.Import(socket, filepath.Base(in), data, *dryRun)
	switch {
	case errors.Is(err, dictapi.ErrUnavailable):
		fmt.Fprintln(stderr, "Voxt is not running. Open Voxt, then run the command again.")
		return exitUnavailable
	case err != nil:
		fmt.Fprintf(stderr, "The import stopped: %v\n", err)
		return exitInterrupted
	}
	if *asJSON {
		enc := json.NewEncoder(stdout)
		enc.SetEscapeHTML(false)
		if err := enc.Encode(res); err != nil {
			fmt.Fprintf(stderr, "Cannot write the import result: %v\n", err)
			return exitInterrupted
		}
		return exitOK
	}
	verb := "Imported"
	if res.DryRun {
		verb = "Would import"
	}
	fmt.Fprintf(stdout, "%s: %d new, %d updated, %d rows skipped.\n", verb, res.Added, res.Updated, res.Skipped)
	return exitOK
}
