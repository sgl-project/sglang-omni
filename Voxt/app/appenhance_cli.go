package main

// `Voxt app-enhancement rules [set [--merge] FILE]`
// (docs/app-enhancement-cli.md): prints the App enhancement rules JSON or
// updates them in the running app over internal/appctxapi's socket so the
// next dictation picks them up without a restart. Its messages are English,
// as the app's other developer commands.

import (
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctxapi"
)

const appEnhancementUsage = `usage:
  Voxt app-enhancement rules
  Voxt app-enhancement rules set [--merge] FILE
rules prints the App enhancement rules as JSON; rules set replaces them
with FILE (--merge replaces matching group IDs whole and adds new ones,
keeping other groups).`

func runAppEnhancementCLI(args []string) int {
	return appEnhancementCLI(args, os.Stdout, os.Stderr, filepath.Join(filepath.Dir(historySocketPath()), appctxapi.SocketName), openAppEnhancementFile)
}

func openAppEnhancementFile(path string) (io.ReadCloser, error) {
	return os.Open(path)
}

func readAppEnhancementData(reader io.Reader) ([]byte, error) {
	return io.ReadAll(io.LimitReader(reader, appctxapi.MaxBytes+1))
}

func readAppEnhancementFile(in string, stderr io.Writer, openFile func(string) (io.ReadCloser, error)) ([]byte, bool) {
	file, err := openFile(in)
	if err == nil {
		var data []byte
		data, err = readAppEnhancementData(file)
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

func appEnhancementCLI(args []string, stdout, stderr io.Writer, socket string, openFile func(string) (io.ReadCloser, error)) int {
	if len(args) == 0 || args[0] != "rules" {
		fmt.Fprintln(stderr, appEnhancementUsage)
		return exitUsage
	}
	rest := args[1:]
	if len(rest) == 0 {
		data, err := appctxapi.Rules(socket)
		if err == nil {
			_, err = stdout.Write(data)
		}
		return appEnhancementCLIResult(stderr, err)
	}
	if rest[0] != "set" {
		fmt.Fprintln(stderr, appEnhancementUsage)
		return exitUsage
	}
	fs := flag.NewFlagSet("app-enhancement rules set", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	merge := fs.Bool("merge", false, "")
	// Options may come after FILE too: flag stops at the first argument.
	var files []string
	for tail := rest[1:]; ; {
		if err := fs.Parse(tail); err != nil {
			fmt.Fprintln(stderr, appEnhancementUsage)
			return exitUsage
		}
		if fs.NArg() == 0 {
			break
		}
		files, tail = append(files, fs.Arg(0)), fs.Args()[1:]
	}
	if len(files) != 1 {
		fmt.Fprintln(stderr, appEnhancementUsage)
		return exitUsage
	}
	data, ok := readAppEnhancementFile(files[0], stderr, openFile)
	if !ok {
		return exitUnreadable
	}
	res, err := appctxapi.SetRules(socket, data, *merge)
	if err != nil {
		return appEnhancementCLIResult(stderr, err)
	}
	if res.Merged {
		_, err = fmt.Fprintf(stdout, "Saved App enhancement rules: %d added, %d updated (%s total).\n", res.Added, res.Updated, groupCount(res.Groups))
	} else {
		_, err = fmt.Fprintf(stdout, "Saved App enhancement rules (%s).\n", groupCount(res.Groups))
	}
	return appEnhancementCLIResult(stderr, err)
}

func appEnhancementCLIResult(stderr io.Writer, err error) int {
	switch {
	case errors.Is(err, appctxapi.ErrUnavailable):
		fmt.Fprintln(stderr, "Voxt is not running. Open Voxt, then run the command again.")
		return exitUnavailable
	case err != nil:
		fmt.Fprintf(stderr, "The command stopped: %v\n", err)
		return exitInterrupted
	}
	return exitOK
}

func groupCount(n int) string {
	if n == 1 {
		return "1 group"
	}
	return fmt.Sprintf("%d groups", n)
}
