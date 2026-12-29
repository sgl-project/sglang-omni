package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/edition"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

const settingsUsage = `Usage: Voxt settings export-rewrite|preview-rewrite|apply-rewrite --db LIBRARY --password-stdin [--expect TOKEN] FILE.voxtsettings
       Voxt settings undo-rewrite --db LIBRARY --password-stdin [--expect TOKEN]
Apply and undo show a review until confirmed with --expect. Quit Voxt before confirming.
Supply one password line through a pipe. The preview prints both prompts to standard output.`

var lockForSettingsWrite = func() bool {
	return os.Getenv("MYGO_GENERATE") == "" && nameApp() == nil && mygo.App.RequestSingleInstanceLock()
}

func libraryChangePending(path string) bool {
	root, err := os.UserConfigDir()
	if err != nil {
		return true
	}
	home := filepath.Join(root, edition.Profile)
	for _, file := range []string{filepath.Join(filepath.Dir(path), datadir.ImportFile), filepath.Join(home, datadir.MoveFile), filepath.Join(home, datadir.ResetFile)} {
		if _, err := os.Lstat(file); !os.IsNotExist(err) {
			return true
		}
	}
	return false
}

func settingsCLI(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("settings", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	db := fs.String("db", "", "")
	pipe := fs.Bool("password-stdin", false, "")
	expect := fs.String("expect", "", "")
	if len(args) == 0 || fs.Parse(args[1:]) != nil || *db == "" || !*pipe {
		fmt.Fprintln(stderr, settingsUsage)
		return exitUsage
	}
	undo := args[0] == "undo-rewrite"
	edit := undo || args[0] == "apply-rewrite"
	if (!edit && (args[0] != "export-rewrite" && args[0] != "preview-rewrite" || *expect != "")) ||
		(undo && fs.NArg() != 0) || (!undo && (fs.NArg() != 1 || fs.Arg(0) == "")) {
		fmt.Fprintln(stderr, settingsUsage)
		return exitUsage
	}
	if f, ok := stdin.(*os.File); ok {
		if info, err := f.Stat(); err != nil || info.Mode()&os.ModeCharDevice != 0 {
			fmt.Fprintln(stderr, "Supply the password through a pipe or redirected input.")
			return exitUsage
		}
	}
	data, err := io.ReadAll(io.LimitReader(stdin, 1027))
	defer clear(data)
	pass := bytes.TrimSuffix(bytes.TrimSuffix(data, []byte("\n")), []byte("\r"))
	if err != nil || len(pass) < 8 || len(pass) > 1024 || bytes.ContainsAny(pass, "\r\n\x00") || len(bytes.TrimSpace(pass)) == 0 {
		fmt.Fprintln(stderr, "Supply one nonblank password of 8 to 1024 bytes.")
		return exitUsage
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	if edit {
		if *expect != "" && (!lockForSettingsWrite() || libraryChangePending(*db)) {
			fmt.Fprintln(stderr, "Finish pending library changes and quit Voxt before changing saved settings.")
			return exitInterrupted
		}
		review, err := transfer.ChangeRewrite(ctx, *db, fs.Arg(0), pass, *expect)
		if err != nil {
			fmt.Fprintln(stderr, "Cannot change the Rewrite prompt. Check the password, library and file, then review again.")
			return exitInterrupted
		}
		if *expect == "" && json.NewEncoder(stdout).Encode(review) != nil {
			fmt.Fprintln(stderr, "Cannot write the review.")
			return exitInterrupted
		}
		return exitOK
	}
	local, err := transfer.ReadRewrite(ctx, *db)
	if err != nil {
		fmt.Fprintln(stderr, "Cannot read the saved Rewrite prompt.")
		return exitUnreadable
	}
	path := fs.Arg(0)
	if args[0] == "export-rewrite" {
		if err := local.Export(path, pass); err != nil {
			fmt.Fprintln(stderr, "Cannot export the Rewrite prompt:", err)
			return exitInterrupted
		}
		return exitOK
	}
	incoming, err := transfer.PreviewRewrite(path, pass)
	if err != nil {
		fmt.Fprintln(stderr, "Cannot preview the Rewrite prompt:", err)
		return exitInterrupted
	}
	if err := json.NewEncoder(stdout).Encode(map[string]string{"local": local.Prompt, "incoming": incoming}); err != nil {
		fmt.Fprintln(stderr, "Cannot write the preview.")
		return exitInterrupted
	}
	return exitOK
}
