package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

const settingsUsage = `Usage: Voxt settings export-rewrite|preview-rewrite --db LIBRARY --password-stdin FILE.voxtsettings
Supply one password line through a pipe. The preview prints both prompts to standard output.`

func settingsCLI(args []string, stdin io.Reader, stdout, stderr io.Writer) int {
	fs := flag.NewFlagSet("settings", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	db := fs.String("db", "", "")
	pipe := fs.Bool("password-stdin", false, "")
	if len(args) == 0 || (args[0] != "export-rewrite" && args[0] != "preview-rewrite") ||
		fs.Parse(args[1:]) != nil || fs.NArg() != 1 || *db == "" || !*pipe {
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
