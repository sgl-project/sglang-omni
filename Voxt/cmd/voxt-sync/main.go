// Command voxt-sync migrates configuration without starting a GUI, upgrading
// an older database, contacting a service, or invoking a first-run setup.
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/datadir"
	"github.com/sgl-project/sglang-omni/Voxt/internal/edition"
	"github.com/sgl-project/sglang-omni/Voxt/internal/secrets"
	"github.com/sgl-project/sglang-omni/Voxt/internal/transfer"
)

const help = `Voxt Sync 1
  selftest                             run offline checks with disposable data
  inspect  [--in file]                 show versions and counts only
  export   --out FILE.voxtsettings     export selected settings
  preview  --in FILE                   preview .voxtlibrary or .voxtsettings
  import   --in FILE --expect TOKEN    commit the reviewed preview
  history                              list local restore points
  restore  --id ID [--expect TOKEN]    preview, then undo selected changes
  backup   --out FILE.voxtlibrary      unencrypted library with private history
  sync     --folder DIR --mode both|send|receive [--preview] [--watch]

  --db PATH            default is Voxt's configured database
  --sections LIST      prompts,preferences,dictionary,rules,snippets by default
                       optional appearance,services,models,shortcuts or all
  --source-platform macos|windows   source of an offline database
  --source-version VERSION   source Voxt version for metadata
  --profile NAME       source dictionary for a single-dictionary device
  --resolve local|remote   resolve all conflicting changes
  --choose KEY=local|remote (repeatable) overrides a conflict individually
  --approve llm.ID=URL    approve exact endpoint only when no credential exists
  --app NAME=LOCAL_ID     map an app to a verified local ID (repeatable)
  --model asr.ID=LOCAL_ID choose a locally installed model (repeatable)
  --ignore DEVICE_ID      ignore a peer (repeatable)
  --password-file PATH    single-line passphrase, or "-" for stdin
  --read-unencrypted      read a trusted legacy JSON file or library backup
  --replace               replace an existing export after explicit review

Settings exports and folder sync always require a password.
With --read-unencrypted, a password is allowed only for a new encrypted export.
Close Voxt before writing to its database. Never sync the database folder.
Preview output can contain private prompts, snippets and vocabulary.`

type args struct {
	command, db, in, out, id, expect, passwordFile, folder, mode, sections, platform, version string
	watch, preview, replace, readUnencrypted                                                  bool
	options                                                                                   transfer.Options
	ignored                                                                                   []string
}

func parse(argv []string) (args, error) {
	var a args
	if len(argv) == 0 {
		return a, flag.ErrHelp
	}
	a.command = argv[0]
	f := flag.NewFlagSet("voxt-sync", flag.ContinueOnError)
	f.SetOutput(io.Discard)
	f.StringVar(&a.db, "db", "", "")
	f.StringVar(&a.in, "in", "", "")
	f.StringVar(&a.out, "out", "", "")
	f.StringVar(&a.id, "id", "", "")
	f.StringVar(&a.expect, "expect", "", "")
	f.StringVar(&a.folder, "folder", "", "")
	f.StringVar(&a.mode, "mode", transfer.Both, "")
	f.StringVar(&a.passwordFile, "password-file", "", "")
	f.StringVar(&a.sections, "sections", "", "")
	f.StringVar(&a.platform, "source-platform", "", "")
	f.StringVar(&a.version, "source-version", "", "")
	f.StringVar(&a.options.Profile, "profile", "", "")
	f.StringVar(&a.options.Policy, "resolve", "", "")
	f.BoolVar(&a.watch, "watch", false, "")
	f.BoolVar(&a.preview, "preview", false, "")
	f.BoolVar(&a.replace, "replace", false, "")
	f.BoolVar(&a.readUnencrypted, "read-unencrypted", false, "")
	a.options.Choices = map[string]string{}
	a.options.Available = map[string]string{}
	a.options.Approved = map[string]string{}
	a.options.MapApps = map[string]appctx.App{}
	for _, name := range []string{"choose", "model", "app", "approve"} {
		f.Func(name, "", func(s string) error {
			k, v, ok := strings.Cut(s, "=")
			if !ok || k == "" || v == "" {
				return errors.New("expected name=value")
			}
			switch name {
			case "choose":
				if v != transfer.Local && v != transfer.Remote {
					return errors.New("invalid choice")
				}
				a.options.Choices[k] = v
			case "model":
				a.options.Available[k] = v
			case "app":
				a.options.MapApps[k] = appctx.App{Name: k, BundleID: v}
			case "approve":
				a.options.Approved[k] = v
			}
			return nil
		})
	}
	f.Func("ignore", "", func(s string) error { a.ignored = append(a.ignored, s); return nil })
	if err := f.Parse(argv[1:]); err != nil {
		return a, err
	}
	if f.NArg() != 0 {
		return a, errors.New("unexpected argument")
	}
	if !slices.Contains([]string{"", transfer.Remote, transfer.Local}, a.options.Policy) {
		return a, errors.New("invalid resolution")
	}
	if a.watch && (a.command != "sync" || a.preview || a.expect != "" || len(a.options.Choices) > 0 || a.options.Policy != "" || len(a.options.Approved) > 0) {
		return a, errors.New("watch mode cannot carry one-time approvals or resolutions")
	}
	if a.preview && a.command != "sync" {
		return a, errors.New("use the preview command for manual transfers")
	}
	if a.readUnencrypted {
		if a.in == "" || !slices.Contains([]string{"preview", "import", "inspect", "export"}, a.command) {
			return a, errors.New("--read-unencrypted requires an input file")
		}
		if a.passwordFile != "" && a.command != "export" {
			return a, errors.New("cannot use a password to read an unencrypted file")
		}
	}
	switch a.sections {
	case "":
		a.options.Sections = transfer.Defaults
	case "all":
		a.options.Sections = transfer.Sections
	default:
		a.options.Sections = strings.Split(a.sections, ",")
	}
	a.options.Vacant = func(account string) bool {
		return secrets.Key(account, "").Vacant()
	}
	return a, nil
}

func clientName(name string) bool {
	n := strings.TrimSuffix(strings.ToLower(name), ".exe")
	return n == "voxt" || n == "voxtnew" || n == "voxt preview" || n == "voxtpreview" || n == "voxt-sync-app"
}

func defaultDB() (string, string, error) {
	root, err := os.UserConfigDir()
	if err != nil {
		return "", "", err
	}
	def := filepath.Join(root, edition.Profile)
	dir := datadir.ReadLocation(def).Dir
	if dir == "" {
		dir = def
	}
	return filepath.Join(dir, transfer.DBName), def, nil
}

func (a args) canWrite() error {
	def, home, err := defaultDB()
	if err != nil {
		return err
	}
	file, err := os.Stat(a.db)
	if err != nil {
		return err
	}
	live, err := os.Stat(def)
	if err != nil && !errors.Is(err, os.ErrNotExist) {
		return err
	}
	if live != nil && os.SameFile(file, live) {
		for _, path := range []string{filepath.Join(home, datadir.MoveFile), filepath.Join(home, datadir.ResetFile), filepath.Join(filepath.Dir(def), datadir.ImportFile)} {
			if _, err := os.Stat(path); !errors.Is(err, os.ErrNotExist) {
				return errors.New("a Voxt move, reset or restore is pending")
			}
		}
		yes, err := running()
		if err != nil {
			return fmt.Errorf("cannot verify Voxt has quit: %w", err)
		}
		if yes {
			return errors.New("quit Voxt completely before applying configuration")
		}
	}
	return nil
}

func (a args) password(stdin io.Reader) ([]byte, error) {
	if a.passwordFile == "" {
		return nil, nil
	}
	r := stdin
	if a.passwordFile != "-" {
		f, err := os.Open(a.passwordFile)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		r = f
	}
	var b []byte
	var err error
	var interactive bool
	if f, ok := r.(*os.File); ok && a.passwordFile == "-" {
		if st, e := f.Stat(); e == nil && st.Mode()&os.ModeCharDevice != 0 {
			reset, e := hideInput(f.Fd())
			if e != nil {
				return nil, e
			}
			interactive = true
			fmt.Fprint(os.Stderr, "Transfer password: ")
			b, err = bufio.NewReader(io.LimitReader(f, 1027)).ReadBytes('\n')
			if errors.Is(err, io.EOF) {
				err = nil
			}
			err = errors.Join(err, reset())
			fmt.Fprintln(os.Stderr)
		}
	}
	if !interactive {
		b, err = io.ReadAll(io.LimitReader(r, 1027))
	}
	if err != nil {
		clear(b)
		return nil, err
	}
	p := []byte(strings.TrimSuffix(strings.TrimSuffix(string(b), "\n"), "\r"))
	clear(b)
	if !transfer.ValidPassword(p) {
		clear(p)
		return nil, transfer.ErrPassword
	}
	return p, nil
}

func (a args) checkOutput(ext string) error {
	if !strings.EqualFold(filepath.Ext(a.out), ext) {
		return errors.New("expected output extension " + ext)
	}
	f, err := os.Lstat(a.out)
	if errors.Is(err, os.ErrNotExist) {
		return nil
	}
	if err != nil {
		return err
	}
	if !a.replace || !f.Mode().IsRegular() {
		return errors.New("output exists, choose a new file or add --replace")
	}
	db, err := os.Stat(a.db)
	if err != nil {
		return err
	}
	if os.SameFile(f, db) {
		return errors.New("cannot overwrite the active database")
	}
	return nil
}

func run(ctx context.Context, argv []string, stdin io.Reader, out, stderr io.Writer) error {
	if len(argv) == 0 || slices.Contains([]string{"help", "-h", "--help"}, argv[0]) {
		_, err := fmt.Fprintln(out, help)
		return err
	}
	if argv[0] == "selftest" {
		if len(argv) != 1 {
			return errors.New("selftest accepts no arguments and never opens an existing library")
		}
		return selfTest(ctx, out)
	}
	a, err := parse(argv)
	if err != nil {
		return err
	}
	if a.db == "" {
		a.db, _, err = defaultDB()
		if err != nil {
			return err
		}
	}
	if a.db, err = filepath.Abs(a.db); err != nil {
		return err
	}
	pw, err := a.password(stdin)
	if err != nil {
		return err
	}
	defer clear(pw)
	enc := json.NewEncoder(out)
	enc.SetEscapeHTML(false)
	src := transfer.Source{Platform: a.platform, Version: a.version, Sections: a.options.Sections, Profile: a.options.Profile}
	readFile := func() (transfer.Document, error) {
		if a.readUnencrypted {
			return transfer.ReadUnencryptedFile(ctx, a.in, src)
		}
		doc, err := transfer.ReadFile(ctx, a.in, pw, src)
		if errors.Is(err, transfer.ErrUnencrypted) {
			return doc, errors.New("only open a trusted unencrypted file with --read-unencrypted")
		}
		return doc, err
	}
	var plan transfer.Plan
	switch a.command {
	case "inspect", "export":
		if a.command == "export" && len(pw) == 0 {
			return errors.New("settings exports require --password-file")
		}
		var doc transfer.Document
		if a.in != "" {
			doc, err = readFile()
		} else {
			var raw transfer.Data
			raw, err = transfer.Read(ctx, a.db)
			if err == nil {
				doc, err = transfer.Export(raw, src)
			}
		}
		if err != nil {
			return err
		}
		if a.command == "export" {
			if a.in != "" {
				doc, err = transfer.Select(doc, src)
				if err != nil {
					return err
				}
			}
			if err := a.checkOutput(".voxtsettings"); err != nil {
				return err
			}
			if err := transfer.WriteFile(a.out, doc, pw); err != nil {
				return err
			}
		}
		counts := map[string]int{}
		for _, i := range doc.Items {
			counts[i.Kind]++
		}
		return enc.Encode(map[string]any{"format": doc.Format, "formatVersion": doc.FormatVersion, "databaseVersion": doc.DatabaseVersion, "settingsVersion": doc.SettingsVersion,
			"platform": doc.SourcePlatform, "sourceVersion": doc.SourceVersion, "sections": doc.Sections, "excludedServices": doc.ExcludedServices, "counts": counts, "out": a.out})
	case "preview", "import":
		doc, err := readFile()
		if err != nil {
			return err
		}
		d, err := transfer.Read(ctx, a.db)
		if err != nil {
			return err
		}
		plan, err = transfer.Preview(d, doc, a.options)
		if errors.Is(err, transfer.ErrProfile) {
			if e := enc.Encode(map[string]any{"profiles": doc.ProfileNames()}); e != nil {
				return e
			}
		}
		if err != nil {
			return err
		}
		if a.command == "preview" {
			return enc.Encode(plan)
		}
	case "history":
		list, err := transfer.History(a.db)
		if err != nil {
			return err
		}
		return enc.Encode(list)
	case "restore":
		plan, err = transfer.RestorePlan(ctx, a.db, a.id, a.options)
		if err != nil {
			return err
		}
		if a.expect == "" {
			return enc.Encode(plan)
		}
	case "backup":
		if a.passwordFile != "" {
			return errors.New("official library files are not encrypted")
		}
		if err := a.checkOutput(".voxtlibrary"); err != nil {
			return err
		}
		if filepath.Base(a.db) != transfer.DBName {
			return errors.New("select the Voxt database")
		}
		if err := datadir.ExportSnapshot(ctx, a.db, a.out); err != nil {
			return err
		}
		return enc.Encode(map[string]any{"library": a.out})
	case "sync":
		if len(pw) == 0 {
			return transfer.ErrPassword
		}
		req := transfer.SyncRequest{SourceVersion: a.version, Folder: a.folder, Mode: a.mode, Password: pw, Options: a.options, PreviewOnly: a.preview, Review: a.expect, Ignored: a.ignored}
		if !a.preview && (len(a.options.Choices) > 0 || len(a.options.Approved) > 0 || a.options.Policy != "") && a.expect == "" {
			return transfer.ErrStale
		}
		step := func() error {
			if !a.preview && a.mode != transfer.Send {
				if err := a.canWrite(); err != nil {
					return err
				}
			}
			r, e := transfer.Sync(ctx, a.db, req)
			r.Token = r.Plan.Token
			if a.preview && errors.Is(e, transfer.ErrConflict) {
				e = nil
			}
			if !a.preview && !errors.Is(e, transfer.ErrConflict) {
				r.Changes = nil
			}
			if err := enc.Encode(r); err != nil {
				return err
			}
			return e
		}
		if !a.watch {
			return step()
		}
		return transfer.Watch(ctx, a.db, a.folder, step, func(err error) { fmt.Fprintln(stderr, err) })
	default:
		return errors.New("unknown command, use --help")
	}
	if plan.Token != a.expect || a.expect == "" {
		return transfer.ErrStale
	}
	if err := a.canWrite(); err != nil {
		return err
	}
	r, err := transfer.Commit(ctx, a.db, plan)
	if err != nil {
		return err
	}
	return enc.Encode(r)
}

func main() {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	err := run(ctx, os.Args[1:], os.Stdin, os.Stdout, os.Stderr)
	stop()
	if err != nil && !errors.Is(err, context.Canceled) {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
