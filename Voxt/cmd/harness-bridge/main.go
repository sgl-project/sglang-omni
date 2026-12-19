// harness-bridge does the tasks of a spoken conversation on this Mac: the
// server hears the user and speaks, and passes what they want done here,
// where DeepSeek Harness (dsh) does it. It connects to the server, so
// this Mac opens no port to the outside, and a task goes on while the two
// are apart. The page beside it shows the tasks and can stop them.
//
//	harness-bridge -address FILE -dir FOLDER -home FOLDER [-review] [-confine] [-full-access] [-backup-dir FOLDER]
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"syscall"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func main() {
	user, err := os.UserHomeDir()
	if err != nil {
		log.Fatal(err)
	}
	run("/Applications", filepath.Join(user, "Applications"))
}

func run(roots ...string) {
	address := flag.String("address", "", "file with the HTTPS task address, read at each connection")
	backups := flag.String("backup-dir", "", "save a ZIP before each turn outside -dir and -home (optional, 256 MiB per turn, 1 GiB total)")
	dir := flag.String("dir", "", "folder dsh works in")
	home := flag.String("home", "", "folder where dsh keeps its sign-in and its conversations")
	listen := flag.String("listen", "127.0.0.1:8801", "where the page finds the tasks")
	confine := flag.Bool("confine", false, "restrict access to your home folder while allowing the task folder, dsh home and app")
	review := flag.Bool("review", false, "read back each task before starting, support parallel conversations and request approvals on the local page")
	full := flag.Bool("full-access", false, "allow unrestricted, unattended tasks instead of -review or -confine")
	flag.Parse()
	if *address == "" || *dir == "" || *home == "" {
		flag.Usage()
		os.Exit(2)
	}
	if *full == (*review || *confine) {
		log.Fatal("choose -review, -confine, or both. Use -full-access alone only for unrestricted tasks without confirmation")
	}
	if !localReviewAddress(*listen) {
		log.Fatal("tasks require a local -listen address such as 127.0.0.1:8801")
	}
	client, err := taskClient(os.Getenv("SGLANG_TASK_PEM"))
	if err != nil {
		log.Fatal(err)
	}
	cfg, err := config(*dir, *home, *confine, roots...)
	if err != nil {
		log.Fatal(err)
	}
	cfg.BackupDir = *backups
	cfg.Approve = *review
	if *full {
		log.Print("dsh can read, change and delete all your files, and does not ask first; -confine keeps it in -dir")
	}
	log.Print("the conversation a task starts with, and the files dsh reads, are sent to DeepSeek")
	ctx, done := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM, syscall.SIGHUP)
	defer done()
	tasks := newTasks(cfg)
	page := &http.Server{Addr: *listen, Handler: tasks.page()}
	go func() {
		if err := page.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
			log.Fatal(err)
		}
	}()
	tasks.connect(ctx, *address, client)
	_ = page.Close()
	tasks.close()
}

// Only the local page may receive approval keys. Never bind to every interface.
func localReviewAddress(address string) bool {
	host, _, err := net.SplitHostPort(address)
	return err == nil && (host == "127.0.0.1" || host == "localhost")
}

// config is how dsh runs here.
func config(dir, home string, confine bool, roots ...string) (harness.Config, error) {
	cfg := harness.Config{Aloud: true, Verify: harness.VerifyDesktop}
	var err error
	for real, path := range map[*string]string{&cfg.Dir: dir, &cfg.Home: home} {
		if *real, err = filepath.EvalSymlinks(path); err == nil {
			*real, err = filepath.Abs(*real)
		}
		if err == nil && confine && holdsHome(*real) {
			err = fmt.Errorf("%s holds your whole home folder: choose a folder in it, or run without -confine", path)
		}
		if err != nil {
			return cfg, err
		}
	}
	program, err := harness.FindRuntime(roots...)
	if err != nil {
		return cfg, err
	}
	if program, err = filepath.EvalSymlinks(program); err != nil {
		return cfg, err
	}
	if !confine {
		cfg.Command = []string{program}
		return cfg, nil
	}
	// The CLI also loads the Electron binary and resources inside Contents.
	contents := filepath.Clean(filepath.Join(filepath.Dir(program), "../../../.."))
	cfg.Command = append(closed(cfg.Dir, contents, cfg.Home), program)
	cfg.Bare = true
	// "~" is the folder; what the runtime unpacks for itself is not in it.
	cfg.Env = []string{"HOME=" + cfg.Dir, "PKG_NATIVE_CACHE_PATH=" + filepath.Join(cfg.Home, "cache")}
	return cfg, nil
}

// holdsHome reports whether dir is the user's home folder or one above it.
func holdsHome(dir string) bool {
	in, _ := os.Stat(dir)
	at, _ := os.UserHomeDir()
	for ; ; at = filepath.Dir(at) {
		if one, _ := os.Stat(at); os.SameFile(one, in) {
			return true
		}
		if at == filepath.Dir(at) {
			return false
		}
	}
}
