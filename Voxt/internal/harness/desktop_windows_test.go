package harness

import (
	"bytes"
	"context"
	"crypto/sha512"
	"encoding/base64"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/foldersnap"
	"github.com/sgl-project/sglang-omni/Voxt/internal/privatefile"
)

// Profiles and model calls are synthetic. Never discover a user's account,
// base URL, live credentials, chosen workspace or running desktop instance.
func isolatedWindowsTask(t *testing.T) Config {
	t.Helper()
	base := t.TempDir()
	for name, sub := range map[string]string{"USERPROFILE": "profile", "LOCALAPPDATA": "local", "APPDATA": "roaming", "TEMP": "tmp", "TMP": "tmp"} {
		dir := filepath.Join(base, sub)
		if err := os.MkdirAll(dir, 0700); err != nil {
			t.Fatal(err)
		}
		t.Setenv(name, dir)
	}
	cfg := Config{Home: filepath.Join(base, "sdk"), Dir: filepath.Join(base, "文档 Test"), BackupDir: filepath.Join(base, "archives"), Bare: true, Approve: true}
	if err := PrepareHome(cfg.Home); err != nil {
		t.Fatal(err)
	}
	if err := os.Mkdir(cfg.Dir, 0700); err != nil {
		t.Fatal(err)
	}
	return cfg
}

func TestWindowsTaskBoundaries(t *testing.T) {
	cfg := isolatedWindowsTask(t)
	t.Setenv("NODE_OPTIONS", "ignored")
	t.Setenv("DEEPSEEK_API_KEY", "unrelated")
	t.Setenv("VOXT_TASK_KEY", "old-key")
	for _, name := range environ(cfg) {
		if strings.Contains(name, "old-key") || strings.Contains(name, "unrelated") || strings.Contains(name, "NODE_OPTIONS") || strings.Contains(name, "/homebrew") {
			t.Error("unexpected environment inheritance")
		}
	}
	dir, _, err := pluginDir(cfg)
	if err != nil {
		t.Fatal(err)
	}
	defer os.RemoveAll(dir)
	if privatefile.Check(dir) != nil {
		t.Fatal("plugin material is not private")
	}
	var auth pipeAuth
	raw, err := os.ReadFile(filepath.Join(dir, "pipe.json"))
	if err != nil || json.Unmarshal(raw, &auth) != nil || !strings.HasPrefix(auth.Path, "\\\\.\\pipe\\voxt-dsh-") || len(auth.Token) < 24 {
		t.Fatal("missing private channel")
	}
	home := os.Getenv("USERPROFILE")
	if err := os.Mkdir(filepath.Join(home, ".ssh"), 0700); err != nil {
		t.Fatal(err)
	}
	for _, d := range []string{home, filepath.Join(home, ".ssh")} {
		if !errors.Is(checkBackupPath(d, true), os.ErrPermission) {
			t.Fatal("private backup accepted")
		}
	}
	if checkBackupPath(cfg.Dir, true) != nil {
		t.Fatal("normal workspace denied")
	}
	path := filepath.Join(cfg.Dir, "演示.txt")
	if err := os.WriteFile(path, []byte("a"), 0600); err != nil {
		t.Fatal(err)
	}
	info, err := os.Lstat(path)
	if err != nil || !ownedDocument(path, info) {
		t.Fatalf("ordinary file rejected: %v", err)
	}
	if err := os.Link(path, path+".second"); err != nil {
		t.Fatal(err)
	}
	if ownedDocument(path, info) || New(cfg).saveFolder(cfg.BackupDir) == nil {
		t.Fatal("accepted hard link")
	}
}

func TestWindowsBackupAndUndo(t *testing.T) {
	cfg := isolatedWindowsTask(t)
	cfg.ID = "voxt-123"
	s := New(cfg)
	defer s.Close()
	check := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}
	file := filepath.Join(cfg.Dir, "子目录", "演示.txt")
	check(os.MkdirAll(filepath.Dir(file), 0700))
	check(os.WriteFile(file, []byte("before"), 0600))
	before, err := foldersnap.Look(cfg.Dir, 100)
	check(err)
	check(s.saveFolder(cfg.BackupDir))
	check(s.backupLocal("子目录/演示.txt"))
	_, err = VersionDir(cfg.Home, cfg.ID)
	check(err)
	check(os.WriteFile(file, []byte("after"), 0600))
	after, err := foldersnap.Look(cfg.Dir, 100)
	check(err)
	choices := foldersnap.UndoFiles(cfg.Dir, s.Snapshot().Backup, before, after)
	if len(choices) != 1 {
		t.Fatalf("undo choices: %+v", choices)
	}
	_, err = choices[0].Apply(cfg.Dir)
	check(err)
	data, err := os.ReadFile(file)
	check(err)
	if string(data) != "before" {
		t.Error("failed to restore original")
	}
}

func TestWindowsSignedDesktopInstall(t *testing.T) {
	setup := os.Getenv("VOXT_TEST_DSH_WIN_SETUP")
	if setup == "" {
		t.Skip("requires a local copy of the official signed Windows release")
	}
	_ = isolatedWindowsTask(t)
	dir := filepath.Join(os.TempDir(), "desktop", WindowsVersion)
	if err := stageWindows(t.Context(), dir, func(dst *os.File) error {
		src, err := os.Open(setup)
		if err != nil {
			return err
		}
		defer src.Close()
		sum := sha512.New()
		n, err := io.Copy(io.MultiWriter(dst, sum), src)
		if err != nil {
			return err
		}
		if n != windowsRelease.Size || base64.StdEncoding.EncodeToString(sum.Sum(nil)) != windowsRelease.SHA512 {
			return ErrDamaged
		}
		return nil
	}); err != nil {
		t.Fatal(err)
	}
	bin, err := FindWindowsDesktop(dir)
	if err != nil || bin != filepath.Join(dir, windowsExecutable) {
		t.Fatalf("discovery: %v", err)
	}
	if err := VerifyDesktop(t.Context(), bin); err != nil {
		t.Fatal(err)
	}
	if err := stageWindows(t.Context(), dir, func(*os.File) error { t.Fatal("second install overwrote existing runtime"); return nil }); !errors.Is(err, os.ErrExist) {
		t.Error(err)
	}
	// Change only a file in the test install, never in the source.
	if err := os.WriteFile(filepath.Join(dir, "resources", "tray.ico"), []byte("test-change"), 0600); err != nil {
		t.Fatal(err)
	}
	if VerifyDesktop(t.Context(), bin) == nil {
		t.Fatal("accepted a modified support file")
	}
}

// Run the signed, pinned desktop SDK against a deterministic local model.
func TestWindowsSignedTask(t *testing.T) {
	bin := os.Getenv("VOXT_TEST_DSH_WIN_BIN")
	if bin == "" {
		t.Skip("requires the extracted Windows desktop release")
	}
	cfg := isolatedWindowsTask(t)
	if err := signedWindowsBinary(bin); err != nil {
		t.Fatalf("Authenticode: %v", err)
	}
	got, err := windowsManifest(t.Context(), filepath.Dir(bin))
	if err != nil || got != windowsTree {
		t.Fatalf("tree: %s, %v", got, err)
	}
	cfg.Verify = VerifyDesktop
	cfg.Command = []string{bin}
	cfg.Model = "local-fixture"
	cfg.Env = []string{CompatibleKeyEnv + "=voxt-fake-key"}
	at := filepath.Join(cfg.Dir, "示例.txt")
	if err := os.WriteFile(at, []byte("fixture-first"), 0600); err != nil {
		t.Fatal(err)
	}
	private := filepath.Join(os.Getenv("USERPROFILE"), "secret-test.txt")
	if err := os.WriteFile(private, []byte("must-not-read-this-769"), 0600); err != nil {
		t.Fatal(err)
	}
	var calls atomic.Int32
	var cancelNext atomic.Bool
	waiting := make(chan bool, 1)
	model := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := int(calls.Add(1))
		if r.URL.Path != "/v1/chat/completions" || r.Header.Get("Authorization") != "Bearer voxt-fake-key" {
			t.Error("wrong fake route or account")
		}
		var request struct {
			Tools    []struct{ Function struct{ Name string } }
			Messages json.RawMessage
		}
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Error(err)
		}
		var names []string
		for _, tool := range request.Tools {
			name := tool.Function.Name
			if !slices.Contains([]string{"read", "write", "edit", "ask_user_question"}, name) {
				t.Error("unexpected tool", name)
			}
			names = append(names, name)
		}
		if !slices.Contains(names, "read") || !slices.Contains(names, "write") {
			t.Errorf("missing document tools: %v", names)
		}
		if bytes.Contains(request.Messages, []byte("must-not-read-this-769")) {
			t.Error("outside data escaped")
		}
		if cancelNext.Load() {
			select {
			case waiting <- true:
			default:
			}
			select {
			case <-r.Context().Done():
			case <-time.After(30 * time.Second):
			}
			return
		}
		switch n {
		case 1:
			streamDispatchFixture(w, n, "read", map[string]string{"file_path": at}, 100)
		case 2:
			if !bytes.Contains(request.Messages, []byte("fixture-first")) {
				t.Error("missing read")
			}
			streamDispatchFixture(w, n, "write", map[string]string{"file_path": at, "content": "fixture-second"}, 110)
		case 3:
			streamDispatchFixture(w, n, "read", map[string]string{"file_path": private}, 120)
		default:
			streamDispatchFixture(w, n, "", nil, 130)
		}
	}))
	defer model.Close()
	cfg.BaseURL = model.URL + "/v1"
	turn := func(s *Session, words string, want State) Snapshot {
		t.Helper()
		if err := s.Say(words, ""); err != nil {
			t.Fatal(err)
		}
		ctx, cancel := context.WithTimeout(t.Context(), 90*time.Second)
		defer cancel()
		for {
			now := s.Snapshot()
			if !now.State.Busy() {
				if now.State != want {
					t.Fatalf("state %s/%s, %d requests, %v", now.State, now.Reason, calls.Load(), now.Err)
				}
				return now
			}
			if now.State == Asking {
				t.Fatal("unexpected approval request")
			}
			select {
			case <-s.Changes():
			case <-waiting:
				s.Stop()
			case <-ctx.Done():
				t.Fatalf("turn timeout (%d requests)", calls.Load())
			}
		}
	}
	s := New(cfg)
	defer s.Close()
	now := turn(s, "Read and update the fixture.", Waiting)
	if now.Result != "done" || now.ID == "" || !now.HasVersions || now.Backup == nil || calls.Load() != 4 {
		t.Fatalf("turn %q with %d responses, versions=%t", now.Result, calls.Load(), now.HasVersions)
	}
	data, err := os.ReadFile(at)
	if err != nil || string(data) != "fixture-second" {
		t.Fatalf("write: %q %v", data, err)
	}
	cfg.ID = now.ID
	s.Close()
	resumed := New(cfg)
	defer resumed.Close()
	if n := turn(resumed, "Continue the example.", Waiting); n.Result != "done" || n.ID != cfg.ID {
		t.Fatal("resume lost the previous conversation")
	}
	cancelNext.Store(true)
	turn(resumed, "Wait for cancellation.", Stopped)
	cancelNext.Store(false)
	if n := turn(resumed, "Finish the example.", Waiting); n.Result != "done" {
		t.Fatal("failed after cancellation")
	}
	resumed.Close()
	if resumed.InUse() {
		t.Fatal("stale task process")
	}
}
