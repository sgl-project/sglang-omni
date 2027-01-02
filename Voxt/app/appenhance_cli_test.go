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

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/appctxapi"
	"github.com/sgl-project/sglang-omni/Voxt/internal/helper/proto"
	"github.com/sgl-project/sglang-omni/Voxt/internal/historyapi"
)

func appEnhancementServer(t *testing.T, srv *appctxapi.Server) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "aecli")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { os.RemoveAll(dir) })
	path := filepath.Join(dir, appctxapi.SocketName)
	ln, err := historyapi.Listen(path)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithCancel(context.Background())
	t.Cleanup(cancel)
	go srv.Serve(ctx, ln)
	return path
}

func runAppEnhancement(socket string, args ...string) (code int, stdout, stderr string) {
	var o, e strings.Builder
	code = appEnhancementCLI(args, &o, &e, socket, openAppEnhancementFile)
	return code, o.String(), e.String()
}

func writeRulesFile(t *testing.T, name, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), name)
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

func TestAppEnhancementCLIRules(t *testing.T) {
	current := `{"version":1,"groups":[]}` + "\n"
	var gotData string
	var gotMerge bool
	socket := appEnhancementServer(t, &appctxapi.Server{
		Rules: func(context.Context) ([]byte, error) { return []byte(current), nil },
		SetRules: func(_ context.Context, data []byte, merge bool) (appctxapi.SetResult, error) {
			gotData, gotMerge = string(data), merge
			current = string(data)
			if merge {
				return appctxapi.SetResult{Groups: 2, Added: 1, Updated: 1, Merged: true}, nil
			}
			return appctxapi.SetResult{Groups: 1}, nil
		},
	})

	if code, out, errOut := runAppEnhancement(socket, "rules"); code != exitOK || out != current || errOut != "" {
		t.Fatalf("rules: code %d out %q err %q", code, out, errOut)
	}

	want := `{"version":1,"groups":[{"id":"g-wechat","name":"WeChat","enabled":true,"features":{"transcribe":true,"translate":false,"rewrite":true}}]}`
	file := writeRulesFile(t, "rules.json", want)
	if code, out, errOut := runAppEnhancement(socket, "rules", "set", file); code != exitOK || gotMerge || gotData != want || !strings.Contains(out, "1 group") || errOut != "" {
		t.Fatalf("rules set: code %d merge=%v out %q err %q", code, gotMerge, out, errOut)
	}

	// --merge works both before and after FILE.
	for _, args := range [][]string{{"rules", "set", "--merge", file}, {"rules", "set", file, "--merge"}} {
		gotMerge = false
		code, out, errOut := runAppEnhancement(socket, args...)
		if code != exitOK || !gotMerge || !strings.Contains(out, "1 added, 1 updated") || errOut != "" {
			t.Fatalf("%q: code %d merge=%v out %q err %q", args, code, gotMerge, out, errOut)
		}
	}
}

func TestAppEnhancementCLIUsage(t *testing.T) {
	socket := appEnhancementServer(t, &appctxapi.Server{
		Rules: func(context.Context) ([]byte, error) {
			t.Error("Rules called for a usage error")
			return nil, nil
		},
		SetRules: func(context.Context, []byte, bool) (appctxapi.SetResult, error) {
			t.Error("SetRules called for a usage error")
			return appctxapi.SetResult{}, nil
		},
	})
	file := writeRulesFile(t, "rules.json", `{"version":1,"groups":[]}`)
	for _, args := range [][]string{
		nil,
		{"export"},
		{"rules", "get"},
		{"rules", "--merge"},
		{"rules", "set"},
		{"rules", "set", "--merge"},
		{"rules", "set", "--force", file},
		{"rules", "set", file, file},
	} {
		if code, _, errOut := runAppEnhancement(socket, args...); code != exitUsage || !strings.Contains(errOut, "usage:") {
			t.Errorf("%q: code %d err %q, want usage", args, code, errOut)
		}
	}
}

type appEnhancementCountingReader struct {
	remaining int64
	read      int64
}

func (r *appEnhancementCountingReader) Read(p []byte) (int, error) {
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

func (r *appEnhancementCountingReader) Close() error { return nil }

type appEnhancementErrorWriter struct{}

func (appEnhancementErrorWriter) Write([]byte) (int, error) {
	return 0, errors.New("output stopped")
}

func TestAppEnhancementCLIFailures(t *testing.T) {
	file := writeRulesFile(t, "rules.json", `{"version":1,"groups":[]}`)
	none := filepath.Join(t.TempDir(), "none.sock")
	for _, args := range [][]string{{"rules"}, {"rules", "set", file}, {"rules", "set", "--merge", file}} {
		if code, _, errOut := runAppEnhancement(none, args...); code != exitUnavailable || !strings.Contains(errOut, "not running") {
			t.Errorf("%q without app: code %d err %q", args, code, errOut)
		}
	}
	if code, _, errOut := runAppEnhancement("unused", "rules", "set", filepath.Join(t.TempDir(), "missing.json")); code != exitUnreadable || !strings.Contains(errOut, "Cannot read") {
		t.Errorf("missing file: code %d err %q", code, errOut)
	}

	reader := &appEnhancementCountingReader{remaining: 2 * appctxapi.MaxBytes}
	var stdout, stderr strings.Builder
	code := appEnhancementCLI([]string{"rules", "set", "big.json"}, &stdout, &stderr, "unused", func(string) (io.ReadCloser, error) {
		return reader, nil
	})
	if code != exitInterrupted || !strings.Contains(stderr.String(), "larger than 1 MB") {
		t.Fatalf("oversize: code %d stderr %q", code, stderr.String())
	}
	if reader.read != int64(appctxapi.MaxBytes+1) {
		t.Fatalf("read %d bytes, want oversize sentinel %d", reader.read, appctxapi.MaxBytes+1)
	}

	socket := appEnhancementServer(t, &appctxapi.Server{
		Rules: func(context.Context) ([]byte, error) { return []byte(`{"version":1,"groups":[]}` + "\n"), nil },
		SetRules: func(context.Context, []byte, bool) (appctxapi.SetResult, error) {
			return appctxapi.SetResult{}, errors.New("App enhancement is being edited in Voxt")
		},
	})
	if code, _, errOut := runAppEnhancement(socket, "rules", "set", file); code != exitInterrupted || !strings.Contains(errOut, "being edited") {
		t.Errorf("app error: code %d err %q", code, errOut)
	}
	stderr.Reset()
	code = appEnhancementCLI([]string{"rules"}, appEnhancementErrorWriter{}, &stderr, socket, openAppEnhancementFile)
	if code != exitInterrupted || !strings.Contains(stderr.String(), "output stopped") {
		t.Errorf("stdout error: code %d err %q", code, stderr.String())
	}
}

// `Voxt app-enhancement rules` reads, replaces, and merges App enhancement
// rules in the running app: the store, the sessions' ruleBook, and an open
// App enhancement page update immediately without a restart.
func TestCommandUpdatesAppEnhancementRules(t *testing.T) {
	a, _, tt := aeTester(t)
	socket := appEnhancementServer(t, &appctxapi.Server{
		Rules:    a.rulesForCommand,
		SetRules: a.setRulesForCommand,
	})

	// Initial read returns an empty valid document.
	code, out, errOut := runAppEnhancement(socket, "rules")
	if code != exitOK || errOut != "" {
		t.Fatalf("initial rules: code %d err %q", code, errOut)
	}
	var initial appctx.Rules
	if err := json.Unmarshal([]byte(out), &initial); err != nil || initial.Version != appctx.Version || len(initial.Groups) != 0 {
		t.Fatalf("initial JSON %q: %+v %v", out, initial, err)
	}

	// Replace with two groups.
	replacedJSON := `{
  "version": 1,
  "groups": [
    {
      "id": "g-wechat",
      "name": "WeChat",
      "enabled": true,
      "prompt": "SecretPromptWeChat: keep it casual.",
      "apps": [{"bundleId": "com.tencent.xinWeChat", "name": "WeChat"}],
      "autoKey": "return",
      "features": {"transcribe": true, "translate": false, "rewrite": true}
    },
    {
      "id": "g-code",
      "name": "Code",
      "enabled": true,
      "prompt": "Keep identifiers exact.",
      "urls": ["github.com"],
      "features": {"transcribe": true, "translate": false, "rewrite": true}
    }
  ]
}`
	replaceFile := writeRulesFile(t, "replace.json", replacedJSON)
	if code, out, errOut := runAppEnhancement(socket, "rules", "set", replaceFile); code != exitOK || !strings.Contains(out, "2 groups") || errOut != "" {
		t.Fatalf("replace: code %d out %q err %q", code, out, errOut)
	}
	frames(tt)

	// Next dictation sees the updated rules immediately via sceneConfig / ruleBook.
	rules, enabled := a.sceneConfig().Rules()
	if !enabled || len(rules.Groups) != 2 {
		t.Fatalf("sceneConfig rules: enabled=%v len=%d", enabled, len(rules.Groups))
	}
	match := appctx.Resolve(rules, appctx.Context{App: proto.App{BundleID: "com.tencent.xinWeChat", Name: "WeChat"}}, appctx.Transcribe)
	if !match.Matched() || match.GroupID() != "g-wechat" || match.Group.AutoKey != "Return" || match.Group.Prompt != "SecretPromptWeChat: keep it casual." {
		t.Fatalf("resolved match after replace: %+v", match)
	}

	// Persisted in SQLite immediately.
	if stored := storedRules(t, a); len(stored.Groups) != 2 || stored.Groups[0].ID != "g-wechat" || stored.Groups[0].AutoKey != "Return" {
		t.Fatalf("stored after replace: %+v", stored)
	}

	// Open App enhancement page shows the new group immediately.
	if detail := a.appEnhancementModel().Detail; detail == nil || detail.Name != "WeChat" || detail.Prompt != "SecretPromptWeChat: keep it casual." || !has(tt, "WeChat") {
		t.Errorf("open page after replace: detail=%+v", detail)
	}

	// Merge: update g-wechat in place and add g-safari, keeping g-code untouched.
	mergeJSON := `{
  "version": 1,
  "groups": [
    {
      "id": "g-wechat",
      "name": "WeChat Chat",
      "enabled": true,
      "prompt": "SecretPromptUpdated: short replies.",
      "apps": [{"bundleId": "com.tencent.xinWeChat", "name": "WeChat"}],
      "autoKey": "Command+Return",
      "features": {"transcribe": true, "translate": false, "rewrite": true}
    },
    {
      "id": "g-safari",
      "name": "Safari Slack",
      "enabled": true,
      "prompt": "Slack in Safari.",
      "urls": ["app.slack.com"],
      "features": {"transcribe": true, "translate": false, "rewrite": true}
    }
  ]
}`
	mergeFile := writeRulesFile(t, "merge.json", mergeJSON)
	if code, out, errOut := runAppEnhancement(socket, "rules", "set", "--merge", mergeFile); code != exitOK || !strings.Contains(out, "1 added, 1 updated") || errOut != "" {
		t.Fatalf("merge: code %d out %q err %q", code, out, errOut)
	}
	frames(tt)

	// Verify order (g-wechat updated in place, g-code kept, g-safari appended) in memory, store, and CLI read.
	stored := storedRules(t, a)
	if len(stored.Groups) != 3 || stored.Groups[0].ID != "g-wechat" || stored.Groups[1].ID != "g-code" || stored.Groups[2].ID != "g-safari" {
		t.Fatalf("stored after merge: %+v", stored.Groups)
	}
	if stored.Groups[0].Prompt != "SecretPromptUpdated: short replies." || stored.Groups[0].AutoKey != "Command+Return" {
		t.Errorf("updated g-wechat: %+v", stored.Groups[0])
	}
	rules, _ = a.sceneConfig().Rules()
	safariMatch := appctx.Resolve(rules, appctx.Context{
		App:     proto.App{BundleID: "com.apple.Safari", Name: "Safari"},
		Browser: true,
		URL:     "https://app.slack.com/client/T123",
	}, appctx.Transcribe)
	if !safariMatch.Matched() || safariMatch.GroupID() != "g-safari" {
		t.Fatalf("safari match after merge: %+v", safariMatch)
	}
	if detail := a.appEnhancementModel().Detail; detail == nil || detail.Name != "WeChat Chat" || detail.Prompt != "SecretPromptUpdated: short replies." || !has(tt, "WeChat Chat") {
		t.Errorf("open page after merge: detail=%+v", detail)
	}

	// Read back from CLI matches stored rules.
	code, out, errOut = runAppEnhancement(socket, "rules")
	if code != exitOK || errOut != "" {
		t.Fatalf("read back: code %d err %q", code, errOut)
	}
	parsed, err := appctx.ParseStrict([]byte(out))
	if err != nil || len(parsed.Groups) != 3 || parsed.Groups[2].ID != "g-safari" {
		t.Fatalf("read back parsed: %+v %v", parsed, err)
	}

	// Logs never contain user prompts, group names, URLs, or bundle IDs.
	entries := a.logs.Tail(20, appEnhanceSource)
	if len(entries) < 2 {
		t.Fatalf("expected app-enhancement log entries, got %d", len(entries))
	}
	for _, entry := range entries {
		for _, secret := range []string{"SecretPrompt", "WeChat", "Slack", "xinWeChat", "app.slack.com", "github.com"} {
			if strings.Contains(entry.Message, secret) {
				t.Errorf("log leaked %q: %q", secret, entry.Message)
			}
		}
	}

	// Clearing all groups with an explicit empty array updates memory, store, and page.
	clearFile := writeRulesFile(t, "clear.json", `{"version":1,"groups":[]}`)
	if code, out, errOut := runAppEnhancement(socket, "rules", "set", clearFile); code != exitOK || !strings.Contains(out, "0 groups") || errOut != "" {
		t.Fatalf("clear: code %d out %q err %q", code, out, errOut)
	}
	frames(tt)
	if len(a.aeRules.Groups) != 0 || len(a.aeBook.get().Groups) != 0 || len(storedRules(t, a).Groups) != 0 {
		t.Errorf("clear left groups behind: page=%d book=%d store=%d", len(a.aeRules.Groups), len(a.aeBook.get().Groups), len(storedRules(t, a).Groups))
	}
}

// An unsaved edit or open draft in the App enhancement page wins: the command
// is refused and nothing changes. Invalid JSON or non-UTF-8 bytes are refused too.
func TestCommandLeavesAppEnhancementEditAlone(t *testing.T) {
	a, _, tt := aeTester(t)
	ctx := context.Background()
	savedJSON := []byte(`{"version":1,"groups":[{"id":"g-chat","name":"Saved","enabled":true,"prompt":"Saved prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
	if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
		t.Fatal(err)
	}
	frames(tt)

	incoming := []byte(`{"version":1,"groups":[{"id":"g-cmd","name":"FromCLI","enabled":true,"prompt":"CLI prompt","features":{"transcribe":true,"translate":false,"rewrite":true}}]}`)
	checkRefused := func(label string, setup func(), cleanup func()) {
		t.Helper()
		setup()
		defer cleanup()
		if _, err := a.setRulesForCommand(ctx, incoming, false); err == nil || !strings.Contains(err.Error(), "being edited") {
			t.Fatalf("%s: err = %v, want being edited refusal", label, err)
		}
		if len(a.aeRules.Groups) != 1 || a.aeRules.Groups[0].ID != "g-chat" {
			t.Errorf("%s: aeRules changed to %+v", label, a.aeRules.Groups)
		}
		if got := a.aeBook.get(); len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" {
			t.Errorf("%s: aeBook changed to %+v", label, got.Groups)
		}
		if stored := storedRules(t, a); len(stored.Groups) != 1 || stored.Groups[0].ID != "g-chat" {
			t.Errorf("%s: store changed to %+v", label, stored.Groups)
		}
	}

	checkRefused("rule editor sheet open", func() { a.aeUI.editing = true; frames(tt) }, func() { a.aeUI.editing = false; frames(tt) })
	checkRefused("instruction text sheet open", func() { a.aeUI.instruction.open = true }, func() { a.aeUI.instruction.open = false })
	checkRefused("delete dialog open", func() { a.aeUI.delAsk = true }, func() { a.aeUI.delAsk = false })

	// Canceling an open sheet edit (even after typing into local fields) does not
	// block subsequent CLI updates.
	a.aeUI.editing = true
	frames(tt)
	a.aeUI.name = "Canceled edit"
	a.aeUI.urlIn = "canceled.example.com"
	a.aeUI.keyCustom = true
	a.aeUI.editing = false
	frames(tt)
	if a.appEnhancementEditing() {
		t.Error("canceled rule sheet edit should not block CLI updates")
	}

	// Starting a brand-new rule draft blocks CLI updates even when no rules exist yet.
	emptyJSON := []byte(`{"version":1,"groups":[]}`)
	if _, err := a.setRulesForCommand(ctx, emptyJSON, false); err != nil {
		t.Fatal(err)
	}
	a.addAppEnhancementGroup()
	if _, err := a.setRulesForCommand(ctx, incoming, false); err == nil || !strings.Contains(err.Error(), "being edited") {
		t.Fatalf("new rule sheet when empty: err = %v, want being edited refusal", err)
	}
	a.aeUI.editing = false
	frames(tt)
	if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil {
		t.Fatalf("restore savedJSON after canceling new rule sheet: %v", err)
	}
	frames(tt)

	// Unreadable startup document refuses reads and merges, while replace recovers it.
	a.aeErr = "corrupt json"
	if _, err := a.rulesForCommand(ctx); err == nil || !strings.Contains(err.Error(), "corrupt json") {
		t.Errorf("rulesForCommand with aeErr: %v", err)
	}
	if _, err := a.setRulesForCommand(ctx, incoming, true); err == nil || !strings.Contains(err.Error(), "cannot merge") {
		t.Errorf("merge with aeErr: %v", err)
	}
	if _, err := a.setRulesForCommand(ctx, savedJSON, false); err != nil || a.aeErr != "" {
		t.Errorf("replace recovery with aeErr: err=%v aeErr=%q", err, a.aeErr)
	}

	// Partial group JSON is refused on --merge so missing enabled/features cannot
	// silently disable an existing group or wipe its fields.
	for _, partial := range [][]byte{
		[]byte(`{"version":1,"groups":[{"id":"g-chat","prompt":"Partial patch"}]}`),
		[]byte(`{"version":1,"groups":[{"id":"g-chat","enabled":true,"prompt":"Missing features"}]}`),
		[]byte(`{"version":1,"groups":[{"id":"g-chat","enabled":null,"features":{"transcribe":true}}]}`),
		[]byte(`{"version":1,"groups":[{"id":"g-chat","enabled":true,"features":null}]}`),
	} {
		if _, err := a.setRulesForCommand(ctx, partial, true); err == nil {
			t.Errorf("partial merge %q was accepted", partial)
		}
		for label, got := range map[string]appctx.Rules{"page": a.aeRules, "book": a.aeBook.get(), "store": storedRules(t, a)} {
			if len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" || !got.Groups[0].Enabled || got.Groups[0].Name != "Saved" || got.Groups[0].Prompt != "Saved prompt" || !got.Groups[0].Features.Transcribe || !got.Groups[0].Features.Rewrite {
				t.Errorf("%s changed after partial merge %q: %+v", label, partial, got.Groups)
			}
		}
	}

	// Invalid inputs are refused without changing existing rules.
	for _, bad := range [][]byte{
		[]byte("bad \xff bytes"),
		[]byte("{"),
		[]byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"urls":["not a site"]}]}`),
		[]byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"autoKey":"Mouse4"}]}`),
		[]byte(`{"version":1,"groups":[{"id":"g-1","enabled":true,"features":{},"unknownField":1}]}`),
	} {
		if _, err := a.setRulesForCommand(ctx, bad, false); err == nil {
			t.Errorf("invalid input %q was accepted", bad)
		}
		if stored := storedRules(t, a); len(stored.Groups) != 1 || stored.Groups[0].ID != "g-chat" {
			t.Errorf("store changed after invalid input %q: %+v", bad, stored.Groups)
		}
	}

	// A store write failure leaves in-memory rules and ruleBook unchanged.
	a.lib.close()
	if _, err := a.setRulesForCommand(ctx, incoming, false); err == nil {
		t.Fatal("closed store accepted a write")
	}
	if len(a.aeRules.Groups) != 1 || a.aeRules.Groups[0].ID != "g-chat" {
		t.Errorf("aeRules changed after store error: %+v", a.aeRules.Groups)
	}
	if got := a.aeBook.get(); len(got.Groups) != 1 || got.Groups[0].ID != "g-chat" {
		t.Errorf("aeBook changed after store error: %+v", got.Groups)
	}
}
