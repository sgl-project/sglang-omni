package harness

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness/fakedsh"
	"github.com/sgl-project/sglang-omni/Voxt/internal/taskcommand"
)

func TestMain(m *testing.M) {
	if os.Getenv(fakedsh.Env) != "" {
		fakedsh.Run()
		return
	}
	// The plugin starts a Windows task's commands through the running
	// program, which is this one here (internal/taskcommand).
	if len(os.Args) > 1 && os.Args[1] == taskcommand.Arg {
		os.Exit(taskcommand.Run(os.Args[2:]))
	}
	os.Exit(m.Run())
}

// fake is a Session with a stand-in for dsh.
func fake(t *testing.T, change ...func(*Config)) *Session {
	cfg := Config{Command: []string{os.Args[0]}, Home: t.TempDir(), Dir: t.TempDir(), Env: []string{fakedsh.Env + "=1"}}
	for _, one := range change {
		one(&cfg)
	}
	s := New(cfg)
	t.Cleanup(s.Close)
	return s
}

func until(t *testing.T, s *Session, what string, ok func(Snapshot) bool) Snapshot {
	t.Helper()
	for late := time.After(20 * time.Second); ; {
		now := s.Snapshot()
		if ok(now) {
			return now
		}
		select {
		case <-s.Changes():
		case <-late:
			t.Fatalf("never %s: %+v", what, now)
		}
	}
}

func rested(now Snapshot) bool { return !now.State.Busy() }

func say(t *testing.T, s *Session, words string) {
	t.Helper()
	if err := s.Say(words, ""); err != nil {
		t.Fatal(err)
	}
}

func working(now Snapshot) bool { return len(now.Steps) > 0 }

func TestWordsStartATurn(t *testing.T) {
	s := fake(t)
	if err := s.Say("recall", "the chat"); err != nil {
		t.Fatal(err)
	}
	now := until(t, s, "at rest", rested)
	if now.State != Waiting || now.ID == "" || now.Tokens != 10 || now.Ended.IsZero() {
		t.Errorf("%+v", now)
	}
	if !strings.HasPrefix(now.Result, "the chat\n\nrecall\n\nYou run a task for a user of Voxt") || !strings.Contains(now.Result, ".trash/") {
		t.Errorf("dsh was given %q", now.Result)
	}
	if len(now.Result) > 2400 {
		t.Errorf("unexpected prompt overhead: %d bytes", len(now.Result))
	}
	for _, guidance := range []string{"Never send mail on a draft request", "Never request, enter or repeat a password", "If something is declined, never try it another way", "Report only what you verified", "Unless the user named exactly what to delete, ask first"} {
		if strings.Count(now.Result, guidance) != 1 {
			t.Errorf("expected one copy of %q in the turn instructions", guidance)
		}
	}
	// The next words go on in the same conversation, with a clean Snapshot.
	say(t, s, "hello")
	next := until(t, s, "at rest", rested)
	if next.ID != now.ID || next.Result != "did: hello" || len(next.Said) != 1 || len(next.Words) != 1 {
		t.Errorf("%+v", next)
	}
}

func TestFollowUpLostAcknowledgement(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	until(t, s, "started", working)
	say(t, s, "lose acknowledgement")
	now := until(t, s, "at rest", rested)
	if now.State != Failed || now.Reason != ReasonFollowUp || len(now.Words) != 2 || now.Result != "" {
		t.Fatalf("unexpected retry or lost follow-up: %+v", now)
	}
}

func TestWordsGoIntoTheTurn(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	say(t, s, "in English") // before the turn has started
	now := until(t, s, "at rest", rested)
	if now.State != Waiting || now.Result != "did: in English" || len(now.Words) != 2 || len(now.Steps) != 2 {
		t.Errorf("%+v", now)
	}
	if len(now.Said) != 3 || now.Said[0].Reply || !now.Said[1].Reply || now.Said[2].Reply {
		t.Errorf("said %+v", now.Said)
	}
}

func TestQuestion(t *testing.T) {
	answer := func(words string) func(*Session, Ask) error {
		return func(s *Session, a Ask) error { return s.Answer(a.ID, map[string]string{"city": words}) }
	}
	for name, one := range map[string]struct {
		do   func(*Session, Ask) error
		want string
	}{
		"an option":      {answer("Rome"), "you chose: Rome"},
		"own words":      {answer("by the sea"), "you wrote: by the sea"},
		"set aside":      {func(s *Session, a Ask) error { return s.Answer(a.ID, nil) }, "you skipped it"},
		"words any time": {func(s *Session, a Ask) error { return s.Say("Oslo", "") }, "you said: Oslo"},
	} {
		t.Run(name, func(t *testing.T) {
			s := fake(t)
			say(t, s, "ask")
			now := until(t, s, "asking", func(now Snapshot) bool { return now.State == Asking })
			if q := now.Asks[0].Questions[0]; q.Text != "Which city?" || q.Options[1] != (Option{"Rome", "warmer"}) {
				t.Errorf("asked %+v", q)
			}
			if err := s.Allow(now.Asks[0].ID, true); err != ErrNoAsk {
				t.Fatal("an approval consumed a question")
			}
			if err := one.do(s, now.Asks[0]); err != nil {
				t.Fatal(err)
			}
			if now := until(t, s, "at rest", rested); now.Result != one.want || len(now.Asks) != 0 {
				t.Errorf("%+v", now)
			}
			if err := s.Answer(now.Asks[0].ID, nil); !errors.Is(err, ErrNoAsk) {
				t.Errorf("a second answer: %v", err)
			}
		})
	}
}

func TestPermission(t *testing.T) {
	for yes, want := range map[bool]string{true: "allowed-once", false: "rejected"} {
		s := fake(t, func(cfg *Config) { cfg.Approve = true })
		say(t, s, "permit")
		now := until(t, s, "asking", func(now Snapshot) bool { return now.State == Asking })
		if now.Asks[0].Step.Detail != "make it" {
			t.Errorf("asks for %+v", now.Asks[0])
		}
		if err := s.Answer(now.Asks[0].ID, map[string]string{"answer": "yes"}); err != ErrNoAsk {
			t.Fatal("a spoken answer consumed a permission request")
		}
		if err := s.Allow(now.Asks[0].ID, yes); err != nil {
			t.Fatal(err)
		}
		if now := until(t, s, "at rest", rested); now.Result != want {
			t.Errorf("allow %v: %q", yes, now.Result)
		}
	}
}

func TestStop(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	id := until(t, s, "working", working).ID
	s.Stop()
	if err := s.Say("more", ""); !errors.Is(err, ErrStopping) {
		t.Errorf("words during the stop: %v", err)
	}
	now := until(t, s, "stopped", rested)
	if now.State != Stopped || now.Result != "" || !now.Steps[0].Failed {
		t.Errorf("%+v", now)
	}
	say(t, s, "go on")
	if now := until(t, s, "at rest", rested); now.ID != id || now.Result != "did: go on" {
		t.Errorf("after the stop: %+v", now)
	}
	s.Stop() // nothing to stop
	if now := s.Snapshot(); now.State != Waiting {
		t.Errorf("a stop at rest: %s", now.State)
	}
}

func TestStopDoesNotAskForAnotherTurn(t *testing.T) {
	for _, words := range []string{"work", "ask", "permit"} {
		t.Run(words, func(t *testing.T) {
			s := fake(t)
			say(t, s, words)
			before := until(t, s, "under way", func(now Snapshot) bool {
				if words == "work" {
					return working(now)
				}
				return len(now.Asks) != 0
			})
			s.Stop()
			now := until(t, s, "stopped", rested)
			if now.State != Stopped || len(now.Asks) != 0 || now.Result != "" || now.Tokens != before.Tokens {
				t.Fatalf("after stop: %+v", now)
			}
			say(t, s, "recall")
			after := until(t, s, "at rest", rested)
			if after.ID != before.ID || strings.Count(after.Result, "\n=\n") != 1 || !strings.Contains(after.Result, "\n=\n"+afterStop+"\n\nrecall\n") {
				t.Errorf("expected only the original request and recall, got %q", after.Result)
			}
		})
	}
}

func TestStopReminderOnlyOnNextRequest(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	until(t, s, "working", working)
	s.Stop()
	until(t, s, "stopped", rested)
	if err := s.Say("recall", "chat history"); err != nil {
		t.Fatal(err)
	}
	first := until(t, s, "first request", rested)
	if !strings.Contains(first.Result, afterStop+"\n\nchat history\n\nrecall\n") || !slices.Equal(first.Words, []string{"recall"}) {
		t.Fatalf("wrong context or visible words: %+v", first)
	}
	say(t, s, "recall")
	if next := until(t, s, "next request", rested); strings.Count(next.Result, afterStop) != 1 {
		t.Error("the stop reminder should appear only once in the conversation")
	}
}

func TestStopIgnoresLateQuestion(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	until(t, s, "working", working)
	s.Stop()
	until(t, s, "stopped", rested)
	s.wait(func() { s.ask(Ask{Questions: []Question{{Text: "Which city?"}}}, asked{}) })
	if now := s.Snapshot(); now.State != Stopped || len(now.Asks) != 0 {
		t.Fatalf("late question reopened a stopped task: %+v", now)
	}
}

// A dsh that hangs is killed, with what it started, and the conversation
// goes on with the next words.
func TestStopOfADshThatHangs(t *testing.T) {
	s := fake(t)
	say(t, s, "serve")
	was := until(t, s, "at rest", rested)
	p := s.p
	if !p.left() {
		t.Fatal("nothing is served")
	}
	say(t, s, "work")
	until(t, s, "working", working)
	pause(t, p.cmd.Process.Pid)
	stopsInTime(t, s)
	if running(p.cmd.Process.Pid) || !s.InUse() {
		t.Error("expected only the earlier service to survive the hung runtime")
	}
	say(t, s, "hello")
	if now := until(t, s, "at rest", rested); now.State != Waiting || now.ID != was.ID || now.Result != "did: hello" {
		t.Errorf("%+v", now)
	}
}

// A request that dsh does not take can be stopped like any other, and
// one that failed is not done later, unseen.
func TestRequestThatIsNotTaken(t *testing.T) {
	for _, stop := range []bool{true, false} {
		s := fake(t)
		say(t, s, "serve")
		was, p := until(t, s, "at rest", rested), s.p
		pause(t, p.cmd.Process.Pid)
		if stop {
			say(t, s, "work")
			for asked := 0; asked == 0; runtime.Gosched() {
				p.conn.mu.Lock()
				asked = len(p.pending)
				p.conn.mu.Unlock()
			}
			stopsInTime(t, s)
		} else {
			s.startWait = 300 * time.Millisecond
			say(t, s, "work")
			if now := until(t, s, "at rest", rested); now.State != Failed || now.ID != was.ID {
				t.Errorf("%+v", now)
			}
			s.wait(func() { s.startWait = startWait })
		}
		if running(p.cmd.Process.Pid) || p.left() != stop {
			t.Errorf("stop %v: wrong surviving process set", stop)
			resume(t, p.cmd.Process.Pid)
		}
		say(t, s, "recall")
		if now := until(t, s, "at rest", rested); now.State != Waiting || now.ID != was.ID || strings.Contains(now.Result, "work\n") {
			t.Errorf("stop %v: %+v", stop, now)
		}
	}
}

func TestStopDuringVerification(t *testing.T) {
	verifying := make(chan struct{})
	s := fake(t, func(cfg *Config) {
		cfg.Verify = func(ctx context.Context, _ string) error {
			close(verifying)
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(3 * time.Second):
				return errors.New("still verifying")
			}
		}
	})
	say(t, s, "work")
	select {
	case <-verifying:
	case <-time.After(3 * time.Second):
		t.Fatal("verification did not start")
	}
	start := time.Now()
	stopsInTime(t, s)
	if time.Since(start) > 2*time.Second || s.Snapshot().ID != "" {
		t.Fatal("verification was not cancelled")
	}
}

func TestStopOfADshThatDoesNotStart(t *testing.T) {
	s := fake(t, func(c *Config) { c.Command = []string{"/bin/sh", "-c", "sleep 60"} })
	say(t, s, "work")
	stopsInTime(t, s)
}

func stopsInTime(t *testing.T, s *Session) {
	t.Helper()
	asked := time.Now()
	s.Stop()
	now := until(t, s, "at rest", rested)
	if took := time.Since(asked); now.State != Stopped || took > 3*stopWait { // a busy computer adds seconds
		t.Errorf("%s after %s", now.State, took)
	}
}

func TestBackgroundIsWork(t *testing.T) {
	s := fake(t)
	say(t, s, "background")
	now := until(t, s, "waiting for its command", func(now Snapshot) bool { return now.Background == 1 })
	if now.State != Working || now.Said[0].Text != "it builds" {
		t.Errorf("%+v", now)
	}
	if now = until(t, s, "at rest", rested); now.Result != "did: the build ended" || now.Background != 0 {
		t.Errorf("%+v", now)
	}
}

func TestStopBackgroundCommand(t *testing.T) {
	s := fake(t)
	say(t, s, "background hold")
	until(t, s, "command running", func(now Snapshot) bool { return now.Background == 1 })
	s.Stop()
	now := until(t, s, "stopped", rested)
	if now.State != Stopped || now.Background != 0 {
		t.Fatalf("%+v", now)
	}
	s.wait(func() {
		if s.p == nil {
			t.Error("lost the session after Stop")
			return
		}
		got, err := s.p.plugin(time.Second, "status", now.ID, "")
		if err != nil || !got.OK || len(got.Jobs) != 0 {
			t.Errorf("after Stop: %+v, %v", got, err)
		}
	})
}

func TestGoesOnAfterAnAnswer(t *testing.T) {
	for words, want := range map[string]string{"how far?": "the rest is done", "wait a moment": "", "add a title": "half way"} {
		s := fake(t)
		say(t, s, "work")
		until(t, s, "working", working)
		say(t, s, words)
		now := until(t, s, "at rest", rested)
		// An acknowledgement after a pause must leave progress visible
		// without turning it into a completed answer.
		if words == "add a title" && len(now.Said) != 2 {
			t.Errorf("%s: %+v", words, now.Said)
		}
		if now.Result != want || (want == "" && (len(now.Said) == 0 || now.Said[len(now.Said)-1].Text != "half way")) {
			t.Errorf("%s: %+v", words, now)
		}
	}
}

func TestFailure(t *testing.T) {
	for words, want := range map[string]Reason{"fail 401": ReasonKey, "fail 402": ReasonBalance, "fail 503": ReasonBusy, "fail 0": "", "die": ""} {
		s := fake(t)
		say(t, s, "serve")
		until(t, s, "at rest", rested)
		p := s.p
		say(t, s, words)
		now := until(t, s, "at rest", rested)
		if now.State != Failed || now.Reason != want || now.Err == nil {
			t.Errorf("%s: %+v", words, now)
		}
		if words == "die" && p.left() {
			t.Error("what it started still runs")
		}
		if words == "die" && !strings.Contains(now.Err.Error(), "out of memory") {
			t.Errorf("the reason is lost: %v", now.Err)
		}
		say(t, s, "again")
		if again := until(t, s, "at rest", rested); again.State != Waiting || again.ID != now.ID {
			t.Errorf("after %s: %+v", words, again)
		}
	}
	s := fake(t, func(cfg *Config) { cfg.Command = []string{"/nowhere/dsh"} })
	say(t, s, "hello")
	if now := until(t, s, "at rest", rested); now.Reason != ReasonInstall {
		t.Errorf("%+v", now)
	}
}

// A wrong key can come back as something else: the account tells.
func TestFailureAtTheGateway(t *testing.T) {
	for _, one := range []struct {
		words, answer string
		want          Reason
	}{
		{"fail 550", "401", ReasonKey}, {"fail 400", "401", ReasonKey}, {"fail 550", `{"is_available":false}`, ReasonBalance},
		{"fail 550", `{"is_available":true}`, ReasonBusy}, {"fail 400", "500", ""},
	} {
		far := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Header.Get("Authorization") != "Bearer sk-x" {
				t.Errorf("asked with %q", r.Header.Get("Authorization"))
			}
			if status, err := strconv.Atoi(one.answer); err == nil {
				w.WriteHeader(status)
				return
			}
			_, _ = io.WriteString(w, one.answer)
		}))
		was := balanceURL
		balanceURL = far.URL
		s := fake(t, func(cfg *Config) { cfg.Env = append(cfg.Env, "DEEPSEEK_API_KEY=sk-x") })
		say(t, s, one.words)
		if now := until(t, s, "at rest", rested); now.State != Failed || now.Reason != one.want {
			t.Errorf("%+v: %+v", one, now)
		}
		balanceURL = was
		far.Close()
	}
}

// Neither an RPC error nor a crash may detach a follow-up from its history.
func TestConversationThatDoesNotOpen(t *testing.T) {
	for _, id := range []string{"gone", "stuck"} {
		s := fake(t, func(cfg *Config) { cfg.ID = id })
		for range 2 {
			say(t, s, "continue")
			if now := until(t, s, "at rest", rested); now.State != Failed || now.ID != id {
				t.Fatalf("%s: %+v", id, now)
			}
		}
	}
}

// dsh stores a conversation with its first request: one that it never took
// has nothing to resume, here or in the app's retry (a new Session).
func TestRetryBeforeDshHasTheConversation(t *testing.T) {
	for _, why := range []string{"died", "not prepared", "not taken"} {
		s := fake(t)
		s.Start()
		s.wait(func() {})
		p := s.p
		if p == nil || s.Snapshot().ID != "" {
			t.Fatalf("warm: %+v", s.Snapshot())
		}
		switch why {
		case "died":
			_ = p.cmd.Process.Kill()
			<-p.exited
		case "not prepared":
			file := filepath.Join(s.cfg.Dir, "file")
			if err := errors.Join(os.WriteFile(file, nil, 0o600), s.SayWithBackup("hello", "", file, "")); err != nil {
				t.Fatal(err)
			}
		case "not taken":
			pause(t, p.cmd.Process.Pid)
			s.startWait = 300 * time.Millisecond
			say(t, s, "hello")
		}
		if why != "died" {
			now := until(t, s, "at rest", rested)
			if now.State != Failed || now.ID != "" || slices.Contains(now.Agents, p.id) != (why == "not taken") {
				t.Fatalf("%s: %+v", why, now)
			}
			s.Close()
			cfg := s.cfg
			cfg.ID = now.ID
			s = New(cfg)
			t.Cleanup(s.Close)
		}
		say(t, s, "hello")
		now := until(t, s, "at rest", rested)
		if now.State != Waiting || now.ID == "" || now.Result != "did: hello" {
			t.Fatalf("%s: %+v", why, now)
		}
		s.Close() // from here on it is resumed
		say(t, s, "again")
		if next := until(t, s, "at rest", rested); next.State != Waiting || next.ID != now.ID {
			t.Errorf("%s: %+v", why, next)
		}
	}
}

func TestWordsAsDshComesToRest(t *testing.T) {
	s := fake(t)
	say(t, s, "hello")
	until(t, s, "done", func(now Snapshot) bool { return len(now.Said) > 0 })
	for ended := false; !ended; { // the turn ends after its last words
		s.wait(func() {
			if ended = !s.turn; ended {
				say(t, s, "one more")
				s.atRest() // before the words' turn comes
			}
		})
	}
	if now := until(t, s, "at rest", rested); len(now.Said) < 2 || !now.Said[1].Reply || !strings.Contains(now.Said[1].Text, "one more") {
		t.Errorf("%+v", now)
	}
}

func TestCloseKeepsTheConversation(t *testing.T) {
	changed := errors.New("runtime changed")
	s := fake(t, func(cfg *Config) {
		starts := 0
		cfg.Verify = func(_ context.Context, program string) error {
			starts++
			if program != os.Args[0] || starts > 2 {
				return changed
			}
			return nil
		}
	})
	say(t, s, "work")
	id := until(t, s, "working", working).ID
	s.Close()
	if now := s.Snapshot(); now.State != Stopped || now.ID != id {
		t.Errorf("%+v", now)
	}
	say(t, s, "go on")
	if now := until(t, s, "at rest", rested); now.ID != id || now.Result != "did: go on" {
		t.Errorf("%+v", now)
	}
	s.Close()
	say(t, s, "another turn")
	if now := until(t, s, "at rest", rested); now.State != Failed || now.Err != changed || now.ID != id {
		t.Errorf("unverified restart: %+v", now)
	}
}

func TestSubagentsAreKnown(t *testing.T) {
	s := fake(t)
	for _, words := range []string{"delegate a", "delegate b", "delegate a", "hello"} {
		say(t, s, words)
		until(t, s, "at rest", rested)
		s.Close()
	}
	if got := s.Snapshot().Agents; !slices.Equal(got, []string{"a", "b"}) {
		t.Errorf("%q", got)
	}
}

func TestBareEnvironment(t *testing.T) {
	t.Setenv("SSH_AUTH_SOCK", "/agent")
	t.Setenv("https_proxy", "http://proxy")
	for _, bare := range []bool{false, true} {
		env := environ(Config{Bare: bare, Env: []string{"MINE=1"}})
		if slices.Contains(env, "SSH_AUTH_SOCK=/agent") == bare || !slices.Contains(env, "https_proxy=http://proxy") || !slices.Contains(env, "MINE=1") {
			t.Errorf("bare %v: wrong environment", bare)
		}
	}
}

func TestLongLineOnStderr(t *testing.T) {
	s := fake(t)
	say(t, s, "chatter")
	if now := until(t, s, "at rest", rested); now.Result != "it is said" {
		t.Errorf("%+v", now)
	}
}

func TestPluginThatAnswersNoMore(t *testing.T) {
	s := fake(t)
	say(t, s, "deafen")
	if now := until(t, s, "at rest", rested); now.State != Failed || now.Err == nil || len(now.Said) != 1 {
		t.Errorf("%+v", now)
	}
	say(t, s, "hello")
	if now := until(t, s, "at rest", rested); now.State != Waiting || now.Result != "did: hello" {
		t.Errorf("%+v", now)
	}
}

func TestStopWhileTurnIsSettling(t *testing.T) {
	s := fake(t)
	say(t, s, "serve")
	until(t, s, "service", func(now Snapshot) bool { return len(now.Said) > 0 })
	for deadline := time.Now().Add(time.Second); ; {
		var ended bool
		s.wait(func() {
			if ended = s.end != (endReason{}); ended {
				s.Stop() // queued just as the last status check returns
				s.atRest()
			}
		})
		if ended {
			break
		}
		if time.Now().After(deadline) {
			t.Fatal("missing turn end")
		}
	}
	if now := until(t, s, "stopped", rested); now.State != Stopped || s.InUse() {
		t.Error("a stopped task left its service running")
	}
}

func TestStopClosesOnlyThisTurnsService(t *testing.T) {
	s := fake(t)
	say(t, s, "serve")
	until(t, s, "previous turn", rested)
	if !s.InUse() {
		t.Fatal("previous service missing")
	}
	for i, kind := range []string{"hold", "system", "supervised"} {
		say(t, s, "serve "+kind)
		now := until(t, s, "second service", working)
		pid, err := strconv.Atoi(now.Said[0].Text)
		if err != nil || pid <= 1 || !running(pid) {
			t.Fatal("second service missing")
		}
		if kind == "supervised" {
			// Check before cancellation. A missed supervisor may exit on its
			// own when a restarted worker loses the test's output pipe.
			s.wait(func() {
				children, err := s.p.children()
				if _, ok := children[pid]; err != nil || !ok {
					t.Errorf("detached restart script %d not tracked: %v", pid, err)
				}
			})
		}
		s.Stop()
		if got := until(t, s, "stopped", rested); got.State != Stopped || !got.StoppedProcesses || running(pid) {
			t.Errorf("after stop: state %s, service %d still alive or stop unconfirmed", got.State, pid)
		}
		if !s.InUse() {
			t.Error("stopped the previous service too")
		}
		say(t, s, "recall")
		history := until(t, s, "after stopping "+kind, rested).Result
		if strings.Count(history, afterStop+"\n"+servicesStopped+"\n\nrecall\n") != i+1 {
			t.Errorf("missing service status after stopping %s", kind)
		}
	}
	say(t, s, "work")
	until(t, s, "no new service", working)
	s.Stop()
	if now := until(t, s, "stopped", rested); now.StoppedProcesses {
		t.Error("reported cleanup from a prior turn")
	}
	say(t, s, "recall")
	if history := until(t, s, "only the earlier service", rested).Result; strings.Count(history, servicesStopped) != 3 {
		t.Error("reported stopping a service when only the earlier one was running")
	}
}

func TestInUse(t *testing.T) {
	s := fake(t)
	say(t, s, "hello")
	until(t, s, "at rest", rested)
	if s.InUse() {
		t.Error("in use with nothing started")
	}
	say(t, s, "serve")
	until(t, s, "at rest", rested)
	p := s.p
	if !s.InUse() {
		t.Error("what it started is not seen")
	}
	s.Close()
	if s.InUse() || p.left() {
		t.Error("what it started goes on after Close")
	}
}

func TestDetail(t *testing.T) {
	for input, want := range map[string]string{
		`{"command":"cd /w && make  all"}`:                    "make all",
		`{"command":"cd \"/w\" && cat /w/a.txt","timeout":1}`: "cat a.txt",
		`{"content":"long","file_path":"/w/notes/a.md"}`:      "notes/a.md",
		`{"queries":["weather"]}`:                             "weather",
		`{"command":"` + strings.Repeat("x", 200) + `"}`:      strings.Repeat("x", 119) + "…",
		`{"other":1}`: `{"other":1}`,
	} {
		if got := detail(input, "/w"); got != want {
			t.Errorf("%s: %q", input, got)
		}
	}
}

func TestPermissionDoesNotSurviveRuntimeReplacement(t *testing.T) {
	request := func() (*Session, string) {
		s := fake(t, func(cfg *Config) { cfg.Approve = true })
		say(t, s, "permit")
		now := until(t, s, "asking", func(now Snapshot) bool { return now.State == Asking })
		return s, now.Asks[0].ID
	}
	old, first := request()
	old.Stop()
	until(t, old, "stopped", rested)
	current, second := request()
	if err := current.Allow(first, true); err != ErrNoAsk {
		t.Fatal("accepted an approval from the previous runtime")
	}
	if err := current.Allow(second, false); err != nil {
		t.Fatal(err)
	}
	if now := until(t, current, "at rest", rested); now.Result != "rejected" {
		t.Fatal(now.Result)
	}
}

func TestPluginListPages(t *testing.T) {
	s := fake(t, func(cfg *Config) { cfg.Approve = true })
	for _, input := range []string{`{"action":"list_plugins"}`, `{"action":"list_plugins","limit":100,"offset":25}`} {
		say(t, s, "plugin "+input)
		now := until(t, s, "page", func(n Snapshot) bool { return rested(n) || n.State == Asking })
		if now.Result != "allowed-once" || len(now.Asks) != 0 {
			t.Fatalf("page: %+v", now)
		}
	}
	say(t, s, `plugin {"action":"install_bundle","target":"example"}`)
	now := until(t, s, "installation", func(n Snapshot) bool { return rested(n) || n.State == Asking })
	if len(now.Asks) != 1 {
		t.Fatalf("installation: %+v", now)
	}
}

func TestProgressAfterClickDoesNotResume(t *testing.T) {
	s := fake(t)
	say(t, s, "work")
	until(t, s, "working", working)
	s.wait(func() {
		s.used(s.Snapshot().ID, "click", "voxt_browser", `{"action":"click"}`, true)
	})
	say(t, s, "how far?")
	now := until(t, s, "at rest", rested)
	if now.State != Waiting || now.Result != "half way" || len(now.Steps) != 2 {
		t.Fatalf("continued after a possible submission: %+v", now)
	}
}

func TestScreenActionRecovery(t *testing.T) {
	for _, tc := range []struct {
		tool, action string
		review       bool
	}{
		{"voxt_browser", "open", false},
		{"voxt_browser", "read", false},
		{"voxt_computer", "read", false},
		{"voxt_browser", "click", true},
		{"voxt_computer", "invoke", true},
		{"voxt_browser", "fill", true},
	} {
		s := New(Config{ID: "main"})
		s.used("main", "a", tc.tool, `{"action":"`+tc.action+`"}`, true)
		s.used("main", "b", "read", "{}", true)
		if s.Snapshot().NeedsReview() != tc.review {
			t.Fatalf("%s %s", tc.tool, tc.action)
		}
	}
}
