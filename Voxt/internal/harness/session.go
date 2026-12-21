package harness

import (
	"context"
	"errors"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"
)

const (
	stopWait = 5 * time.Second
	// lookEvery is how often dsh is looked at between two turns. It starts
	// a turn by itself when a command of its ends, and one for words that
	// came as its turn ended: it rests once nothing ran at two looks.
	lookEvery = 150 * time.Millisecond
	// deaf is how many looks in a row may get no answer, each after a
	// second at most. Without one, nobody can tell that dsh is at rest.
	deaf = 10
)

// Session is one conversation with dsh. Its methods can be called from
// any goroutine and do not wait for dsh, except Close and InUse.
//
// What has to happen in order happens in jobs, one at a time: the user's
// words, dsh's messages, the timers (do). snap is what everybody sees.
type Session struct {
	cfg     Config
	changes chan struct{}

	mu          sync.Mutex
	snap        Snapshot
	jobs        []func()
	running     bool // a goroutine does the jobs
	closing     int  // pending Close calls, including a warm session with no turn
	cancelStart context.CancelFunc
	started     *process // the last one, from its start on

	startWait time.Duration // the constant; tests wait less
	backupErr error         // a failed backup refused the edit; wait for the turn to finish

	// Only the jobs use what follows.
	p        *process   // nil while none runs
	before   children   // services from earlier requests
	retired  []*process // earlier services whose dsh was unresponsive
	asks     map[string]asked
	turn     bool       // a turn runs
	prompted bool       // a prompt is in, and its turn has not started
	held     []delivery // words for that turn
	passed   int        // how many of the Snapshot's Words dsh was given
	end      endReason
	looking  bool // a look is on its way
	quiet    int  // looks in a row that found nothing running
	missed   int  // looks in a row that got no answer
	// After dsh read what the user said while it worked: owed until it
	// said something, idle until it used a tool.
	owed, idle bool
	nudged     bool // it was asked to go on (goOn), which is done once
}

// asked is an open ask of dsh's.
type asked struct {
	p       *process
	rpc     []byte
	request string // dsh's name for a question, "" for a permission
}

// New is a Session that has started nothing yet.
func New(cfg Config) *Session {
	return &Session{cfg: cfg, changes: make(chan struct{}, 1), snap: Snapshot{State: Waiting, ID: cfg.ID}, asks: map[string]asked{}, startWait: startWait}
}

// Start starts dsh before there is anything to say, which saves its
// start (about a second) later. Say starts it too when it has to.
func (s *Session) Start() {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closing == 0 && s.snap.State != Stopping {
		s.doLocked(func() { _ = s.open() })
	}
}

// Say gives dsh the user's words, as they are. background goes before
// them ("" for none), as something to know and not to do: the chat so
// far, the text selected on the screen.
func (s *Session) Say(words, background string) error {
	return s.SayWithBackup(words, background, s.cfg.BackupDir)
}

// SayWithBackup reads the backup choice for this request, so changing
// the setting never closes the conversation or stops its services.
func (s *Session) SayWithBackup(words, background, backupDir string) error {
	text := words
	if background != "" {
		text = background + "\n\n" + words
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.closing != 0 || s.snap.State == Stopping {
		return ErrStopping
	}
	if s.snap.State.Busy() {
		s.snap.Words = append(s.snap.Words, words)
		s.doLocked(func() { s.tell(delivery{text: text}) })
	} else {
		if s.snap.State == Stopped {
			reminder := afterStop
			if s.snap.StoppedProcesses {
				reminder += "\n" + servicesStopped
			}
			text = reminder + "\n\n" + text
		}
		if s.started != nil {
			s.started.baseline.Store(nil)
		}
		s.snap = Snapshot{State: Working, ID: s.snap.ID, HasVersions: s.snap.HasVersions, Agents: s.snap.Agents, Words: []string{words}, Tokens: s.snap.Tokens, Started: time.Now()}
		s.doLocked(func() { s.begin(text, backupDir) })
	}
	s.touch()
	return nil
}

// Answer answers an ask with Questions: by question id, an option's
// label or the user's own words. nil sets the questions aside.
func (s *Session) Answer(ask string, answers map[string]string) error {
	return s.ForwardAnswer(ask, answers, nil)
}

// ForwardAnswer reports the result of writing the answer to the SDK.
func (s *Session) ForwardAnswer(ask string, answers map[string]string, done func(bool)) error {
	return s.settle(ask, done, func(a Ask) any {
		if answers == nil {
			return map[string]any{"cancelled": true}
		}
		var items []map[string]any
		for _, q := range a.Questions {
			item := map[string]any{"id": q.ID, "selected": []string{}}
			answer := answers[q.ID]
			if slices.ContainsFunc(q.Options, func(o Option) bool { return o.Label == answer }) {
				item["selected"] = []string{answer}
			} else if answer != "" {
				item["custom"] = answer
			}
			items = append(items, item)
		}
		return map[string]any{"answers": items}
	})
}

// Allow gives or refuses the permission an ask wants, for that one step.
func (s *Session) Allow(ask string, yes bool) error {
	return s.settle(ask, nil, func(Ask) any { return allowed(yes) })
}

type permission struct {
	Outcome string `json:"outcome"`
}

func allowed(yes bool) permission {
	if yes {
		return permission{"allowed-once"}
	}
	return permission{"rejected"}
}

// settle takes an ask off the Snapshot and sends its answer.
func (s *Session) settle(id string, done func(bool), answer func(Ask) any) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	i := slices.IndexFunc(s.snap.Asks, func(a Ask) bool { return a.ID == id })
	if i < 0 || s.snap.State == Stopping {
		return ErrNoAsk
	}
	a := s.snap.Asks[i]
	result := answer(a)
	if _, permit := result.(permission); permit != (a.Questions == nil) {
		return ErrNoAsk
	}
	if result == allowed(false) {
		// Match the actual pending call. Helpers can reuse a call ID.
		if j := slices.Index(s.snap.Steps, a.Step); j >= 0 {
			s.snap.Steps[j].Denied = true
		}
	}
	s.dropLocked(i)
	s.doLocked(func() {
		if choice, permissionAsk := result.(permission); permissionAsk && s.cfg.Approve {
			if _, open := s.asks[id]; !open || s.Snapshot().State == Stopping {
				return
			}
			if choice == allowed(true) {
				if err := s.backupApproved(a.Step); err != nil {
					s.backupErr = &turnError{ReasonVersion, err.Error()}
					result = allowed(false)
				}
			}
			// Freeze writes before replying. Otherwise the model can immediately
			// retry the refused change as a different tool in this same turn.
			if s.cfg.Aloud && result == allowed(false) {
				reply, err := s.p.plugin(2*time.Second, "declined", s.Snapshot().ID, "")
				if err != nil || !reply.OK {
					s.giveUp()
					s.fail(errors.New("could not confirm that file changes were blocked"))
					return
				}
			}
			if s.Snapshot().State == Stopping {
				return
			}
		}
		ok := s.reply(id, result)
		if done != nil {
			done(ok)
		}
	})
	return nil
}

// Stop cancels the current turn without starting a new one. A later
// Say resumes the same conversation.
func (s *Session) Stop() {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.stopLocked()
}

func (s *Session) stopLocked() {
	if !s.snap.State.Busy() || s.snap.State == Stopping {
		return
	}
	s.snap.State = Stopping
	if s.cancelStart != nil {
		s.cancelStart()
	}
	s.touch()
	by := time.Now().Add(stopWait)
	finish := s.started.cancelCommands(by)
	owned := make(map[int]bool)
	var scanErr error
	watched := make(chan struct{})
	// The jobs wait for dsh. When it hangs, its end is what lets them go on.
	late := time.AfterFunc(stopWait, func() {
		defer close(watched)
		s.mu.Lock()
		p := s.started
		s.mu.Unlock()
		if p != nil {
			// No command can start before the first service snapshot.
			if p.baseline.Load() != nil {
				_, scanErr = p.scan(owned)
			}
			_ = p.cmd.Process.Kill() // the queued stop cleans up only this turn
		}
	})
	s.doLocked(func() {
		// Only one goroutine owns the process list and the right to kill dsh.
		if !late.Stop() {
			<-watched
		}
		s.stop(by, owned, scanErr, finish)
	})
}

// InUse reports whether something dsh started still runs, such as a web
// page it serves, which Close would end.
func (s *Session) InUse() (yes bool) {
	s.wait(func() {
		yes = s.p != nil && s.p.left() || slices.ContainsFunc(s.retired, (*process).left)
	})
	return yes
}

// Snapshot is the Session now.
func (s *Session) Snapshot() Snapshot {
	s.mu.Lock()
	defer s.mu.Unlock()
	now := s.snap
	now.Words, now.Said, now.Todos = slices.Clone(now.Words), slices.Clone(now.Said), slices.Clone(now.Todos)
	now.Steps, now.Asks, now.Agents = slices.Clone(now.Steps), slices.Clone(now.Asks), slices.Clone(now.Agents)
	return now
}

// Changes gets a value after the Snapshot changed; changes that nobody
// took in time are one.
func (s *Session) Changes() <-chan struct{} { return s.changes }

// do puts a job after the others.
func (s *Session) do(job func()) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.doLocked(job)
}

// wait does a job after the others and returns once it is done.
func (s *Session) wait(job func()) {
	done := make(chan struct{})
	s.do(func() { defer close(done); job() })
	<-done
}

func (s *Session) doLocked(job func()) {
	s.jobs = append(s.jobs, job)
	if s.running {
		return
	}
	s.running = true
	go func() {
		for {
			s.mu.Lock()
			if len(s.jobs) == 0 {
				s.running = false
				s.mu.Unlock()
				return
			}
			next := s.jobs[0]
			s.jobs = s.jobs[1:]
			s.mu.Unlock()
			next()
		}
	}()
}

// update changes the Snapshot.
func (s *Session) update(change func(*Snapshot)) {
	s.mu.Lock()
	defer s.mu.Unlock()
	change(&s.snap)
	s.touch()
}

func (s *Session) touch() {
	select {
	case s.changes <- struct{}{}:
	default:
	}
}

// begin starts a turn with the user's words, from rest.
func (s *Session) begin(text, backupDir string) {
	s.backupErr = nil
	s.owed, s.idle, s.nudged, s.passed = false, false, false, 1
	if backupDir != "" {
		if err := s.saveFolder(backupDir); err != nil {
			s.fail(&turnError{ReasonBackup, err.Error()})
			return
		}
	}
	if err := s.open(); err != nil {
		s.fail(err)
		return
	}
	// Only a fresh user request can lift a refusal, never an automatic retry.
	if enabled := backupDir != ""; enabled || s.p.versions {
		reply, err := s.p.plugin(2*time.Second, "versions", s.Snapshot().ID, strconv.FormatBool(enabled))
		if err != nil || !reply.OK {
			s.giveUp()
			s.fail(&turnError{ReasonBackup, "could not configure file backups"})
			return
		}
		s.p.versions = enabled
	}
	// Only a new reviewed turn can lift a refusal. Never silently downgrade.
	if s.cfg.Aloud && s.cfg.Approve {
		mode := ""
		if s.cfg.Bare {
			mode = "confined"
		}
		reply, err := s.p.plugin(2*time.Second, "review-turn", s.Snapshot().ID, mode)
		if err != nil || !reply.OK {
			s.giveUp()
			s.fail(errors.New("could not enable command and deletion approvals"))
			return
		}
	}
	before, err := s.turnBaseline(s.p.children)
	if err != nil {
		s.fail(err)
		return
	}
	s.before = before
	s.p.baseline.Store(&before)
	cfg := s.cfg
	cfg.BackupDir = backupDir
	s.prompt(text + "\n\n" + standing(cfg))
}

// prompt gives dsh a turn to do.
func (s *Session) prompt(text string) bool {
	if s.Snapshot().State == Stopping {
		return false
	}
	ctx, cancel := context.WithTimeoutCause(context.Background(), s.startWait, errors.New("DeepSeek Harness took no request"))
	defer cancel()
	s.prompted = true
	err := s.p.call(ctx, "session/prompt", map[string]any{
		"sessionId": s.Snapshot().ID, "contentBlocks": []any{map[string]string{"type": "text", "text": text}},
	})
	if err != nil {
		if said := (*rpcError)(nil); !errors.As(err, &said) {
			s.giveUp() // it could still take the request, and work unseen
		}
		if s.Snapshot().State != Stopping {
			s.prompted = false
		}
		s.fail(err)
	}
	return err == nil
}

// Cancel the turn itself. Answering an open question first would let
// dsh start another model call before it received the cancellation.
func (s *Session) stop(by time.Time, owned map[int]bool, scanErr error, finish func() bool) {
	s.update(func(now *Snapshot) {
		now.Asks = nil
		for i := range now.Steps {
			if !now.Steps[i].Done {
				now.Steps[i].Done, now.Steps[i].Failed = true, true
			}
		}
	})
	now := s.Snapshot()
	p := s.p
	if p != nil && (s.turn || s.prompted || now.Background > 0 || s.end != (endReason{})) {
		if len(owned) == 0 && scanErr == nil {
			_, scanErr = p.scan(owned)
		}
		var got status
		err := error(context.DeadlineExceeded)
		if left := time.Until(by); left > 0 {
			got, err = p.plugin(left, "cancel", now.ID, "")
		}
		cleanedEarly := finish()
		if err != nil || !got.OK {
			s.p = nil
			_ = p.cmd.Process.Kill()
			if len(s.before) != 0 {
				s.retired = append(s.retired, p)
			}
			// The watchdog may already have used the entire cancellation budget.
			by = time.Now().Add(closeWait)
		}
		s.turn = false
		cleaned, cleanupErr := p.stopKnownServices(s.before, by, owned)
		if err := errors.Join(scanErr, cleanupErr); err != nil {
			s.rest(Failed, ReasonStop, err)
			return
		}
		if s.p == nil {
			select {
			case <-p.exited:
			case <-time.After(time.Until(by)):
				s.rest(Failed, ReasonStop, errors.New("could not confirm DeepSeek Harness exited"))
				return
			}
		}
		s.mu.Lock()
		s.snap.StoppedProcesses = cleanedEarly || cleaned
		s.mu.Unlock()
	} else {
		finish()
	}
	s.rest(Stopped, "", nil)
}

// giveUp kills a dsh that does not answer.
func (s *Session) giveUp() {
	if s.Snapshot().State == Stopping {
		return // stop owns cleanup
	}
	p := s.p
	s.p = nil
	p.killAll()
	p.close()
}

// look finds out whether anything still runs after a turn ended.
func (s *Session) look() {
	if s.looking {
		return
	}
	s.looking = true
	time.AfterFunc(lookEvery, func() {
		s.do(func() {
			s.looking = false
			now := s.Snapshot()
			if s.p == nil || s.turn || !now.State.Busy() || now.State == Stopping {
				return
			}
			got, err := s.p.plugin(time.Second, "status", now.ID, "")
			if err != nil || !got.OK {
				s.quiet = 0
				s.missed++
				if s.missed == deaf {
					s.giveUp()
					s.fail(errors.New("DeepSeek Harness no longer tells what it does"))
					return
				}
				s.look()
				return
			}
			s.missed = 0
			left := len(got.Jobs)
			for _, one := range got.Subagents {
				if one != "idle" {
					left++
				}
			}
			if got.Was != "idle" || s.prompted || left > 0 {
				s.quiet = 0
			} else {
				s.quiet++
			}
			if left != now.Background {
				s.update(func(now *Snapshot) { now.Background = left })
			}
			if s.quiet < 2 {
				s.look()
				return
			}
			s.atRest()
		})
	})
}

// atRest is the end of the work: nothing of dsh's runs any more.
func (s *Session) atRest() {
	if s.backupErr != nil {
		s.fail(s.backupErr)
		return
	}
	if err := s.end.failure(); err != nil {
		if err.reason == "" || err.reason == ReasonBusy {
			if reason := account(s.cfg.Env); reason != "" {
				err.reason = reason
			}
		}
		s.fail(err)
		return
	}
	if s.idle && !s.nudged {
		s.nudged = true
		s.prompt(goOn)
		return
	}
	s.rest(Waiting, "", nil)
}

var shortKeyWord = regexp.MustCompile(`^\w{1,7}$`)

func (s *Session) fail(err error) {
	if s.Snapshot().State == Stopping {
		return
	}
	reason := reasonOf(err)
	// Some services echo the rejected key. Snapshot errors go into task history.
	for _, entry := range s.cfg.Env {
		name, key, _ := strings.Cut(entry, "=")
		if (name != CompatibleKeyEnv && name != "DEEPSEEK_API_KEY") || key == "" || key == "no-key" || !strings.Contains(err.Error(), key) {
			continue
		}
		if shortKeyWord.MatchString(key) {
			// Match a whole value, not "1" in HTTP 401 or "sk" in "task".
			value := regexp.MustCompile(`\b` + regexp.QuoteMeta(key) + `\b`)
			err = errors.New(value.ReplaceAllLiteralString(err.Error(), "[redacted]"))
		} else {
			err = errors.New(strings.ReplaceAll(err.Error(), key, "[redacted]"))
		}
	}
	s.rest(Failed, reason, err)
}

// rest ends the work in state.
func (s *Session) rest(state State, reason Reason, err error) {
	for _, d := range s.held {
		d.finish(false)
	}
	s.drop()
	s.prompted, s.held, s.quiet, s.missed = false, nil, 0, 0
	s.update(func(now *Snapshot) {
		if state == Waiting && (now.State == Stopping || len(now.Words) > s.passed) {
			return // a stop or more words are already queued
		}
		// A queued stop still needs the turn end to clean up its services.
		s.end = endReason{}
		now.State, now.Reason, now.Err, now.Ended = state, reason, err, time.Now()
		now.Background, now.Retrying = 0, false
		if n := len(now.Said); n > 0 && state == Waiting {
			now.Result = now.Said[n-1].Text
		}
	})
}

// ended is the end of the process p, which nobody asked for if it is
// still the Session's.
func (s *Session) ended(p *process) {
	if s.p != p || s.Snapshot().State == Stopping {
		return
	}
	s.p = nil
	if s.Snapshot().State.Busy() {
		// An unexpected exit ends the whole session, unlike Stop.
		err := p.stopServices(nil, time.Now().Add(closeWait))
		if err != nil {
			s.retired = append(s.retired, p)
		}
		// Earlier stderr lines can mention credentials even after a successful sign-in.
		exit := &turnError{ReasonExit, "DeepSeek Harness ended by itself: " + p.stderr()}
		s.fail(errors.Join(exit, err))
	}
}
