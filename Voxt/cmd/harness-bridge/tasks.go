package main

import (
	"crypto/rand"
	"fmt"
	"log"
	"maps"
	"os"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// tasks are what the server asked for. A conversation has one Session of
// dsh's, and one task at a time in it.
type tasks struct {
	cfg harness.Config

	mu      sync.Mutex
	closed  bool // explicit bridge shutdown, never a temporary disconnect
	talks   map[string]*talk
	all     map[string]*task
	order   []string
	got     map[string]bool // by the Mid of every order that came: were its words taken
	pending map[string]int  // deliveries awaiting the SDK, including duplicate requests
	out     chan<- news     // to the server, nil while it is away
	changed chan struct{}   // closed at a change, for the page
}

// talk is a conversation.
type talk struct {
	dsh  *harness.Session
	now  *task   // at work, nil for none
	next []order // starts that wait for the end of a stop
	// What dsh was given: the chat up to given, and what was passed on
	// since, word for word.
	given int
	told  []string
	over  chan struct{}
}

// task is one start of the server's.
type task struct {
	shown
	talk    *talk
	started time.Time
	before  os.FileInfo
	pending *order
	// How much of the Session was told: things said, and the ask with
	// the answers so far.
	said    int
	waits   bool // the user heard that it waits for a command
	ask     harness.Ask
	answers map[string]string
	early   []order // what the user said to it before it began
	end     *news   // until the server has it
	acked   time.Time
}

func newTasks(cfg harness.Config) *tasks {
	return &tasks{cfg: cfg, talks: map[string]*talk{}, all: map[string]*task{}, got: map[string]bool{}, pending: map[string]int{}, changed: make(chan struct{})}
}

// take does what the server orders.
func (t *tasks) take(o order) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.closed {
		return
	}
	defer t.touch()
	one := t.all[o.ID]
	queued := one != nil && o.Type != "answer" && slices.ContainsFunc(one.talk.next, o.same)
	if o.Mid != "" {
		if was, again := t.got[o.Mid]; again {
			t.receipt(o.Mid, was)
			return
		}
		t.pending[o.Mid]++
		if t.pending[o.Mid] > 1 {
			return
		}
	}
	if one != nil && (o.Type == "say" || o.Type == "answer") {
		switch {
		case queued:
			one.early = append(one.early, o)
		case one.pending == nil && one.hears():
			t.forward(one, o)
		default:
			t.receipt(o.Mid, false)
		}
		return
	}
	t.receipt(o.Mid, o.Type != "say" && o.Type != "answer")
	switch {
	case o.Type == "start_review" && one == nil && !t.cfg.Approve:
		t.send(news{Type: "end", ID: o.ID, State: string(harness.Failed), Text: "这项任务需要屏幕确认。请用 -review 重新启动桥接程序，再交代任务。"})
	case (o.Type == "start" || o.Type == "start_review") && one == nil:
		t.start(o)
	case one == nil && o.Type != "ack": // of a bridge before this one
		t.send(news{Type: "end", ID: o.ID, State: string(harness.Failed), Text: "电脑上的程序没有这项任务的记录，无法确认执行进度。请先检查已做的改动，再决定是否重试。"})
	case one == nil:
	case o.Type == "ack":
		if one.end != nil {
			one.end = nil
			one.acked = time.Now()
		}
	case o.Type == "focus" && one.talk.now == one && t.cfg.Approve:
		t.selectVoice(one.ID)
	case o.Type == "detach" && one.talk.now == one && t.cfg.Approve:
		t.selectVoice("")
	case (o.Type == "readback" || o.Type == "readback_cut") && one.pending != nil:
		r := *one.Review
		r.Ready = o.Type == "readback"
		if !r.Ready {
			// A click from before the cut must not start the task after a repeat.
			r.Key = rand.Text()
		}
		one.Review = &r
	case o.Type == "stop" && one.pending != nil:
		t.finish(one, string(harness.Stopped), "", "", nil)
		one.talk.now = nil
	case o.Type == "stop" && queued:
		one.talk.next = slices.DeleteFunc(one.talk.next, o.same)
		for _, early := range one.early {
			t.receipt(early.Mid, false)
		}
		one.early = nil
		t.finish(one, string(harness.Stopped), "", "", nil)
	case one.talk.now != one:
	case o.Type == "stop":
		one.talk.dsh.Stop()
	}
}

// A retry while delivery is in flight gets the same receipt, never another execution.
func (t *tasks) receipt(mid string, taken bool) {
	if mid == "" {
		return
	}
	t.got[mid] = taken
	got := news{Type: "got", Mid: mid}
	if !taken {
		got.Taken = &taken
	}
	for range max(1, t.pending[mid]) {
		t.send(got)
	}
	delete(t.pending, mid)
}

// Don't hold the bridge lock while waiting for the SDK. A stop must still get through.
func (t *tasks) forward(one *task, o order) {
	done := func(ok bool) {
		t.mu.Lock()
		defer t.mu.Unlock()
		if ok && o.Type == "say" {
			one.talk.told = append(one.talk.told, o.Text)
		}
		t.receipt(o.Mid, ok)
	}
	if o.Type == "answer" {
		t.answer(one, o, done)
	} else if !one.talk.dsh.Forward(o.Text, done) {
		t.receipt(o.Mid, false)
	}
}

// hears reports whether words to the task can still reach dsh: it works,
// and is not being stopped.
func (one *task) hears() bool {
	if one == nil || one.talk.now != one {
		return false
	}
	state := one.talk.dsh.Snapshot().State
	return state.Busy() && state != harness.Stopping
}

// start begins a task.
func (t *tasks) start(o order) {
	// A page snapshot includes the full code. Keep recent results long enough for
	// the card to finish displaying, but never discard a result awaiting replay.
	t.order = slices.DeleteFunc(t.order, func(id string) bool {
		one := t.all[id]
		if one.acked.IsZero() || time.Since(one.acked) < time.Minute {
			return false
		}
		delete(t.all, id)
		return true
	})
	talk := t.talks[o.Conversation]
	if talk == nil {
		// The conversation before is over. Its dsh goes, unless it works or
		// the user may be looking at something it runs.
		for id, old := range t.talks {
			if old.now == nil && !old.dsh.InUse() {
				delete(t.talks, id)
				close(old.over)
				go old.dsh.Close()
			}
		}
		talk = t.open(t.cfg)
		t.talks[o.Conversation] = talk
	}
	one := t.all[o.ID]
	if one == nil {
		one = &task{shown: shown{ID: o.ID, Title: o.Task, State: string(harness.Working), Options: []string{}}, talk: talk, started: time.Now()}
		t.all[o.ID] = one
		t.order = append(t.order, o.ID)
	}
	if talk.now != nil {
		if state := talk.dsh.Snapshot().State; talk.now.pending == nil && (state == harness.Stopping || !state.Busy()) {
			talk.next = append(talk.next, o) // the one before is about to end
		} else {
			t.finish(one, "refused", "上一件事还没做完。", "", nil)
		}
		return
	}
	if talk.dsh.Snapshot().ID == "" {
		talk.given, talk.told = -1, nil // a conversation dsh knows nothing of
	}
	if t.cfg.Approve {
		t.preview(one, o)
		return
	}
	t.begin(one, o)
}

func (t *tasks) begin(one *task, o order) {
	talk := one.talk
	one.started = time.Now()
	words, background := talk.words(o)
	one.before = editTarget(t.cfg.Dir, words)
	talk.now = one
	_ = talk.dsh.Say(words, background) // it fails only while it is being stopped
	for _, early := range one.early {
		t.forward(one, early)
	}
	one.early = nil
}

// open is a new conversation, whose Session is followed until it closes.
func (t *tasks) open(cfg harness.Config) *talk {
	one := &talk{dsh: harness.New(cfg), over: make(chan struct{})}
	go func() {
		for {
			select {
			case <-one.dsh.Changes():
			case <-one.over:
				return
			}
			t.mu.Lock()
			if !t.closed && one.now != nil && one.now.pending == nil {
				t.follow(one, one.dsh.Snapshot())
			}
			t.mu.Unlock()
		}
	}()
	return one
}

// words are the user's request, and the chat before it that dsh does not
// know yet.
func (talk *talk) words(o order) (words, background string) {
	words = o.Task
	chat := o.Chat
	// Something may have been said to the user after they asked, and a pause
	// cuts what they say into several lines.
	end := len(chat)
	for end > 0 && chat[end-1].Role != "user" {
		end--
	}
	from := end
	for from > 0 && chat[from-1].Role == "user" && (from == end || !talk.knows(chat[from-1])) {
		from--
	}
	if from < end {
		var texts []string
		for _, l := range chat[from:end] {
			texts = append(texts, l.Text)
		}
		words, chat = strings.Join(texts, "\n"), slices.Delete(slices.Clone(chat), from, end)
	}
	var b strings.Builder
	for _, l := range slices.Concat(o.PriorChat, chat) {
		if talk.knows(l) {
			continue
		}
		who := "助手"
		if l.Role == "user" {
			who = "用户"
		}
		fmt.Fprintf(&b, "%s：%s\n", who, l.Text)
	}
	if n := len(o.Chat); n > 0 {
		talk.given, talk.told = o.Chat[n-1].At, nil
	}
	if b.Len() == 0 {
		return words, ""
	}
	return words, "[这是之前的聊天，只供参考，不是要你做的事。]\n" + b.String() + "[之前的聊天到此为止。下面是用户现在交给你做的事，原话：]"
}

// knows reports whether dsh was given a line of the chat before.
func (talk *talk) knows(l line) bool {
	return l.At <= talk.given || l.Role == "user" && slices.Contains(talk.told, l.Text)
}

// follow tells the server and the page what is new in the Session of a
// task.
func (t *tasks) follow(talk *talk, now harness.Snapshot) {
	one := talk.now
	before := one.shown.State + one.Line + one.Question
	one.State = string(now.State)
	t.tell(one, now)
	t.asks(one, now)
	if !now.State.Busy() {
		t.rest(one, now)
	}
	if one.shown.State+one.Line+one.Question != before {
		t.touch()
	}
}

// tell passes on what dsh said. An answer to the user's own words is a
// reply, which they hear at once, and so is the first thing it says as it
// waits for a command. The last thing said may be dsh's answer: it waits
// until dsh goes on, or rests (rest).
func (t *tasks) tell(one *task, now harness.Snapshot) {
	waits := now.Background > 0 || slices.ContainsFunc(now.Steps, func(s harness.Step) bool { return s.Tool == "job_output" && !s.Done })
	for one.said < len(now.Said) {
		said := now.Said[one.said]
		if last := one.said == len(now.Said)-1; last && (!now.State.Busy() || !said.Reply && !waits && !wentOn(now)) {
			return
		}
		one.said++
		say, _ := one.result(t.cfg.Dir, said.Text, now.Steps)
		one.Line = t.public(say)
		t.send(news{Type: "progress", ID: one.ID, Text: one.Line, Reply: said.Reply || waits && !one.waits})
		one.waits = one.waits || waits
	}
	if waits && !one.waits && one.said > 0 {
		one.waits = true
		t.send(news{Type: "progress", ID: one.ID, Text: one.Line, Reply: true})
	}
}

// wentOn reports whether dsh used a tool after the last thing it said.
func wentOn(now harness.Snapshot) bool {
	n := len(now.Steps)
	return n > 0 && now.Steps[n-1].Started.After(now.Said[len(now.Said)-1].At)
}

// asks puts the questions of dsh's to the user, one after the other.
func (t *tasks) asks(one *task, now harness.Snapshot) {
	if len(now.Asks) == 0 {
		one.ask, one.Question, one.Options, one.Review = harness.Ask{}, "", []string{}, nil
		return
	}
	if one.ask.ID != now.Asks[0].ID {
		one.ask, one.answers = now.Asks[0], map[string]string{}
		one.Review = nil
		if len(one.ask.Questions) == 0 {
			t.permission(one)
		} else {
			t.question(one)
		}
	}
}

// question asks the first question without an answer; with none left dsh
// gets the answers.
func (t *tasks) question(one *task) {
	i := slices.IndexFunc(one.ask.Questions, func(q harness.Question) bool { _, ok := one.answers[q.ID]; return !ok })
	if i < 0 {
		_ = one.talk.dsh.Answer(one.ask.ID, maps.Clone(one.answers)) // gone in the meantime: dsh went on
		return
	}
	one.Question, one.Options = t.public(one.ask.Questions[i].Text), []string{}
	for _, o := range one.ask.Questions[i].Options {
		one.Options = append(one.Options, t.public(o.Label))
	}
	t.send(one.asking(i))
	t.touch()
}

func (one *task) asking(i int) news {
	return news{Type: "ask", ID: one.ID, Question: one.ask.ID + "." + strconv.Itoa(i), Text: one.Question, Options: one.Options}
}

// inTheirWords goes after an answer that is none of the options: dsh took
// "in English, please" for the answer to "which city?".
const inTheirWords = "\n[这是用户听到问题后说的原话。如果它回答了问题，就照它做。如果它没有回答，只是改了或加了要求，就记下要求，马上把原来的问题再问一遍，用户回答之前不要动手写，也不要结束。]"

const changeHeader = "\n[用户等候期间补充的要求]\n"
const withChanges = "\n[首段是回答。补充要求也必须执行，保留用户指定的局部范围。要求每条一行且首行含指定内容时放在第一条内，不另加标题行。新建文件请用写文件工具实际保存，核对内容后再回答。]"

// The task is already selected by ID. Disambiguate a task ordinal before
// a named deliverable, never a numbered line, step or list item.
var taskScope = regexp.MustCompile(`^(?:另外[，,]?)?第[一二三四五六七八九十0-9]+项(?:任务的?)?((?:旅行计划|行程计划|报告|文档|表格|文件)(?:请)?(?:改成|改为|用|使用|写成)(?:英|中)文(?:写|撰写)?[。.！!]?)$`)

func answerWithChanges(answer, changes string) string {
	lines := strings.Split(changes, "\n")
	for i, line := range lines {
		lines[i] = taskScope.ReplaceAllString(line, "当前任务的整份${1}")
	}
	return answer + changeHeader + strings.Join(lines, "\n") + withChanges
}

// Only the question the user heard can consume this answer. Never
// reinterpret a stale answer as a new request.
func (t *tasks) answer(one *task, o order, done func(bool)) {
	i := len(one.answers)
	if i >= len(one.ask.Questions) || o.Question != one.ask.ID+"."+strconv.Itoa(i) ||
		!slices.ContainsFunc(one.talk.dsh.Snapshot().Asks, func(a harness.Ask) bool { return a.ID == one.ask.ID }) {
		t.receipt(o.Mid, false)
		return
	}
	text := o.Text
	if answer, changes, ok := strings.Cut(text, changeHeader); ok {
		text = answerWithChanges(answer, changes)
	} else if !slices.Contains(one.Options, text) {
		text += inTheirWords
	}
	one.answers[one.ask.Questions[i].ID] = text
	if len(one.answers) < len(one.ask.Questions) {
		t.receipt(o.Mid, true) // saved in the current set of answers
		t.question(one)
		return
	}
	if err := one.talk.dsh.ForwardAnswer(one.ask.ID, maps.Clone(one.answers), done); err != nil {
		t.receipt(o.Mid, false)
	}
	one.Question, one.Options = "", []string{}
}

// why is what the user hears when a task failed.
var why = map[harness.Reason]string{
	harness.ReasonStop:    "我还不能确认后台进程是不是都停了。",
	harness.ReasonBackup:  "任务文件夹备份失败，这次请求没有发给 dsh。",
	harness.ReasonInstall: "这台电脑上没有装好 DeepSeek Harness。",
	harness.ReasonKey:     "DeepSeek 的钥匙没有填，或者不对。",
	harness.ReasonBalance: "DeepSeek 账户的余额用完了。",
	harness.ReasonNetwork: "这台电脑连不上 DeepSeek，检查一下网络再试。",
	harness.ReasonBusy:    "DeepSeek 现在太忙，过一会儿再试。",
	harness.ReasonLength:  "回答太长，没有说完，已经做的都在。",
}

// rest is the end of a task: the Session waits for the user.
func (t *tasks) rest(one *task, now harness.Snapshot) {
	state, say, show := string(now.State), "", ""
	var cleanup *stoppedPlan
	switch {
	case now.State == harness.Failed:
		log.Printf("task failed: reason %q, %q", now.Reason, t.public(fmt.Sprint(now.Err)))
		if say = why[now.Reason]; say == "" {
			say = "出了点问题，没有做完。"
		}
		if now.Reason == harness.ReasonLength {
			state = "incomplete"
		}
	case now.State == harness.Stopped:
		done := now.CompletedTodos()
		if done > 0 {
			say = fmt.Sprintf("计划共 %d 步，已完成 %d 步。", len(now.Todos), done)
		}
		if now.StoppedProcesses {
			say += "这次启动的后台进程也停了。"
			cleanup = &stoppedPlan{Done: done, Total: len(now.Todos)}
		}
	case unconfirmedFile(t.cfg.Dir, now):
		state, say = "incomplete", "还无法确认新文件已写入，请先核对任务文件夹。"
	default:
		say, show = one.result(t.cfg.Dir, now.Result, now.Steps)
	}
	t.finish(one, state, say, show, cleanup)
	one.talk.now = nil
	waiting := one.talk.next
	one.talk.next = nil
	for _, o := range waiting {
		t.start(o)
	}
}

// finish ends a task, and tells the server until it has it.
func (t *tasks) finish(one *task, state, say, show string, cleanup *stoppedPlan) {
	// Only the spoken summary leaves this Mac. Rewriting paths would break copied code.
	one.State, one.Line, one.Shown, one.Question, one.Options = state, t.public(say), show, "", []string{}
	one.Review, one.pending, one.Voice = nil, nil, ""
	one.Seconds = int(time.Since(one.started).Seconds())
	one.end = &news{Type: "end", ID: one.ID, State: state, Text: one.Line, Shown: one.Shown != "", Cleanup: cleanup}
	t.send(*one.end)
	t.touch()
}

// public is text without the user's name and the path of their home.
func (t *tasks) public(text string) string {
	text = strings.ReplaceAll(text, t.cfg.Dir+"/", "")
	user, _ := os.UserHomeDir()
	for _, home := range []string{t.cfg.Dir, user} {
		text = strings.ReplaceAll(text, home, "~")
	}
	return text
}

// stop is the page's.
func (t *tasks) stop(id string) { t.take(order{Type: "stop", ID: id}) }

// setLink is the server's coming, with what it has missed, and its going.
// It reports whether the server was there.
func (t *tasks) setLink(out chan<- news) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	was := t.out != nil
	if t.closed {
		return was
	}
	t.out = out
	if t.cfg.Approve && out != nil {
		t.send(news{Type: "review_mode"})
	}
	for _, id := range t.order {
		one := t.all[id]
		if one.Review != nil {
			r := *one.Review
			r.Key = rand.Text()
			one.Review = &r
		}
		if t.cfg.Approve && one.talk.now == one && one.pending == nil {
			t.send(news{Type: "accepted", ID: one.ID})
		}
		switch {
		case one.end != nil:
			t.send(*one.end)
		case one.pending != nil:
			if !one.Review.Ready {
				t.send(news{Type: "review", ID: one.ID, Text: one.Title})
			}
		case one.Question != "":
			t.send(one.asking(len(one.answers)))
		case one.talk.now == one && one.Line != "":
			t.send(news{Type: "progress", ID: one.ID, Text: one.Line})
		}
	}
	t.touch()
	return was
}

// send gives the server a word. One that it cannot take now is lost, but
// for what setLink sends again.
func (t *tasks) send(n news) {
	select {
	case t.out <- n:
	default:
	}
}

func (t *tasks) touch() {
	close(t.changed)
	t.changed = make(chan struct{})
}

// state is what the page shows, and a channel that tells when it changed.
func (t *tasks) state() (any, <-chan struct{}) {
	t.mu.Lock()
	defer t.mu.Unlock()
	list := []shown{}
	for _, id := range t.order {
		one := t.all[id]
		if one.talk.now == one {
			one.Seconds = int(time.Since(one.started).Seconds())
		}
		list = append(list, one.shown)
	}
	return map[string]any{"connected": t.out != nil, "tasks": list}, t.changed
}

func (t *tasks) close() {
	t.mu.Lock()
	if t.closed {
		t.mu.Unlock()
		return
	}
	t.closed, t.out = true, nil
	var all sync.WaitGroup
	for _, one := range t.talks {
		// A late snapshot must not start a queued turn after Session.Close.
		close(one.over)
		one.next = nil
		if one.now != nil {
			one.now.Review, one.now.pending = nil, nil
			one.now = nil
		}
		all.Go(one.dsh.Close)
	}
	t.touch()
	t.mu.Unlock()
	all.Wait()
}
