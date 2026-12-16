package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"log"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/coder/websocket"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness/fakedsh"
)

// asBridge makes the test's program the bridge.
const asBridge = "VOXT_TEST_BRIDGE"

func TestMain(m *testing.M) {
	if os.Getenv(fakedsh.Env) != "" {
		fakedsh.Run()
		return
	}
	if root := os.Getenv(asBridge); root != "" {
		run(root)
		return
	}
	os.Exit(m.Run())
}

// server is the bridge's other end. What dsh does is fakedsh's.
type server struct {
	*testing.T
	tasks *tasks
	conns chan *websocket.Conn
	conn  *websocket.Conn
}

func newServer(t *testing.T) *server {
	s := &server{T: t, conns: make(chan *websocket.Conn)}
	far := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/key/tasks" {
			t.Errorf("asked for %s", r.URL.Path)
		}
		if c, err := websocket.Accept(w, r, nil); err == nil {
			s.conns <- c
		}
	}))
	address := filepath.Join(t.TempDir(), "address")
	if err := os.WriteFile(address, []byte(far.URL+"/key\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	s.tasks = newTasks(harness.Config{Command: []string{os.Args[0]}, Home: t.TempDir(), Dir: t.TempDir(), Aloud: true, Env: []string{fakedsh.Env + "=1"}})
	ctx, stop := context.WithCancel(context.Background())
	go s.tasks.connect(ctx, address)
	s.conn = <-s.conns
	t.Cleanup(func() {
		stop()
		s.tasks.close()
		_ = s.conn.CloseNow()
		far.Close()
	})
	return s
}

func (s *server) send(o order) {
	s.Helper()
	b, _ := json.Marshal(o)
	if err := s.conn.Write(context.Background(), websocket.MessageText, b); err != nil {
		s.Fatal(err)
	}
}

// start is a task whose chat ends with the last of words; they alternate
// between the user and the assistant.
func (s *server) start(id string, words ...string) {
	s.Helper()
	o := order{Type: "start", ID: id, Conversation: "c", Task: "the task"}
	for i, text := range words {
		role := "user"
		if (len(words)-i)%2 == 0 {
			role = "assistant"
		}
		o.Chat = append(o.Chat, line{At: i + 1, Role: role, Text: text})
	}
	s.send(o)
}

// next is the next message of the kind; the others before it are lost.
func (s *server) next(kind string) news {
	s.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	for {
		_, b, err := s.conn.Read(ctx)
		if err != nil {
			s.Fatalf("no %s: %v", kind, err)
		}
		var n news
		if err := json.Unmarshal(b, &n); err != nil {
			s.Fatal(err)
		}
		if n.Type == kind {
			return n
		}
	}
}

// works waits until dsh works at "work".
func (s *server) works() {
	s.Helper()
	if n := s.next("progress"); n.Text != "I begin" || n.Reply {
		s.Errorf("%+v", n)
	}
}

// listed is the last task on the page's list.
func (s *server) listed() shown {
	state, _ := s.tasks.state()
	list := state.(map[string]any)["tasks"].([]shown)
	return list[len(list)-1]
}

func TestTextToReadStaysOnThisComputer(t *testing.T) {
	s := newServer(t)
	s.start("t1", "I like tea", "Nice", "recall") // an answer of several paragraphs, with "recall" after the first
	_, b, err := s.conn.Read(context.Background())
	for ; err == nil && !strings.Contains(string(b), `"end"`); _, b, err = s.conn.Read(context.Background()) {
	}
	if err != nil || !strings.Contains(string(b), `"shown":true`) || strings.Contains(string(b), "recall") {
		t.Errorf("the server got %s, %v", b, err)
	}
	if one := s.listed(); strings.Contains(one.Line, "recall") || !strings.Contains(one.Shown, "recall") {
		t.Errorf("the page got %+v", one)
	}
}

func TestTaskGetsOnlyNewChat(t *testing.T) {
	s := newServer(t)
	s.start("t1", "I like tea", "Nice", "write it down")
	if n := s.next("end"); n.ID != "t1" || n.State != "waiting" || n.Text != "did: write it down" || n.Shown {
		t.Errorf("%+v", n)
	}
	s.start("t2", "I like tea", "Nice", "write it down", "Done", "recall")
	n := s.next("end")
	given := n.Text + "\n" + s.listed().Shown
	_, second, _ := strings.Cut(given, "\n=\n")
	if strings.Count(given, "用户：I like tea") != 1 || !strings.Contains(second, "助手：Done") || strings.Contains(second, "write it down") {
		t.Errorf("dsh was given %s", given)
	}
}

func TestLegacyReviewDoesNotJoinAcrossASilentToolCall(t *testing.T) {
	s := newServer(t)
	s.tasks.mu.Lock()
	s.tasks.cfg.Approve = true
	s.tasks.mu.Unlock()
	chat := []line{{9, "user", "杭州"}, {12, "user", "整理乙表"}}
	s.send(order{Type: "start_review", ID: "t1", Conversation: "fresh", Chat: chat})
	if n := s.next("end"); n.State != "failed" || !strings.Contains(n.Text, "本次未开始") {
		t.Fatal(n)
	}
	chat[1].At = 10
	s.send(order{Type: "start_review", ID: "t2", Conversation: "fresh", Chat: chat})
	if n := s.next("review"); n.Text != "杭州\n整理乙表" {
		t.Fatal(n)
	}
}

func TestDetachedAnswerIsOnlyBackground(t *testing.T) {
	talk := talk{given: -1}
	chat := []line{{9, "user", "杭州"}, {12, "user", "整理乙表"}, {12, "user", "只留两列"}}
	words, background := talk.words(order{Chat: chat[1:], PriorChat: chat[:1]})
	if words != "整理乙表\n只留两列" || !strings.Contains(background, "用户：杭州") {
		t.Fatalf("request %q, background %q", words, background)
	}
}

func TestRequestIsTheUsersLastWords(t *testing.T) {
	for name, one := range map[string]struct {
		talk       talk
		chat       []line
		words, way string // what comes before the words
	}{
		// Words that came too late for one task begin the next.
		"something was said since": {talk{given: -1}, []line{{1, "user", "再加一条买牛奶"}, {2, "assistant", "好"}, {3, "assistant", "待办文件已建好"}},
			"再加一条买牛奶", "助手：好\n助手：待办文件已建好\n"},
		"a pause cut them in two": {talk{given: -1}, []line{{1, "user", "你好"}, {2, "assistant", "你好"}, {3, "user", "帮我建一个文件"}, {4, "user", "里面写买牛奶"}},
			"帮我建一个文件\n里面写买牛奶", "用户：你好\n助手：你好\n"},
		"dsh had the words before": {talk{given: 1, told: []string{"用英文写"}}, []line{{1, "user", "写一首诗"}, {2, "user", "用英文写"}, {3, "user", "再写一首"}},
			"再写一首", ""},
	} {
		words, background := one.talk.words(order{Task: "the task", Chat: one.chat})
		if words != one.words || !strings.Contains(background, one.way) || one.way == "" && background != "" || strings.Contains(background, words) {
			t.Errorf("%s: %q after %q", name, words, background)
		}
	}
}

func TestWordsToATask(t *testing.T) {
	s := newServer(t)
	s.start("t1", "work")
	s.works()
	s.start("t1", "work")      // sent again: known
	s.start("t2", "something") // dsh has its hands full
	if n := s.next("end"); n.ID != "t2" || n.State != "refused" {
		t.Errorf("%+v", n)
	}
	s.send(order{Type: "say", ID: "t1", Text: "in English"})
	if n := s.next("progress"); n.Text != "all right" || !n.Reply {
		t.Errorf("%+v", n)
	}
	if n := s.next("end"); n.ID != "t1" || n.Text != "did: in English" {
		t.Errorf("%+v", n)
	}
}

func TestAnswerWithTaskWideChanges(t *testing.T) {
	s := newServer(t)
	s.start("t1", "ask")
	n := s.next("ask")
	const said = "杭州\n[用户等候期间补充的要求]\n第二项旅行计划用英文写。"
	s.send(order{Type: "answer", ID: "t1", Question: n.Question, Text: said})
	if n := s.next("end"); n.Text != "you wrote: 杭州"+changeHeader+"当前任务的整份旅行计划用英文写。"+withChanges {
		t.Errorf("wrong combined answer %q", n.Text)
	}
}

func TestKeepLocalChanges(t *testing.T) {
	for _, change := range []string{"第二项旅行计划请只改第二行。", "第二项报告用英文写第二段。", "只把第二行用英文写。", "第二项用英文，第三项用中文。", "第二项旅行计划的第二行改成英文。", "不要改动原文。"} {
		if got := answerWithChanges("杭州", change); got != "杭州"+changeHeader+change+withChanges {
			t.Errorf("lost a constraint: %q", got)
		}
	}
}

func TestSkipNonCreationRequests(t *testing.T) {
	dir := t.TempDir()
	for _, text := range []string{"请不要新建文件，只告诉我有几行。", "帮我统计，不要把结果写进一个新文件。", "请解释如何创建文件。", "帮我看一下新建的文件。", "请列出刚创建的文件。", "请先别创建文件。", "请不要写进一个新文件。", "请问如何新建文件？"} {
		if unconfirmedFile(dir, harness.Snapshot{Words: []string{text}, State: harness.Waiting, Result: "共三行。"}) {
			t.Errorf("not a creation request: %q", text)
		}
	}
	for _, text := range []string{"帮我新建一份旅行计划文件。先问我去哪座城市。", "请创建一个文件，不要修改原文件。", "帮我统计行数，把行数写进一个新文件，不要动原件。"} {
		if !unconfirmedFile(dir, harness.Snapshot{Words: []string{text}, State: harness.Waiting, Result: "已经写好了。"}) {
			t.Errorf("missed creation request: %q", text)
		}
	}
}

func TestNewFileNeedsEvidence(t *testing.T) {
	dir := t.TempDir()
	now := harness.Snapshot{Words: []string{"帮我新建一份旅行计划文件。先问我去哪座城市。"}, State: harness.Waiting, Result: "已经写好了。"}
	tasks := newTasks(harness.Config{Dir: dir})
	one := &task{talk: &talk{}, started: time.Now()}
	tasks.rest(one, now)
	if one.end.State != "incomplete" || !strings.Contains(one.end.Text, "无法确认") {
		t.Fatal(one.end)
	}
	now.Steps = []harness.Step{{Tool: "write", Done: true, Input: `{"file_path":"plan.txt"}`}}
	if !unconfirmedFile(dir, now) {
		t.Fatal("missing file")
	}
	if err := os.WriteFile(filepath.Join(dir, "plan.txt"), []byte("test"), 0600); err != nil {
		t.Fatal(err)
	}
	if unconfirmedFile(dir, now) {
		t.Fatal("existing output")
	}
	now.Steps[0].Failed = true
	if !unconfirmedFile(dir, now) {
		t.Fatal("failed step")
	}
	now.Words = []string{"帮我读一下文件。"}
	if unconfirmedFile(dir, now) {
		t.Fatal("read request")
	}
}

func TestQuestionIsAnsweredAloud(t *testing.T) {
	for said, want := range map[string]string{"Rome": "you chose: Rome", "not Paris, take Rome": "you wrote: not Paris, take Rome" + inTheirWords} {
		s := newServer(t)
		s.start("t1", "ask")
		n := s.next("ask")
		if n.Text != "Which city?" || strings.Join(n.Options, ",") != "Paris,Rome" {
			t.Errorf("%+v", n)
		}
		s.send(order{Type: "answer", ID: "t1", Question: n.Question, Text: said})
		if n := s.next("end"); n.Text != want {
			t.Errorf("%+v", n)
		}
	}
}

func TestStopReportsBackgroundExit(t *testing.T) {
	s := newServer(t)
	s.start("t1", "serve hold")
	s.next("progress")
	s.send(order{Type: "stop", ID: "t1"})
	if n := s.next("end"); n.State != "stopped" || n.Text != "这次启动的后台进程也停了。" || n.Cleanup == nil || n.Cleanup.Done != 0 {
		t.Errorf("missing process status: %+v", n)
	}
}

func TestStopIncludesThePlanWhenProcessesExited(t *testing.T) {
	s := newTasks(harness.Config{Dir: t.TempDir()})
	one := &task{talk: &talk{}}
	s.rest(one, harness.Snapshot{
		State: harness.Stopped, StoppedProcesses: true,
		Todos: []harness.Todo{{Status: "completed"}, {}, {}},
	})
	if n := one.end; n.Cleanup == nil || *n.Cleanup != (stoppedPlan{Done: 1, Total: 3}) || n.Text != "计划共 3 步，已完成 1 步。这次启动的后台进程也停了。" {
		t.Errorf("incomplete stop report: %+v", n)
	}
}

func TestStopAndTheNextTask(t *testing.T) {
	s := newServer(t)
	s.start("t1", "planned")
	s.works()
	s.send(order{Type: "stop", ID: "t1"})
	s.start("t2", "work")                                               // while it stops
	s.send(order{Type: "say", ID: "t2", Mid: "m1", Text: "in English"}) // before it begins
	if n := s.next("end"); n.ID != "t1" || n.State != "stopped" || n.Text != "计划共 3 步，已完成 1 步。" || n.Cleanup != nil {
		t.Errorf("%+v", n)
	}
	if n := s.next("got"); n.Taken != nil {
		t.Errorf("%+v", n)
	}
	if n := s.next("end"); n.ID != "t2" || n.Text != "did: in English" {
		t.Errorf("%+v", n)
	}
	// Words right behind the start are in time too.
	s.tasks.take(order{Type: "start", ID: "t3", Conversation: "c", Task: "work"})
	s.tasks.take(order{Type: "say", ID: "t3", Mid: "m2", Text: "in French"})
	if n := s.next("got"); n.Taken != nil {
		t.Errorf("%+v", n)
	}
	if n := s.next("end"); n.ID != "t3" || n.Text != "did: in French" {
		t.Errorf("%+v", n)
	}
}

func TestEndIsToldUntilTheServerHasIt(t *testing.T) {
	s := newServer(t)
	s.start("t1", "work")
	s.works()
	_ = s.conn.CloseNow() // the network goes; dsh works on
	s.tasks.take(order{Type: "say", ID: "t1", Text: "in English"})
	s.conn = <-s.conns
	if n := s.next("end"); n.ID != "t1" || n.Text != "did: in English" {
		t.Errorf("%+v", n)
	}
	_ = s.conn.CloseNow() // before the ack
	s.conn = <-s.conns
	if n := s.next("end"); n.ID != "t1" {
		t.Errorf("%+v", n)
	}
	s.send(order{Type: "ack", ID: "t1"})
	s.start("t2", "hello")
	if n := s.next("end"); n.ID != "t2" {
		t.Errorf("%+v", n)
	}
	_ = s.conn.CloseNow()
	s.conn = <-s.conns
	if n := s.next("end"); n.ID != "t2" {
		t.Errorf("an end the server had came again: %+v", n)
	}
}

func TestLastLineComesAgain(t *testing.T) {
	s := newServer(t)
	s.start("t1", "work")
	s.works()
	_ = s.conn.CloseNow()
	s.conn = <-s.conns
	s.works()
}

func TestCommandInTheBackground(t *testing.T) {
	s := newServer(t)
	s.start("t1", "background")
	for n := s.next("progress"); !n.Reply; n = s.next("progress") {
		if n.Text != "it builds" {
			t.Errorf("%+v", n)
		}
	}
	if n := s.next("end"); n.State != "waiting" || n.Text != "did: the build ended" {
		t.Errorf("%+v", n)
	}
}

func TestOrderSentAgainIsDoneOnce(t *testing.T) {
	for _, one := range []struct {
		task  string
		order order
		end   string
		words int // that dsh was told, with the task
	}{
		{"work", order{Type: "say", Text: "in English"}, "did: in English", 2},
		{"ask", order{Type: "answer", Text: "Rome"}, "you chose: Rome", 1},
		{"work", order{Type: "stop"}, "", 1},
	} {
		s := newServer(t)
		s.start("t1", one.task)
		if one.task == "ask" {
			one.order.Question = s.next("ask").Question
		} else {
			s.works()
		}
		one.order.ID, one.order.Mid = "t1", "m1"
		for range 2 {
			s.send(one.order)
		}
		for range 2 {
			if n := s.next("got"); n.Mid != "m1" || n.Taken != nil {
				t.Errorf("%s: %+v", one.order.Type, n)
			}
		}
		_ = s.conn.CloseNow() // an end that came before the second got comes again
		s.conn = <-s.conns
		if n := s.next("end"); n.Text != one.end {
			t.Errorf("%s: %+v", one.order.Type, n)
		}
		if words := s.tasks.talks["c"].dsh.Snapshot().Words; len(words) != one.words {
			t.Errorf("%s: dsh was told %q", one.order.Type, words)
		}
	}
}

func TestEarlierSpeechCannotAnswerANewQuestion(t *testing.T) {
	s := newServer(t)
	s.start("t1", "ask")
	q := s.next("ask").Question
	s.send(order{ID: "t1", Mid: "early", Type: "say", Text: "How is the first task going?"})
	if got := s.next("got"); got.Taken == nil || *got.Taken {
		t.Fatal("accepted speech sent before the question")
	}
	s.send(order{ID: "t1", Type: "answer", Question: q, Text: "Paris"})
	if end := s.next("end"); end.Text != "you chose: Paris" {
		t.Fatalf("lost the user's answer: %+v", end)
	}
}

func TestStaleAnswerIsNotSentAsANewInstruction(t *testing.T) {
	s := newServer(t)
	s.start("t1", "ask")
	q := s.next("ask").Question
	for _, id := range []string{"old.0", "1.99"} {
		s.send(order{ID: "t1", Mid: id, Type: "answer", Question: id, Text: "Rome"})
		if got := s.next("got"); got.Taken == nil || *got.Taken {
			t.Fatalf("accepted stale answer %s", id)
		}
	}
	s.send(order{ID: "t1", Type: "answer", Question: q, Text: "Paris"})
	if end := s.next("end"); end.Text != "you chose: Paris" {
		t.Errorf("valid answer lost: %+v", end)
	}
}

// Words that come too late for dsh are not taken, and the server hears so,
// the same when it sends them again.
func TestWordsTooLate(t *testing.T) {
	for _, kind := range []string{"say", "answer"} {
		for _, when := range []string{"over", "being stopped", "unknown"} {
			s := newServer(t)
			s.start("t1", "work")
			s.works()
			late := order{Type: kind, ID: "t1", Mid: "m1", Text: "in English", Question: "1.0"}
			switch when {
			case "over":
				inTime := order{Type: "say", ID: "t1", Mid: "m0", Text: "in French"}
				s.tasks.take(inTime)
				s.next("end")
				s.tasks.take(inTime) // sent again: it was taken then
				if n := s.next("got"); n.Mid != "m0" || n.Taken != nil {
					t.Errorf("%s: %+v", kind, n)
				}
			case "being stopped":
				s.tasks.stop("t1")
			case "unknown":
				late.ID = "t0"
			}
			s.tasks.take(late)
			for range 2 { // sent again once it is over
				if n := s.next("got"); n.Mid != "m1" || n.Taken == nil || *n.Taken {
					t.Errorf("%s, %s: %+v", when, kind, n)
				}
				if when == "being stopped" {
					s.next("end")
					when = "stopped"
				}
				s.tasks.take(late)
			}
			if words := s.tasks.talks["c"].dsh.Snapshot().Words; strings.Contains(strings.Join(words, "\n"), "in English") {
				t.Errorf("%s, %s: dsh was told %q", when, kind, words)
			}
		}
	}
}

// Of what dsh says while it waits for a command the user hears the first
// at once, and not every word.
func TestWordsWhileACommandRuns(t *testing.T) {
	out := make(chan news, 8)
	s := newTasks(harness.Config{Dir: t.TempDir()})
	s.out = out
	one := &task{shown: shown{ID: "t1"}}
	now := harness.Snapshot{State: harness.Working, Background: 1}
	for i, text := range []string{"it runs", "still at it", "nearly"} {
		now.Said = append(now.Said, harness.Said{Text: text})
		s.tell(one, now)
		if n := <-out; n.Text != text || n.Reply != (i == 0) {
			t.Errorf("%+v", n)
		}
	}
	if len(out) > 0 {
		t.Errorf("told twice: %+v", <-out)
	}
}

type lines chan string

func (l lines) Write(b []byte) (int, error) {
	l <- string(b)
	return len(b), nil
}

func TestBackupFailureIsSpokenWithoutPaths(t *testing.T) {
	s := newServer(t)
	s.tasks.mu.Lock()
	s.tasks.cfg.BackupDir = filepath.Join(s.tasks.cfg.Dir, "private")
	s.tasks.mu.Unlock()
	s.start("t1", "work")
	if n := s.next("end"); n.State != "failed" || n.Text != why[harness.ReasonBackup] || n.Text == "" {
		t.Errorf("%+v", n)
	}
}

func TestFailureIsLoggedWithoutTheUsersWords(t *testing.T) {
	s := newServer(t)
	logged := make(lines, 8)
	log.SetOutput(logged)
	defer log.SetOutput(os.Stderr)
	s.start("t1", "fail 503 secret")
	if n := s.next("end"); n.State != "failed" {
		t.Errorf("%+v", n)
	}
	for one := range logged {
		if strings.Contains(one, "task failed") {
			if !strings.Contains(one, string(harness.ReasonBusy)) || !strings.Contains(one, "in dsh's words") || strings.Contains(one, "secret") {
				t.Error(one)
			}
			return
		}
	}
}

func TestTaskOfABridgeBefore(t *testing.T) {
	s := newServer(t)
	for _, kind := range []string{"say", "running"} {
		s.send(order{Type: kind, ID: "t0", Text: "how far?"})
		if n := s.next("end"); n.ID != "t0" || n.State != "failed" || !strings.Contains(n.Text, "无法确认") || !strings.Contains(n.Text, "检查") {
			t.Errorf("%s: %+v", kind, n)
		}
	}
	s.start("t1", "work")
	s.works()
	s.send(order{Type: "running", ID: "t1"}) // known: it goes on
	s.send(order{Type: "say", ID: "t1", Text: "in English"})
	if n := s.next("end"); n.ID != "t1" || n.Text != "did: in English" {
		t.Errorf("%+v", n)
	}
}

func TestPage(t *testing.T) {
	s := newServer(t)
	page := httptest.NewServer(s.tasks.page())
	defer page.Close()
	events, err := http.Get(page.URL + "/tasks/events")
	if err != nil {
		t.Fatal(err)
	}
	defer events.Body.Close()
	var now struct {
		Connected bool
		Tasks     []shown
	}
	from := json.NewDecoder(dataOf{events.Body})
	see := func(what string, ok func() bool) {
		t.Helper()
		for !ok() {
			now.Tasks = nil
			if err := from.Decode(&now); err != nil {
				t.Fatalf("never %s: %v", what, err)
			}
		}
	}
	see("connected", func() bool { return now.Connected })
	s.start("t1", "work")
	see("working", func() bool { return len(now.Tasks) == 1 && now.Tasks[0].State == "working" })
	if now.Tasks[0].Title != "the task" {
		t.Errorf("%+v", now.Tasks[0])
	}
	post := func(origin, host string) int {
		r, _ := http.NewRequest("POST", page.URL+"/tasks/t1/stop", nil)
		if origin != "" {
			r.Header.Set("Origin", origin)
		}
		if host != "" {
			r.Host = host
		}
		answer, err := http.DefaultClient.Do(r)
		if err != nil {
			t.Fatal(err)
		}
		answer.Body.Close()
		return answer.StatusCode
	}
	if a, b := post("http://elsewhere.example", ""), post("", "elsewhere.example:8801"); a != 403 || b != 403 {
		t.Errorf("another page was let in: %d, %d", a, b)
	}
	if got := post("http://127.0.0.1:8799", ""); got != 204 {
		t.Errorf("our page: %d", got)
	}
	see("stopped", func() bool { return now.Tasks[0].State == "stopped" })
	if one := now.Tasks[0]; one.Line != "" {
		t.Errorf("%+v", one)
	}
}

// dataOf is a stream of events without all that is not data.
type dataOf struct {
	r interface{ Read([]byte) (int, error) }
}

func (d dataOf) Read(p []byte) (int, error) {
	n, err := d.r.Read(p)
	text := strings.NewReplacer("data: ", "      ", ":\n\n", " \n\n").Replace(string(p[:n]))
	return copy(p, text), err
}

// The bridge discovers this bundle, but signature verification must reject it.
func desktopFixture(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	contents := filepath.Join(dir, "DeepSeek Harness.app", "Contents")
	bin := filepath.Join(contents, "Resources/runtime/cli/bin/dsh")
	if err := os.MkdirAll(filepath.Dir(bin), 0o755); err != nil {
		t.Fatal(err)
	}
	plist := "<plist><dict><key>CFBundleShortVersionString</key><string>" + harness.DesktopVersion + "</string></dict></plist>"
	if err := os.WriteFile(filepath.Join(contents, "Info.plist"), []byte(plist), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(bin, nil, 0o700); err != nil {
		t.Fatal(err)
	}
	return dir
}

// A closed terminal window is an end like the others, so that dsh is ended
// too.
func TestEndsWithTheTerminal(t *testing.T) {
	came := make(chan bool, 1)
	far := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if c, err := websocket.Accept(w, r, nil); err == nil {
			came <- true
			_, _, _ = c.Read(context.Background())
		}
	}))
	defer far.Close()
	address := filepath.Join(t.TempDir(), "address")
	if err := os.WriteFile(address, []byte(far.URL), 0o600); err != nil {
		t.Fatal(err)
	}
	bridge := exec.Command(os.Args[0], "-address", address, "-dir", t.TempDir(), "-home", t.TempDir(), "-listen", "127.0.0.1:0")
	var said strings.Builder
	bridge.Stderr = &said
	bridge.Env = append(os.Environ(), asBridge+"="+desktopFixture(t))
	if err := bridge.Start(); err != nil {
		t.Fatal(err)
	}
	ended := make(chan error, 1)
	go func() { ended <- bridge.Wait() }()
	select {
	case <-came:
	case err := <-ended:
		t.Fatalf("it did not connect: %v", err)
	}
	_ = bridge.Process.Signal(syscall.SIGHUP)
	if err := <-ended; err != nil {
		t.Errorf("it did not end by itself: %v", err)
	}
	if !strings.Contains(said.String(), "-confine keeps it") || !strings.Contains(said.String(), "sent to DeepSeek") {
		t.Errorf("it said only %q", said.String())
	}
}

func TestClosedGetsABareEnvironment(t *testing.T) {
	for _, confine := range []bool{false, true} {
		if cfg, err := config(t.TempDir(), t.TempDir(), confine, desktopFixture(t)); err != nil || cfg.Verify == nil || cfg.Verify(t.Context(), cfg.Command[len(cfg.Command)-1]) != harness.ErrDesktopInvalid || cfg.Bare != confine || (len(cfg.Command) > 1) != confine {
			t.Errorf("confine %v: %+v, %v", confine, cfg, err)
		}
	}
}

func TestClosedNeverHoldsTheHomeFolder(t *testing.T) {
	user := t.TempDir()
	t.Setenv("HOME", user)
	in := filepath.Join(user, "tasks")
	if err := os.Mkdir(in, 0o755); err != nil {
		t.Fatal(err)
	}
	for _, one := range []struct {
		dir, home string
		confine   bool
		ok        bool
	}{
		{in, in, true, true}, {user, in, true, false}, {"/", in, true, false}, {filepath.Dir(user), in, true, false},
		{in, user, true, false}, {user, in, false, true},
	} {
		if _, err := config(one.dir, one.home, one.confine, desktopFixture(t)); (err == nil) != one.ok {
			t.Errorf("%+v: %v", one, err)
		}
	}
}

func TestClosed(t *testing.T) {
	user, _ := os.UserHomeDir()
	dir, err := os.MkdirTemp(user, ".bridge-test-")
	if err != nil {
		t.Skip(err)
	}
	defer os.RemoveAll(dir)
	box := closed(dir, "/usr/lib", "/usr/share")
	can := func(command string) bool {
		c := exec.Command(box[0], append(box[1:], "/bin/sh", "-c", command)...)
		c.Dir = dir
		return c.Run() == nil
	}
	for command, want := range map[string]bool{
		"echo a > a.txt && cat a.txt":         true,
		"ls '" + user + "'":                   false,
		"ls ../*":                             false,
		"touch '" + user + "/.bridge-test-x'": false,
		"/usr/bin/osascript -e 1":             false,
	} {
		if can(command) != want {
			t.Errorf("%s: %v", command, !want)
		}
	}
}

// opener opens the app A.app beside it without /usr/bin/open.
const opener = `import ctypes, os, sys
cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
cs = ctypes.CDLL("/System/Library/Frameworks/CoreServices.framework/CoreServices")
make = cf.CFURLCreateFromFileSystemRepresentation
make.restype, make.argtypes = ctypes.c_void_p, [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_long, ctypes.c_bool]
cs.LSOpenCFURLRef.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
app = os.path.abspath("A.app").encode()
sys.exit(1 if cs.LSOpenCFURLRef(make(None, app, len(app), True), None) else 0)`

func TestClosedOpensNoApp(t *testing.T) {
	dir, err := filepath.EvalSymlinks(t.TempDir())
	if err != nil {
		t.Fatal(err)
	}
	program := filepath.Join(dir, "A.app/Contents/MacOS/a")
	about := `<plist version="1.0"><dict><key>CFBundleExecutable</key><string>a</string><key>CFBundlePackageType</key><string>APPL</string><key>LSBackgroundOnly</key><true/></dict></plist>`
	if err := errors.Join(os.MkdirAll(filepath.Dir(program), 0o755), os.WriteFile(program, []byte("#!/bin/sh\n"), 0o755),
		os.WriteFile(filepath.Join(dir, "A.app/Contents/Info.plist"), []byte(about), 0o644)); err != nil {
		t.Fatal(err)
	}
	opens := func(command ...string) bool {
		c := exec.Command(command[0], append(command[1:], "/usr/bin/python3", "-c", opener)...)
		c.Dir = dir
		return c.Run() == nil
	}
	if !opens("/usr/bin/env") {
		t.Skip("no app can be opened here at all")
	}
	if opens(closed(dir, "/usr/lib", "/usr/share")...) {
		t.Error("an app was opened out of the sandbox")
	}
}

func TestAddress(t *testing.T) {
	for address, ok := range map[string]bool{
		"https://far.example/secret\n": true, "wss://far.example/secret/": true,
		"http://127.0.0.1:8799/secret": true, "ws://localhost/secret": true, "http://[::1]:80/secret": true,
		"http://far.example/secret": false, "ws://far.example/secret": false, "http://127.0.0.1.far.example/secret": false,
		"far.example/secret": false, "https://far.example/secret%zz": false, "": false,
	} {
		u, err := parse(address)
		if (err == nil) != ok || err != nil && strings.Contains(err.Error(), "secret") || ok && u.Path != "/secret/tasks" {
			t.Errorf("%q: %v, %v", address, u, err)
		}
	}
}

func TestConnectionStaysWithNothingToSay(t *testing.T) {
	was := pingEvery
	pingEvery = 50 * time.Millisecond
	s := newServer(t)
	t.Cleanup(func() { pingEvery = was })     // after newServer's
	go s.conn.CloseRead(context.Background()) // it answers the pings
	select {
	case <-s.conns:
		t.Error("it connected again")
	case <-time.After(retryEvery + time.Second):
	}
}

func TestLocalCodeKeepsAbsolutePaths(t *testing.T) {
	dir := t.TempDir()
	s := newTasks(harness.Config{Dir: dir})
	one := &task{shown: shown{ID: "code"}}
	code := fmt.Sprintf("```python\nprint(%q)\n```", dir+"/file")
	s.finish(one, "waiting", dir+"/file", code, nil)
	if one.Shown != code || !one.end.Shown || one.end.Text != "file" {
		t.Fatalf("local code %q, server result %+v", one.Shown, one.end)
	}
}

func TestOnlyOldAcknowledgedResultsLeaveThePage(t *testing.T) {
	s := newServer(t)
	for _, id := range []string{"old", "recent", "unconfirmed"} {
		s.start(id, "make a note")
		if end := s.next("end"); end.ID != id {
			t.Fatalf("unexpected result: %+v", end)
		}
		if id != "unconfirmed" {
			s.tasks.take(order{Type: "ack", ID: id})
		}
	}
	s.tasks.mu.Lock()
	s.tasks.all["old"].acked = time.Now().Add(-2 * time.Minute)
	s.tasks.mu.Unlock()
	s.start("next", "make another note")
	s.next("end")
	state, _ := s.tasks.state()
	list := state.(map[string]any)["tasks"].([]shown)
	if len(list) != 3 || list[0].ID != "recent" || list[1].ID != "unconfirmed" || list[2].ID != "next" {
		t.Fatalf("unexpected results: %+v", list)
	}
}
