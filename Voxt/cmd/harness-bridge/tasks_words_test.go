package main

import (
	"strings"
	"testing"
)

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
