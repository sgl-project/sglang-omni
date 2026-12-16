package main

import (
	"context"
	"crypto/rand"
	"strings"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// The local page gets a one-time key. Neither the conversation nor dsh sees it.
type review struct {
	Key    string `json:"key"`
	Prompt string `json:"prompt"`
	Tool   string `json:"tool,omitempty"`
	Ready  bool   `json:"ready"`
}

// Read back the same words that start will deliver, without advancing the chat cursor.
func (t *tasks) preview(one *task, o order) {
	// An old server can put a silent answer and the next request in one
	// run of user lines. A gap can hide a tool call. Do not guess the split.
	if o.Type == "start_review" && o.PriorChat == nil {
		end := len(o.Chat)
		for end > 0 && o.Chat[end-1].Role != "user" {
			end--
		}
		for i := end - 1; i > 0 && o.Chat[i-1].Role == "user"; i-- {
			if o.Chat[i].At > o.Chat[i-1].At+1 && !one.talk.knows(o.Chat[i-1]) {
				t.finish(one, string(harness.Failed), "无法分清上个回答和新要求，本次未开始。请将服务器和电脑上的桥接程序更新到同一版本，再重新说一次。", "", nil)
				return
			}
		}
	}
	preview := *one.talk
	words, _ := preview.words(o)
	one.pending = &o
	one.Title, one.State = words, "review"
	one.Review = &review{Key: rand.Text(), Prompt: words}
	one.talk.now = one
	t.selectVoice(one.ID)
	t.send(news{Type: "review", ID: one.ID, Text: words})
}

func (t *tasks) selectVoice(id string) {
	for _, one := range t.all {
		if one.talk.now == one {
			one.Voice = "other"
			if one.ID == id {
				one.Voice = "here"
			}
		}
	}
}

func (t *tasks) decide(id, key, action string) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	one := t.all[id]
	if one == nil || one.talk.now != one || one.Review == nil || one.Review.Key != key {
		return false
	}
	defer t.touch()
	if one.pending != nil {
		switch action {
		case "repeat":
			if t.out == nil || one.Review.Ready {
				return false
			}
			t.send(news{Type: "review", ID: one.ID, Text: one.Title})
		case "start":
			if !one.Review.Ready {
				return false
			}
			o := *one.pending
			one.pending, one.Review = nil, nil
			one.State = string(harness.Working)
			t.begin(one, o)
			t.send(news{Type: "accepted", ID: one.ID})
		default:
			return false
		}
		return true
	}
	if action != "allow" && action != "deny" || len(one.ask.Questions) > 0 || one.ask.ID == "" || action == "allow" && !one.Review.Ready {
		return false
	}
	if err := one.talk.dsh.Allow(one.ask.ID, action == "allow"); err != nil {
		return false
	}
	one.Review = nil
	return true
}

// A change of voice focus is effective only after the server acknowledges it.
func (t *tasks) selectTask(id, action string) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	one := t.all[id]
	if one == nil || one.talk.now != one || one.pending != nil || !t.cfg.Approve || t.out == nil ||
		(action == "detach" && one.Voice != "here") || (action == "focus" && one.Voice != "other") {
		return false
	}
	select {
	case t.out <- news{Type: action, ID: id}:
		return true
	default:
		return false
	}
}

func (t *tasks) waitForVoice(ctx context.Context, id, action string) bool {
	ctx, cancel := context.WithTimeout(ctx, 3*time.Second)
	defer cancel()
	for {
		t.mu.Lock()
		one, changed := t.all[id], t.changed
		live := one != nil && one.talk.now == one && t.out != nil
		ready := live && (one.Voice == "here") == (action == "focus")
		t.mu.Unlock()
		if !live || ready {
			return ready
		}
		select {
		case <-ctx.Done():
			return false
		case <-changed:
		}
	}
}

func (t *tasks) permission(one *task) {
	step := one.ask.Step
	// Show the whole input. A short detail could omit later commands.
	complete := step.Tool != "" && strings.TrimSpace(step.Input) != ""
	one.Review = &review{Key: rand.Text(), Tool: step.Tool, Prompt: step.Input, Ready: complete}
	one.Question, one.Options = "", []string{}
	t.touch()
}
