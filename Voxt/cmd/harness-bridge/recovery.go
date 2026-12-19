package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"os"
	"path/filepath"
	"regexp"
	"syscall"

	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

// A voice server that survived a bridge restart can reconcile a running ID.
// Never store the user's text, tool arguments, questions or approval keys.
type checkpoint struct {
	Conversation       [32]byte
	Session            string
	End                string `json:",omitempty"`
	Given, Done, Total int
	previous           string // source of a recovered record, never supplied by the file
}

func (t *tasks) checkpointPath(id string) string {
	key := sha256.Sum256([]byte(t.cfg.Dir + "\x00" + id))
	return filepath.Join(t.cfg.Home, fmt.Sprintf(".voice-%x.json", key))
}

func (t *tasks) checkpoint(one *task, now harness.Snapshot) {
	if !t.cfg.Approve || now.ID == "" || !now.State.Busy() || now.State == harness.Stopping {
		return
	}
	next := checkpoint{Conversation: one.talk.key, Session: now.ID, Given: one.talk.given, Done: now.CompletedTodos(), Total: len(now.Todos)}
	t.persist(one, next)
}

func (t *tasks) persist(one *task, next checkpoint) {
	if !t.cfg.Approve || t.cfg.Home == "" || next == one.saved {
		return
	}
	data, _ := json.Marshal(next)
	f, err := os.CreateTemp(t.cfg.Home, ".voice-*")
	if err == nil {
		defer os.Remove(f.Name())
		_, err = f.Write(data)
		if closeErr := f.Close(); err == nil {
			err = closeErr
		}
		if err == nil {
			err = os.Rename(f.Name(), t.checkpointPath(one.ID))
		}
	}
	if err != nil {
		log.Print("could not save progress for bridge restart")
		return
	}
	if prior, ok := t.recoveries[one.talk.key]; ok && next.End == "" {
		_ = os.Remove(t.checkpointPath(prior.previous))
		delete(t.recoveries, one.talk.key)
	}
	one.saved = next
}

var sessionName = regexp.MustCompile(`^voxt-[A-Z2-7]{26}$`)

func (t *tasks) load(id string) (checkpoint, bool) {
	if t.cfg.Home == "" {
		return checkpoint{}, false
	}
	path := t.checkpointPath(id)
	f, err := os.OpenFile(path, os.O_RDONLY|syscall.O_NOFOLLOW|syscall.O_NONBLOCK, 0)
	if err != nil {
		return checkpoint{}, false
	}
	defer f.Close()
	var saved checkpoint
	info, err := f.Stat()
	if err != nil || !info.Mode().IsRegular() || info.Mode().Perm()&0077 != 0 || info.Size() > 1024 ||
		json.NewDecoder(io.LimitReader(f, 1024)).Decode(&saved) != nil {
		return checkpoint{}, false
	}
	saved.previous = id
	return saved, true
}

// Once the server has acknowledged the interruption it won't ask about that ID again.
func resumeKey(key [32]byte) string {
	return fmt.Sprintf("resume:%x", key)
}

func (t *tasks) acknowledge(id string) {
	if !t.cfg.Approve || t.cfg.Home == "" {
		return
	}
	for key, saved := range t.recoveries {
		if saved.previous == id {
			target := resumeKey(key)
			if os.Rename(t.checkpointPath(id), t.checkpointPath(target)) == nil {
				saved.previous = target
				t.recoveries[key] = saved
			}
			return
		}
	}
	_ = os.Remove(t.checkpointPath(id))
}

func (t *tasks) recovery(key [32]byte) checkpoint {
	if saved, ok := t.recoveries[key]; ok {
		return saved
	}
	if t.cfg.Approve {
		if saved, ok := t.load(resumeKey(key)); ok && saved.Conversation == key && saved.End == "" && sessionName.MatchString(saved.Session) {
			t.recoveries[key] = saved
			return saved
		}
	}
	return checkpoint{}
}

// Only offer the original session to the same conversation. A new request still needs readback and a local click.
func (t *tasks) interrupted(id string) bool {
	if !t.cfg.Approve {
		return false
	}
	saved, ok := t.load(id)
	if !ok {
		return false
	}
	if saved.End != "" {
		text := "上次任务未完成，请核对文件。"
		switch saved.End {
		case "waiting":
			text = "上次任务已经结束，具体结果未保留，请核对文件。"
		case "stopped":
			text = "上次任务已停止，请核对文件。"
		case "incomplete", "failed", "refused":
		default:
			return false
		}
		t.send(news{Type: "end", ID: id, State: saved.End, Text: text})
		return true
	}
	if !sessionName.MatchString(saved.Session) {
		return false
	}
	t.recoveries[saved.Conversation] = saved
	text := "电脑上的程序重启了，任务结果还没确认。"
	if saved.Total > 0 {
		text += fmt.Sprintf("上次记录时，计划的 %d 步已完成 %d 步。", saved.Total, saved.Done)
	}
	t.send(news{Type: "end", ID: id, State: "incomplete", Text: text + "请先核对文件，再决定是否继续。"})
	return true
}

func (t *tasks) openConversation(conversation string) *talk {
	key := sha256.Sum256([]byte(conversation))
	cfg := t.cfg
	saved := t.recovery(key)
	if cfg.Approve && saved.Session != "" {
		cfg.ID = saved.Session
	}
	talk := t.open(cfg)
	talk.key, talk.given = key, saved.Given
	return talk
}

func (t *tasks) saveOnClose(current *task) {
	if current.pending == nil && t.cfg.Approve {
		now := current.talk.dsh.Snapshot()
		if now.State.Busy() {
			t.checkpoint(current, now)
		} else {
			t.rest(current, now)
		}
	}
}

func (t *tasks) warnOnRecovery(one *task) {
	if one.Review != nil && t.recoveries[one.talk.key].Session != "" {
		one.recovering = true
		one.Review.Prompt = "上次任务的结果未确认。请先核对文件。点击开始后，助手会在原会话中处理这条新要求。\n\n" + one.Title
	}
}
