package main

import (
	"net/mail"
	"net/url"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Edits belong to the current result only, never to a pending approval.
// Keep them out of the model transcript and the saved task.
type taskMailEdit struct {
	id, source string
	turn       time.Time
	revision   uint64
	draft      taskMailDraft
	editing    bool
	recovered  bool
}

func (item *taskItem) currentMail() *taskMailEdit {
	e := item.mailEdit
	if e != nil && e.id == item.id && e.source == item.snap.Result && item.snap.Started.Equal(e.turn) && (taskGives(item.snap) && !e.recovered || e.recovered && recoverableMailState(item.snap.State)) {
		return e
	}
	return nil
}

func recoverableMailState(s harness.State) bool {
	return s == harness.Failed || s == harness.Stopped || s == taskInterrupted
}

// Hold only a local edit while a follow-up runs. Anchor it to the failed
// turn before displaying it, so delayed callbacks from the old card cannot
// mutate it. A new successful result always supersedes the previous draft.
func (item *taskItem) keepMailEdit() {
	e := item.mailEdit
	if e == nil || item.currentMail() != nil {
		return
	}
	if item.snap.State.Busy() {
		return
	}
	if e.id == item.id && recoverableMailState(item.snap.State) {
		next := *e
		next.turn, next.source, next.recovered = item.snap.Started, item.snap.Result, true
		item.mailEdit = &next
		return
	}
	item.mailEdit = nil
}

func (item *taskItem) currentAnswer() taskAnswerViewState {
	a := taskAnswerWithVideo(item.snap)
	if e := item.currentMail(); e != nil && e.recovered {
		d := e.draft
		a.Result = &taskResult{Kind: "mail", Mail: &d}
	} else if e != nil && a.Result != nil && a.Result.Mail != nil {
		d := e.draft
		a.Result.Mail = &d
	}
	return a
}

func (a *app) updateTaskMail(e taskMailEdit, compose bool) {
	item := a.task(e.id)
	if item == nil || !item.atRest() || item.inserting || e.source != item.snap.Result || !e.turn.Equal(item.snap.Started) {
		return
	}
	// The page and floating panel can hold different snapshots of the same
	// turn. Reject a stale editor before it can replace newer recipients or
	// open the composer while another view is still editing.
	current := item.currentMail()
	var revision uint64
	if current != nil {
		revision = current.revision
	}
	if e.revision != revision {
		return
	}
	if e.recovered {
		if current == nil || !current.recovered {
			return
		}
	} else {
		answer := taskAnswer(item.snap.Result)
		if !taskGives(item.snap) || answer.Result == nil || answer.Result.Mail == nil {
			return
		}
	}
	if compose {
		answer := item.currentAnswer()
		if e.editing || current != nil && current.editing || answer.Result == nil || answer.Result.Mail == nil || *answer.Result.Mail != e.draft {
			return
		}
		link := taskMailComposeURL(e.draft)
		if link == "" {
			a.toast(i18n.T("Check the email addresses, subject and message before opening your mail app."))
			return
		}
		if mygo.Shell.OpenExternal(link) != nil {
			a.toast(i18n.T("Could not open your mail app."))
		}
		return
	}
	e.revision++
	item.mailEdit = &e
}

// Use the system composer, which still requires Send. Do not pass headers
// through the shell, log the URL, or substitute an address for a name.
func taskMailComposeURL(d taskMailDraft) string {
	if strings.TrimSpace(d.Body) == "" || strings.ContainsAny(d.Subject+d.To+d.CC+d.BCC, "\r\n\x00") || strings.ContainsRune(d.Body, 0) {
		return ""
	}
	escape := func(s string) string { return strings.ReplaceAll(url.QueryEscape(s), "+", "%20") }
	address := func(s string) string {
		fields, err := mail.ParseAddressList(s)
		if err != nil {
			return ""
		}
		var list []string
		for _, f := range fields {
			if strings.ContainsAny(f.Address, " \t\r\n,;<>\\\"") || strings.Count(f.Address, "@") != 1 {
				return ""
			}
			list = append(list, strings.ReplaceAll(escape(f.Address), "%40", "@"))
		}
		return strings.Join(list, ",")
	}
	to := address(d.To)
	if to == "" {
		return ""
	}
	out := "mailto:" + to + "?subject=" + escape(d.Subject) + "&body=" + escape(strings.ReplaceAll(strings.ReplaceAll(d.Body, "\r\n", "\n"), "\n", "\r\n"))
	for _, pair := range [][2]string{{"cc", d.CC}, {"bcc", d.BCC}} {
		if pair[1] == "" {
			continue
		}
		value := address(pair[1])
		if value == "" {
			return ""
		}
		out += "&" + pair[0] + "=" + value
	}
	if len(out) > 16384 {
		return ""
	}
	return out
}
