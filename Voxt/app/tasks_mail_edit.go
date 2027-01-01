package main

import (
	"net/mail"
	"net/url"
	"strings"
	"time"

	"github.com/egoist/mygo"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// Edits belong to the current result only, never to a pending approval.
// Keep them out of the model transcript and the saved task.
type taskMailEdit struct {
	id, source string
	turn       time.Time
	draft      taskMailDraft
	editing    bool
}

func (item *taskItem) currentMail() *taskMailEdit {
	e := item.mailEdit
	if e != nil && e.id == item.id && e.source == item.snap.Result && item.snap.Started.Equal(e.turn) && taskGives(item.snap) {
		return e
	}
	return nil
}

func (item *taskItem) currentAnswer() taskAnswerViewState {
	a := taskAnswerWithVideo(item.snap)
	if e := item.currentMail(); e != nil && a.Result != nil && a.Result.Mail != nil {
		d := e.draft
		a.Result.Mail = &d
	}
	return a
}

func (a *app) updateTaskMail(e taskMailEdit, compose bool) {
	item := a.task(e.id)
	if item == nil || !item.atRest() || item.inserting || !taskGives(item.snap) || e.source != item.snap.Result || !e.turn.Equal(item.snap.Started) {
		return
	}
	answer := taskAnswer(item.snap.Result)
	if answer.Result == nil || answer.Result.Mail == nil {
		return
	}
	if compose {
		current := item.currentAnswer()
		if current.Result == nil || current.Result.Mail == nil || *current.Result.Mail != e.draft {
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
