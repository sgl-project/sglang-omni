package main

import (
	"slices"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/harness"
)

func TestTaskMissingBrowser(t *testing.T) {
	for _, button := range []string{"Download Chrome", "Not now"} {
		t.Run(button, func(t *testing.T) {
			r := newPanelRig(t)
			item := r.begin("open a page")
			run := (*r.runs)[0]
			run.did = nil
			ask := harness.Ask{ID: "missing", BrowserMissing: true, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"open","url":"https://example.invalid"}`}}
			r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
			if !r.has("A background browser is needed") || r.has("Allow once") || len(r.tt.OpenedURLs()) != 0 {
				t.Fatal(r.tt.Texts())
			}
			click(t, r.tt, button)
			if !slices.Equal(run.did, []string{"refuse missing"}) {
				t.Fatal(run.did)
			}
			var want []string
			if button == "Download Chrome" {
				want = []string{"https://www.google.com/chrome/"}
			}
			if !slices.Equal(r.tt.OpenedURLs(), want) {
				t.Fatal(r.tt.OpenedURLs())
			}
		})
	}
}

func TestTaskSafariBrowser(t *testing.T) {
	for _, button := range []string{"Open in Safari", "Download Chrome", "Don't allow"} {
		t.Run(button, func(t *testing.T) {
			r := newPanelRig(t)
			item := r.begin("Open https://example.org/")
			run := (*r.runs)[0]
			run.did = nil
			ask := harness.Ask{ID: "safari", SafariOpen: true, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"open","url":"https://example.org/"}`}}
			r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
			if !r.has("Open this page in Safari?") || !r.has("https://example.org/") || !r.has("in the background") || !r.has("signed-in accounts") {
				t.Fatal(r.tt.Texts())
			}
			r.a.panelTaskKey()
			frames(r.tt)
			r.key(ui.Cmd, ui.KeyEnter)
			if len(run.did) != 0 || len(r.tt.OpenedURLs()) != 0 {
				t.Fatal("unexpected shortcut")
			}
			click(t, r.tt, button)
			decision := "refuse safari"
			if button == "Open in Safari" {
				decision = "allow safari"
			}
			if !slices.Equal(run.did, []string{decision}) {
				t.Fatal(run.did)
			}
			var want []string
			if button == "Download Chrome" {
				want = []string{"https://www.google.com/chrome/"}
			}
			if !slices.Equal(r.tt.OpenedURLs(), want) {
				t.Fatal(r.tt.OpenedURLs())
			}
		})
	}
}

func TestTaskPersonalOpen(t *testing.T) {
	r := newPanelRig(t)
	item := r.begin("open YouTube")
	run := (*r.runs)[0]
	run.did = nil
	ask := harness.Ask{ID: "personal", PersonalOpen: true, Step: harness.Step{Tool: "voxt_browser", Input: `{"action":"open_personal","url":"https://www.youtube.com/"}`}}
	r.change(item, func(s *harness.Snapshot) { s.State, s.Asks = harness.Asking, []harness.Ask{ask} })
	if !r.has("Open this page in your Chrome profile?") || !r.has("https://www.youtube.com/") || !r.has("signed-in account") {
		t.Fatal(r.tt.Texts())
	}
	click(t, r.tt, "Open in Chrome")
	if !slices.Equal(run.did, []string{"allow personal"}) {
		t.Fatal(run.did)
	}
}
