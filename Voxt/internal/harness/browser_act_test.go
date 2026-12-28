package harness

import "testing"

// The host checks again which click or text the choice for a site can cover.
func TestBrowserActApproval(t *testing.T) {
	const site = "https://example.org"
	const click = `{"action":"click","url":"https://example.org/list","element":"3","label":"Next","changes":"no"}`
	for _, tc := range []struct {
		name, input, origin string
		matched, valid      bool
		want                string
	}{
		{"click", click, site, true, true, site},
		{"fill", `{"action":"fill","url":"https://example.org/list","element":"3","label":"Search","value":"lamp"}`, site, true, true, site},
		{"part of a page", `{"action":"click","url":"https://example.org/list#2015","element":"3","label":"Next","changes":"no"}`, site, true, true, site},
		{"subagent", click, site, false, true, ""},
		{"other site", click, "https://example.com", true, false, ""},
		{"changes", `{"action":"click","url":"https://example.org/list","element":"3","label":"Next","changes":"yes"}`, site, true, false, ""},
		{"silent", `{"action":"click","url":"https://example.org/list","element":"3","label":"Next"}`, site, true, false, ""},
		{"twice", `{"action":"click","url":"https://example.org/list","element":"3","label":"Next","changes":"yes","changes":"no"}`, site, true, false, ""},
		{"no control", `{"action":"click","url":"https://example.org/list","label":"Next","changes":"no"}`, site, true, false, ""},
		{"read", `{"action":"read","url":"https://example.org/list"}`, site, true, false, ""},
		{"payment page", `{"action":"click","url":"https://example.org/checkout","element":"3","label":"Next","changes":"no"}`, site, true, true, ""},
		{"http", `{"action":"click","url":"http://example.org/list","element":"3","label":"Next","changes":"no"}`, "http://example.org", true, true, ""},
	} {
		a := Ask{Matched: tc.matched, Step: Step{Input: tc.input}}
		if ok := a.browserReason(browserActPrefix + tc.origin); ok != tc.valid || a.BrowserAct != tc.want || a.BrowserOrigin != "" || a.BrowserPage != "" {
			t.Errorf("%s: %v %+v", tc.name, ok, a)
		}
	}
}
