package harness

import "testing"

// The plugin finds the control by its id or its label.
func TestClickByIDOrLabel(t *testing.T) {
	for control, want := range map[string]bool{
		`,"element":"3"`: true, `,"label":"Next"`: true, `,"element":"3","label":"next "`: true,
		"": false, `,"element":""`: false, `,"changes":"no"`: false,
	} {
		a := Ask{Matched: true, Step: Step{Tool: "voxt_browser", Input: `{"action":"click","url":"https://example.org/a"` + control + `}`}}
		if got := a.takeFacts(clickFacts("https://example.org", "", "")); got != want || got && a.Control != "Next" {
			t.Errorf("%s: %v %q", control, got, a.Control)
		}
	}
}
