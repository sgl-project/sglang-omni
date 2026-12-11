package settings

import (
	"encoding/json"
	"testing"
)

// TestSummaryWindowRunesRead: a summary chunk size the beta saved in
// characters is read as a quarter as many words; a size in words wins.
func TestSummaryWindowRunesRead(t *testing.T) {
	for _, c := range []struct {
		doc  string
		want int
	}{
		{`{"meeting":{"summaryWindowRunes":12000}}`, 3000},
		{`{"meeting":{"summaryWindowRunes":1000}}`, 500},
		{`{"meeting":{"summaryWindowRunes":12000,"summaryWindowWords":800}}`, 800},
		{`{"meeting":{"afterStop":true}}`, 0},
	} {
		var tu Tuning
		if err := json.Unmarshal([]byte(c.doc), &tu); err != nil {
			t.Fatal(err)
		}
		if tu.Meeting.SummaryWindowWords != c.want {
			t.Errorf("%s: %d words, want %d", c.doc, tu.Meeting.SummaryWindowWords, c.want)
		}
	}
}
