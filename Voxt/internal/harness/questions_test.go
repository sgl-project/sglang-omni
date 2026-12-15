package harness

import (
	"strings"
	"testing"
)

func TestInvalidQuestionsAreCancelled(t *testing.T) {
	for _, body := range []string{
		"{", "{}", `{"questions":[]}`, `{"questions":[{"id":"q","question":" "}]}`,
		`{"questions":[{"id":"q","question":"City?"},{"id":"q","question":"Date?"}]}`,
	} {
		var w strings.Builder
		p := &process{conn: newConn(&w)}
		s := New(Config{})
		s.snap.State = Working
		s.askQuestions(p, incoming{ID: []byte("1"), Params: []byte(body)})
		if len(s.Snapshot().Asks) != 0 || !strings.Contains(w.String(), `"cancelled":true`) {
			t.Fatalf("invalid question %s left pending: %s", body, w.String())
		}
	}
}
