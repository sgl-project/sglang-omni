package compose

import (
	"strings"
	"testing"
)

// TestRewriteGlossaryNeedsSomething: "translate" with nothing selected
// must not carry the dictionary, which the model then translated; a term
// the instruction says goes, and with a selection or an earlier answer the
// dictionary goes as always.
func TestRewriteGlossaryNeedsSomething(t *testing.T) {
	terms := []Term{{Term: "Kubernetes"}, {Term: "voxt", Aliases: []string{"boxed"}}}
	for _, tc := range []struct {
		name string
		in   Input
		want []bool // whether each term is in the request
	}{
		{"nothing to work on", Input{Instruction: "Translate."}, []bool{false, false}},
		{"a term said", Input{Instruction: "Introduce boxed."}, []bool{false, true}},
		{"a selection", Input{Instruction: "Translate.", Text: "hello"}, []bool{true, true}},
		{"a follow-up", Input{Instruction: "Shorter.", Previous: []Turn{{Instruction: "Write a note"}}}, []bool{true, true}},
	} {
		for _, prompt := range []string{"", "You rewrite text. {{GLOSSARY}}"} {
			tc.in.Task, tc.in.Glossary, tc.in.TaskPrompt = Rewrite, terms, prompt
			out, err := Build(tc.in)
			if err != nil {
				t.Fatal(err)
			}
			for i, term := range terms {
				if got := strings.Contains(out.System+out.User, term.Term); got != tc.want[i] {
					t.Errorf("%s (own prompt %v): %s in the request %v, want %v", tc.name, prompt != "", term.Term, got, tc.want[i])
				}
			}
		}
	}
}
