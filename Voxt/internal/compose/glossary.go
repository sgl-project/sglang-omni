package compose

import (
	"strings"
	"unicode"
)

// Glossary lists the terms that fit the limits, one per line ("- Term
// (heard as: alias, alias)"): a dictionary of at most GlossaryAllUpTo
// terms whole, in its order, whatever text says (the system prompt stays
// the same from one dictation to the next, which the model's prompt cache
// keeps); a larger one only with the terms found in text (their spelling
// or an alias, ignoring case and spaces). "" when there are none.
func Glossary(terms []Term, text, set string) string {
	all := distinctTerms(terms)
	mentioned := mentionedTerms(all, text)
	heard := "heard as"
	sep := ", "
	switch set {
	case Chinese:
		heard, sep = "可能被听成", "、"
	case TraditionalChinese:
		heard, sep = "可能被聽成", "、"
	}
	if len(all) > GlossaryAllUpTo {
		all = mentioned
	}
	var lines []string
	size := 0
	for _, t := range all {
		line := "- " + t.Term
		var aliases []string
		for _, a := range t.Aliases {
			if a = strings.TrimSpace(a); a != "" && !strings.EqualFold(a, t.Term) {
				aliases = append(aliases, a)
			}
		}
		if len(aliases) > 0 {
			if set != English {
				line += "（" + heard + "：" + strings.Join(aliases, sep) + "）"
			} else {
				line += " (" + heard + ": " + strings.Join(aliases, sep) + ")"
			}
		}
		if len(lines) == MaxGlossaryTerms || size+len(line) > MaxGlossaryChars {
			break
		}
		lines = append(lines, line)
		size += len(line) + 1
	}
	return strings.Join(lines, "\n")
}

// glossary is the dictionary the request may carry. Rewrite with nothing
// to work on, neither a selection nor an earlier answer, gets only the
// terms its words mention: asked to "translate" nothing, the model
// translated the dictionary.
func (in Input) glossary() []Term {
	if in.Task != Rewrite || strings.TrimSpace(in.Text) != "" || len(in.Previous) > 0 {
		return in.Glossary
	}
	return mentionedTerms(in.Glossary, in.Instruction+"\n"+in.Typed)
}

// mentionedTerms are the terms found in text, by their spelling or an
// alias, ignoring case and spaces.
func mentionedTerms(terms []Term, text string) []Term {
	norm := func(s string) string {
		return strings.Map(func(r rune) rune {
			if unicode.IsSpace(r) || r == '-' || r == '_' {
				return -1
			}
			return unicode.ToLower(r)
		}, s)
	}
	ntext := norm(text)
	found := func(t Term) bool {
		if ntext == "" {
			return false
		}
		for _, s := range append([]string{t.Term}, t.Aliases...) {
			if n := norm(s); n != "" && strings.Contains(ntext, n) {
				return true
			}
		}
		return false
	}
	var mentioned []Term
	for _, t := range terms {
		if found(t) {
			mentioned = append(mentioned, t)
		}
	}
	return mentioned
}

// distinctTerms are terms trimmed, each once (ignoring case), without
// empty ones.
func distinctTerms(terms []Term) []Term {
	var out []Term
	seen := map[string]bool{}
	for _, t := range terms {
		t.Term = strings.TrimSpace(t.Term)
		if t.Term == "" || seen[strings.ToLower(t.Term)] {
			continue
		}
		seen[strings.ToLower(t.Term)] = true
		out = append(out, t)
	}
	return out
}
