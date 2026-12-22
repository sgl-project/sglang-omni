package learn

import (
	"context"
	"crypto/sha256"
	"fmt"
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/core"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

var (
	spelling = regexp.MustCompile(`^[A-Za-z]{2,}( [A-Za-z]{2,})?$`)
	product  = regexp.MustCompile(`^[A-Za-z]+[A-Z][A-Za-z]*$`)
)

func confident(s Suggestion) bool {
	heard := s.Heard[0]
	if !spelling.MatchString(heard) || !spelling.MatchString(s.Term) {
		return false
	}
	a, b := strings.ReplaceAll(fold(heard), " ", ""), strings.ReplaceAll(fold(s.Term), " ", "")
	if len(a) < 4 || len(b) < 4 || len(b) > 24 || a[0] != b[0] || a != b && (strings.HasPrefix(b, a) || strings.HasPrefix(a, b)) {
		return false
	}
	distance := levenshtein([]rune(a), []rune(b))
	if product.MatchString(s.Term) && distance <= min(2, len(a)/4) {
		return true
	}
	// Keep ordinary lower-case edits and unfinished prefixes in manual review.
	if heard[0] < 'A' || heard[0] > 'Z' {
		return false
	}
	oldWords, newWords := strings.Fields(heard), strings.Fields(s.Term)
	if len(oldWords) != len(newWords) {
		return false
	}
	if len(oldWords) == 1 {
		return a[len(a)-1] == b[len(b)-1] && s.Term[0] >= 'A' && s.Term[0] <= 'Z' && min(len(a), len(b)) >= 5 && distance <= 2
	}
	// A spoken name may split at a different syllable. Require overlap in both words.
	for i, word := range oldWords {
		if word[0] < 'A' || word[0] > 'Z' || len(newWords[i]) < 3 {
			return false
		}
		rest := fold(word)
		matches := 0
		for _, r := range fold(newWords[i]) {
			if _, tail, ok := strings.Cut(rest, string(r)); ok {
				matches++
				rest = tail
			}
		}
		if matches < 3 {
			return false
		}
	}
	return true
}

// Only create a new mapping. A previously learned alias that disappeared
// was edited or removed by the user and must stay manual in this profile.
func (b *Book) autoAdd(ctx context.Context, s Suggestion, profile, note string) (bool, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.terms.Lock()
	defer b.terms.Unlock()
	profiles, err := b.terms.Profiles(ctx)
	if err != nil || !slices.ContainsFunc(profiles, func(p store.DictionaryProfile) bool { return p.Active && p.ID == profile }) {
		return false, err
	}
	doc, err := b.load(ctx)
	if err != nil {
		return false, err
	}
	if _, ok := doc.Dismissed[s.Key()]; ok {
		return false, nil
	}
	heard := fold(s.Heard[0])
	conflicts := func(word string) bool {
		key := fold(strings.Join(strings.Fields(word), " "))
		return key == heard || key == s.Key()
	}
	for _, p := range doc.Items {
		if conflicts(p.Term) || slices.ContainsFunc(p.Heard, conflicts) {
			return false, nil
		}
	}
	terms, err := b.terms.List(ctx, "")
	if err != nil {
		return false, err
	}
	for _, t := range terms {
		if conflicts(t.Term) || slices.ContainsFunc(t.Aliases, conflicts) {
			return false, nil
		}
	}
	key := fmt.Sprintf("dict:learned:%x", sha256.Sum256([]byte(profile+"\x00"+heard)))
	if _, ok, err := b.docs.Get(ctx, key); err != nil || ok {
		return false, err
	}
	now := b.now()
	t := store.Term{ID: core.NewID(now), ProfileID: profile, Term: s.Term, Aliases: s.Heard, Enabled: true, Note: note, CreatedAt: now, UpdatedAt: now}
	// Write the guard first so an interrupted save can only fall back to manual review.
	if err := b.docs.Put(ctx, key, []byte("true")); err != nil {
		return false, err
	}
	if err := b.terms.Put(ctx, t); err != nil {
		return false, err
	}
	return true, nil
}
