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
	// A phrase may be ordinary prose, and an internal capital can signal
	// an existing name. Keep both eligible for manual suggestions.
	if !spelling.MatchString(heard) || strings.Contains(heard, " ") || product.MatchString(heard) {
		return false
	}
	if !product.MatchString(s.Term) || strings.ToUpper(s.Term) == s.Term {
		return false
	}
	a, b := fold(heard), fold(s.Term)
	if len(a) < 4 || len(b) < 4 || len(b) > 24 || a[0] != b[0] || a != b && (strings.HasPrefix(b, a) || strings.HasPrefix(a, b)) {
		return false
	}
	// An alias is replaced wherever it is said, so an ordinary word is only
	// suggested.
	return levenshtein([]rune(a), []rune(b)) <= min(2, len(a)/4) && !ordinaryWord(a)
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
