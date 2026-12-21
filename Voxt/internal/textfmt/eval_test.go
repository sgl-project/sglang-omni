package textfmt

import (
	"encoding/json"
	"os"
	"regexp"
	"sort"
	"strings"
	"testing"
	"time"
	"unicode"
)

type goldenCase struct {
	ID       string            `json:"id"`
	Category string            `json:"category"`
	Input    string            `json:"input"`
	Expected map[string]string `json:"expected"`
}

var (
	reCJKAlnumNoSpace = regexp.MustCompile(`[\p{Han}][A-Za-z0-9]|[A-Za-z0-9][\p{Han}]`)
	reCJKAlnumSpace   = regexp.MustCompile(`[\p{Han}][ \x{00A0}\x{2002}\x{2003}\x{2009}\x{200A}\x{202F}\x{3000}]+[A-Za-z0-9]|[A-Za-z0-9][ \x{00A0}\x{2002}\x{2003}\x{2009}\x{200A}\x{202F}\x{3000}]+[\p{Han}]`)
	reCJKEnNoSpace    = regexp.MustCompile(`[\p{Han}][A-Za-z]|[A-Za-z][\p{Han}]`)
	reCJKEnSpace      = regexp.MustCompile(`[\p{Han}][ \x{00A0}\x{2002}\x{2003}\x{2009}\x{200A}\x{202F}\x{3000}]+[A-Za-z]|[A-Za-z][ \x{00A0}\x{2002}\x{2003}\x{2009}\x{200A}\x{202F}\x{3000}]+[\p{Han}]`)
	reCJKNumNoSpace   = regexp.MustCompile(`[\p{Han}][0-9]|[0-9][\p{Han}]`)
	reCJKNumSpace     = regexp.MustCompile(`[\p{Han}][ \x{00A0}\x{2002}\x{2003}\x{2009}\x{200A}\x{202F}\x{3000}]+[0-9]|[0-9][ \x{00A0}\x{2002}\x{2003}\x{2009}\x{200A}\x{202F}\x{3000}]+[\p{Han}]`)
	reEndMarkRun      = regexp.MustCompile(`([。！？，、；：.!?…,]+)\s*$`)
	reProtectedToken  = regexp.MustCompile(`https?://[^\s\p{Han}，。！？、；：]+|[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}|\d+\.\d+\.\d+`)
)

func hasMidLinePeriod(s string) bool {
	trimmed := strings.TrimRightFunc(s, unicode.IsSpace)
	idx := strings.Index(trimmed, "。")
	if idx < 0 {
		return false
	}
	return strings.TrimSpace(trimmed[idx+len("。"):]) != ""
}

func allModes() []Options {
	return []Options{
		{Punctuation: PunctuationKeep, Spacing: SpacingOff},
		{Punctuation: PunctuationKeep, Spacing: SpacingRemove},
		{Punctuation: PunctuationKeep, Spacing: SpacingAdd},
		{Punctuation: PunctuationNoEnd, Spacing: SpacingOff},
		{Punctuation: PunctuationNoEnd, Spacing: SpacingRemove},
		{Punctuation: PunctuationNoEnd, Spacing: SpacingAdd},
	}
}

func TestGoldenEval(t *testing.T) {
	raw, err := os.ReadFile("testdata/golden.json")
	if err != nil {
		t.Fatalf("read golden.json: %v", err)
	}
	var cases []goldenCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatalf("parse golden.json: %v", err)
	}
	if len(cases) == 0 {
		t.Fatal("golden.json has no cases")
	}

	combos := allModes()
	total, exact, punctLeak, missingSpace, unexpectedSpace, offDrift, damageCount, idempotent := 0, 0, 0, 0, 0, 0, 0, 0

	for _, tc := range cases {
		tokens := reProtectedToken.FindAllString(tc.Input, -1)
		for _, opt := range combos {
			key := string(opt.Punctuation) + "|" + string(opt.Spacing)
			want, ok := tc.Expected[key]
			if !ok {
				t.Errorf("%s: missing expected value for %s", tc.ID, key)
				continue
			}
			total++
			got := Format(tc.Input, opt)
			if got == want {
				exact++
			} else {
				t.Errorf("%s [%s]:\n  in:   %q\n  got:  %q\n  want: %q", tc.ID, key, tc.Input, got, want)
			}
			if again := Format(got, opt); again == got {
				idempotent++
			} else {
				t.Errorf("%s [%s] not idempotent: %q -> %q", tc.ID, key, got, again)
			}
			if opt.Punctuation == PunctuationKeep && opt.Spacing == SpacingOff && got != tc.Input {
				offDrift++
				t.Errorf("%s [%s]: default keep|off mutated input: %q -> %q", tc.ID, key, tc.Input, got)
			}
			if opt.Punctuation == PunctuationNoEnd && hasStrippableTrailingPunct(got) {
				punctLeak++
				t.Errorf("%s [%s]: trailing punctuation leaked in %q", tc.ID, key, got)
			}
			if opt.Spacing == SpacingAdd && reCJKAlnumNoSpace.MatchString(got) {
				missingSpace++
				t.Errorf("%s [%s]: missing CJK-alnum space in %q", tc.ID, key, got)
			}
			if opt.Spacing == SpacingRemove && reCJKAlnumSpace.MatchString(got) {
				unexpectedSpace++
				t.Errorf("%s [%s]: unexpected CJK-alnum space in %q", tc.ID, key, got)
			}
			for _, tok := range tokens {
				if !strings.Contains(got, tok) {
					damageCount++
					t.Errorf("%s [%s]: protected token %q damaged in %q", tc.ID, key, tok, got)
				}
			}
		}
	}

	t.Logf("Golden eval: %d cases x %d modes = %d runs | exact_match=%d/%d | trailing_punct_leak=%d | missing_space=%d | unexpected_space=%d | off_drift=%d | damage=%d | idempotent=%d/%d",
		len(cases), len(combos), total, exact, total, punctLeak, missingSpace, unexpectedSpace, offDrift, damageCount, idempotent, total)
}

func hasStrippableTrailingPunct(s string) bool {
	for _, line := range strings.FieldsFunc(s, isLineBreak) {
		trimmed := strings.TrimRightFunc(line, unicode.IsSpace)
		if trimmed == "" {
			continue
		}
		runes := []rune(trimmed)
		if isStrippableEndPunct(runes, len(runes)-1) {
			return true
		}
	}
	return false
}

// TestReplayEval runs textfmt.Format over an optional local JSON array of
// {"raw": "...", "result": "..."} rows (set TEXTFMT_REPLAY_JSON) so real
// dictations can be replayed locally without committing or printing private
// transcripts. Only de-identified aggregate metrics are logged.
func TestReplayEval(t *testing.T) {
	path := os.Getenv("TEXTFMT_REPLAY_JSON")
	if path == "" {
		t.Skip("set TEXTFMT_REPLAY_JSON to replay a local dictation dump (run by hand)")
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		t.Fatalf("read %s: %v", path, err)
	}
	var rows []struct {
		Raw    string `json:"raw"`
		Result string `json:"result"`
	}
	if err := json.Unmarshal(raw, &rows); err != nil {
		t.Fatalf("parse %s: %v", path, err)
	}
	if len(rows) == 0 {
		t.Fatal("replay dump is empty")
	}
	reMultiSpace := regexp.MustCompile(` {2,}`)
	combos := allModes()

	for _, field := range []string{"raw", "result"} {
		nonEmpty, baseLeak, baseNoSpace, baseSpace, baseProtected := 0, 0, 0, 0, 0
		enPresent, enNS, enSP, numPresent, numNS, numSP, mixedInconsistent, midPeriod := 0, 0, 0, 0, 0, 0, 0, 0
		endCounts := map[string]int{}
		for _, r := range rows {
			s := r.Raw
			if field == "result" {
				s = r.Result
			}
			if strings.TrimSpace(s) == "" {
				continue
			}
			nonEmpty++
			if hasStrippableTrailingPunct(s) {
				baseLeak++
			}
			if reCJKAlnumNoSpace.MatchString(s) {
				baseNoSpace++
			}
			if reCJKAlnumSpace.MatchString(s) {
				baseSpace++
			}
			hasEnNS := reCJKEnNoSpace.MatchString(s)
			hasEnSP := reCJKEnSpace.MatchString(s)
			hasNumNS := reCJKNumNoSpace.MatchString(s)
			hasNumSP := reCJKNumSpace.MatchString(s)
			if hasEnNS {
				enNS++
			}
			if hasEnSP {
				enSP++
			}
			if hasNumNS {
				numNS++
			}
			if hasNumSP {
				numSP++
			}
			if hasEnNS || hasEnSP {
				enPresent++
			}
			if hasNumNS || hasNumSP {
				numPresent++
			}
			if (hasEnNS && hasEnSP) || (hasNumNS && hasNumSP) || (hasEnSP && hasNumNS) || (hasEnNS && hasNumSP) {
				mixedInconsistent++
			}
			if m := reEndMarkRun.FindStringSubmatch(strings.TrimRightFunc(s, unicode.IsSpace)); m != nil {
				endCounts[m[1]]++
			}
			if hasMidLinePeriod(s) {
				midPeriod++
			}
			baseProtected += len(reProtectedToken.FindAllString(s, -1))
		}
		type markCount struct {
			mark  string
			count int
		}
		var marks []markCount
		for k, v := range endCounts {
			marks = append(marks, markCount{k, v})
		}
		sort.Slice(marks, func(i, j int) bool {
			if marks[i].count != marks[j].count {
				return marks[i].count > marks[j].count
			}
			return marks[i].mark < marks[j].mark
		})
		t.Logf("[%s] total=%d non_empty=%d trailing_punct=%d mid_period=%d cjk_alnum_nospace=%d cjk_alnum_space=%d en(n=%d no_sp=%d sp=%d) num(n=%d no_sp=%d sp=%d) inconsistent=%d protected_tokens=%d end_marks=%v",
			field, len(rows), nonEmpty, baseLeak, midPeriod, baseNoSpace, baseSpace,
			enPresent, enNS, enSP, numPresent, numNS, numSP, mixedInconsistent, baseProtected, marks)

		for _, opt := range combos {
			changed, leaks, missSp, unexpSp, offDrift, newMulti, damaged, notIdem := 0, 0, 0, 0, 0, 0, 0, 0
			start := time.Now()
			for i, r := range rows {
				s := r.Raw
				if field == "result" {
					s = r.Result
				}
				out := Format(s, opt)
				if out != s {
					changed++
				}
				if opt.Punctuation == PunctuationKeep && opt.Spacing == SpacingOff && out != s {
					offDrift++
					t.Errorf("%s row #%d [%s|%s]: default keep|off mutated input", field, i, opt.Punctuation, opt.Spacing)
				}
				if opt.Punctuation == PunctuationNoEnd && hasStrippableTrailingPunct(out) {
					leaks++
					t.Errorf("%s row #%d [%s|%s]: trailing punctuation leaked", field, i, opt.Punctuation, opt.Spacing)
				}
				if opt.Spacing == SpacingAdd && reCJKAlnumNoSpace.MatchString(out) {
					missSp++
					t.Errorf("%s row #%d [%s|%s]: missing space", field, i, opt.Punctuation, opt.Spacing)
				}
				if opt.Spacing == SpacingRemove && reCJKAlnumSpace.MatchString(out) {
					unexpSp++
					t.Errorf("%s row #%d [%s|%s]: unexpected space", field, i, opt.Punctuation, opt.Spacing)
				}
				if !reMultiSpace.MatchString(s) && reMultiSpace.MatchString(out) {
					newMulti++
					t.Errorf("%s row #%d [%s|%s]: introduced double space", field, i, opt.Punctuation, opt.Spacing)
				}
				if Format(out, opt) != out {
					notIdem++
					t.Errorf("%s row #%d [%s|%s]: not idempotent", field, i, opt.Punctuation, opt.Spacing)
				}
				for _, tok := range reProtectedToken.FindAllString(s, -1) {
					if !strings.Contains(out, tok) {
						damaged++
						t.Errorf("%s row #%d [%s|%s]: damaged protected token", field, i, opt.Punctuation, opt.Spacing)
					}
				}
			}
			elapsed := time.Since(start)
			t.Logf("  %s|%s => changed=%d leak=%d miss_sp=%d unexp_sp=%d off_drift=%d new_multi=%d damaged=%d not_idem=%d elapsed=%v (avg %.1f µs/entry)",
				opt.Punctuation, opt.Spacing, changed, leaks, missSp, unexpSp, offDrift, newMulti, damaged, notIdem,
				elapsed.Round(time.Microsecond), float64(elapsed.Microseconds())/float64(len(rows)))
		}
	}
}
