package openai

import (
	"encoding/json"
	"net/url"
	"regexp"
	"strings"
)

// IsMOSSDiarizeModel reports whether model emits inline MOSS speaker/timestamp tags.
func IsMOSSDiarizeModel(model string) bool {
	m := strings.ToLower(strings.TrimSpace(model))
	return strings.Contains(m, "moss") && strings.Contains(m, "diarize")
}

// IsMOSSHostedTarget reports whether endpoint/model targets MOSI.AI's hosted MOSS ASR API
// (`api.mosi.cn` or hosted `moss-transcribe-diarize-pro`/`flash` model IDs), which uses
// `keyterms` (JSON array, max 20 items) instead of OpenAI's `prompt` field.
func IsMOSSHostedTarget(endpoint, model string) bool {
	if u, err := url.Parse(endpoint); err == nil {
		host := strings.ToLower(u.Hostname())
		if host == "api.mosi.cn" || strings.HasSuffix(host, ".mosi.cn") {
			return true
		}
	}
	m := strings.ToLower(strings.TrimSpace(model))
	if strings.Contains(m, "/") {
		return false
	}
	return strings.HasPrefix(m, "moss-transcribe-diarize-pro") ||
		strings.HasPrefix(m, "moss-transcribe-diarize-flash") ||
		m == "moss-transcribe-diarize"
}

const (
	mossMaxKeyterms       = 20
	mossMaxKeytermLen     = 30
	selfHostedMaxKeyterms = 200
)

// KeytermsJSON formats dictionary hints into a bounded JSON array string
// (deduplicated in input priority order). maxItems <= 0 means unbounded;
// maxRunes <= 0 skips per-term rune truncation. Returns "" when empty.
func KeytermsJSON(hints []string, maxItems, maxRunes int) string {
	if len(hints) == 0 {
		return ""
	}
	capHint := len(hints)
	if maxItems > 0 && capHint > maxItems {
		capHint = maxItems
	}
	seen := make(map[string]struct{}, capHint)
	terms := make([]string, 0, capHint)
	for _, raw := range hints {
		t := strings.TrimSpace(raw)
		if t == "" {
			continue
		}
		if maxRunes > 0 {
			runes := []rune(t)
			if len(runes) > maxRunes {
				t = strings.TrimSpace(string(runes[:maxRunes]))
				if t == "" {
					continue
				}
			}
		}
		if _, dup := seen[t]; dup {
			continue
		}
		seen[t] = struct{}{}
		terms = append(terms, t)
		if maxItems > 0 && len(terms) >= maxItems {
			break
		}
	}
	if len(terms) == 0 {
		return ""
	}
	b, err := json.Marshal(terms)
	if err != nil {
		return ""
	}
	return string(b)
}

// MOSSKeytermsJSON formats dictionary hints into hosted MOSS's bounded JSON
// array string (at most 20 unique non-empty terms, each <= 30 runes).
func MOSSKeytermsJSON(hints []string) string {
	return KeytermsJSON(hints, mossMaxKeyterms, mossMaxKeytermLen)
}

// SelfHostedKeytermsJSON formats dictionary hints for self-hosted sglang-omni
// servers (at most 200 unique non-empty terms).
func SelfHostedKeytermsJSON(hints []string) string {
	return KeytermsJSON(hints, selfHostedMaxKeyterms, 0)
}

// MOSSInlineTagPattern matches inline MOSS speaker/timestamp tags such as
// [S01], [0.11], [12,34], [0.00-1.20], and leading orphan tags like 0.00] or S01].
const MOSSInlineTagPattern = `(?:\[\s*(?:S\d+|\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?)\s*\]|(?:^|\s)(?:S\d+|\d+(?:[.,]\d+)?)\])`

var mossInlineTagRE = regexp.MustCompile(MOSSInlineTagPattern)
var mossLeadingOrphanRE = regexp.MustCompile(`^(?:\s*(?:S\d+|\d+(?:[.,]\d+)?)\])+`)

func isASCIIWord(b byte) bool {
	return (b >= 'a' && b <= 'z') || (b >= 'A' && b <= 'Z') || (b >= '0' && b <= '9')
}

var mossWhitespaceRE = regexp.MustCompile(`\s+`)

func stripMOSSDiarizeTags(text string) string {
	s := mossLeadingOrphanRE.ReplaceAllString(text, "")
	locs := mossInlineTagRE.FindAllStringIndex(s, -1)
	if len(locs) == 0 {
		return strings.TrimSpace(mossWhitespaceRE.ReplaceAllString(s, " "))
	}
	var out strings.Builder
	out.Grow(len(s))
	prev := 0
	for _, loc := range locs {
		out.WriteString(s[prev:loc[0]])
		// Insert a space only when joining two ASCII word characters so CJK
		// text never picks up stray spaces across stripped timestamps/speakers.
		if out.Len() > 0 && loc[1] < len(s) {
			left := out.String()[out.Len()-1]
			right := s[loc[1]]
			if isASCIIWord(left) && isASCIIWord(right) {
				out.WriteByte(' ')
			}
		}
		prev = loc[1]
	}
	out.WriteString(s[prev:])
	return strings.TrimSpace(mossWhitespaceRE.ReplaceAllString(out.String(), " "))
}
