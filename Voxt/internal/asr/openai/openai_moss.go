package openai

import (
	"encoding/json"
	"net/url"
	"regexp"
	"slices"
	"strings"
	"sync"
	"unicode/utf8"
)

// The hotword contract of docs/asr-protocol-proposal.md, for
// MOSS-Transcribe-Diarize on a hosted or self-hosted server: the terms go
// in "keyterms", at most keytermsMax of at most keytermMaxRunes characters,
// and the server appends them to the model's instruction.
const (
	keytermsMax     = 20
	keytermMaxRunes = 30
	hostedMoss      = "api.mosi.cn" // takes keyterms, reports no applied_keyterms
	// mossInstruction is the model's own instruction (omni's
	// mossDiarizePrompt): a prompt replaces it, so one with hotwords repeats it.
	mossInstruction = "Transcribe the audio into text. Start each segment with the start timestamp and speaker label ([S01], [S02], [S03], ...), write the corresponding spoken content, and end each segment with the ending timestamp to clearly mark the segment range."
)

// noKeyterms holds the endpoints whose answer to a request with keyterms
// carried no applied_keyterms: a self-hosted server older than the
// contract, which ignores the field. Until the app quits they get the
// hotwords in the prompt.
var noKeyterms sync.Map

// noHTTPStream caches (endpoint, model) pairs that explicitly returned 400/422
// rejecting the `stream` multipart parameter so subsequent calls skip straight
// to non-streaming JSON without wasting a round trip.
var noHTTPStream sync.Map

func httpStreamCacheKey(endpoint, model string) string {
	return strings.ToLower(strings.TrimRight(strings.TrimSpace(endpoint), "/")) + "|" + strings.ToLower(strings.TrimSpace(model))
}

// ClearHTTPStreamCacheForTests clears the cached stream-rejection marker for endpoint and model.
func ClearHTTPStreamCacheForTests(endpoint, model string) {
	noHTTPStream.Delete(httpStreamCacheKey(endpoint, model))
}

// SupportsHTTPStream reports whether endpoint/model is known to support OpenAI-compatible
// HTTP SSE response streaming (`stream=true` on `/v1/audio/transcriptions`).
func SupportsHTTPStream(endpoint, model string) bool {
	if IsMOSSHostedTarget(endpoint, model) {
		return true
	}
	m := strings.ToLower(strings.TrimSpace(model))
	// Aggregator-namespaced models are only enabled when declared via metadata or explicit override.
	if strings.Contains(m, "/") {
		return false
	}
	if strings.HasPrefix(m, "gpt-4o-") && strings.Contains(m, "transcribe") {
		return true
	}
	if strings.HasPrefix(m, "voxtral") {
		return true
	}
	return false
}

// isUnsupportedStreamError reports whether an HTTP 400/422 response explicitly rejects the `stream` parameter.
func isUnsupportedStreamError(status int, code, msg string) bool {
	if status != 400 && status != 422 {
		return false
	}
	combined := strings.ToLower(code + " " + msg)
	if !strings.Contains(combined, "stream") {
		return false
	}
	for _, needle := range []string{
		"unsupported", "unknown", "unrecognized", "unexpected",
		"not allowed", "not supported", "invalid parameter", "extra field",
		"does not support",
	} {
		if strings.Contains(combined, needle) {
			return true
		}
	}
	return false
}

// Keyterms are the hints a MOSS server takes: the first keytermsMax, a
// repeated or longer term or one with the model's markup ("<|") left out
// (the server answers 400 for more or longer terms).
func Keyterms(hints []string) []string {
	var out []string
	for _, h := range hints {
		h = strings.TrimSpace(h)
		if h == "" || utf8.RuneCountInString(h) > keytermMaxRunes || strings.Contains(h, "<|") || strings.ContainsAny(h, "\r\n") || slices.Contains(out, h) {
			continue
		}
		if out = append(out, h); len(out) == keytermsMax {
			break
		}
	}
	return out
}

// MOSSKeytermsJSON is the "keyterms" field for hints, "" without any.
func MOSSKeytermsJSON(hints []string) string {
	terms := Keyterms(hints)
	if len(terms) == 0 {
		return ""
	}
	list, _ := json.Marshal(terms)
	return string(list)
}

// MOSSPrompt is the prompt a self-hosted MOSS server may get: one that
// repeats the model's instruction, since a prompt replaces it.
func MOSSPrompt(prompt string) string {
	if prompt = strings.TrimSpace(prompt); strings.HasPrefix(prompt, mossInstruction) {
		return prompt
	}
	return ""
}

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
