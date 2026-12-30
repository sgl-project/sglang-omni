package compose

import (
	"encoding/json"
	"regexp"
	"strings"
	"unicode"
	"unicode/utf8"
)

var (
	// answerStart is a JSON answer up to the text of its first field. Words
	// may come before it, but not on its line: note = {"title": ... is code.
	answerStart = regexp.MustCompile(`^(?:[^\[{<]*\n)?\s*\{\s*"(title|content)"\s*:\s*"`)
	// nextField is what follows the quote that ends a field before the next
	// one, up to its text; its name is empty when that is no answer's field.
	nextField = regexp.MustCompile(`^[\s,]+"(?:(title|content)"\s*:\s*"|[^"\s]*"\s*:\s*(?:["\[{]|-?\d|[tT]rue|[fF]alse|null|None|-?[a-z]*$))`)
	// cutTitle is a title after the content when the answer stops before its
	// text, or in its name.
	cutTitle = regexp.MustCompile(`^[\s,]+"(?:t|ti|tit|titl|title|title"\s*:?\s*)?$`)
	// quotedItem is the rest of a quoted word that stands in an object or a
	// list, after its first quote. quotedKey is that of a key or the last word.
	quotedItem = regexp.MustCompile(`^[^"]*"\s*[,:}]`)
	quotedKey  = regexp.MustCompile(`^[^"]*"\s*[:}]`)
	// bareBackslash is a backslash that the model did not escape: no escape
	// of JSON, or one that no text needs (\d, C:\users, \right, \frac).
	bareBackslash = regexp.MustCompile(`^\\(?:[^"\\/'nrtu]|r[a-z]|u[0-9a-fA-F]{0,3}[^0-9a-fA-F])`)
)

// brokenAnswer reads a JSON answer that is not whole as far as it goes:
// the model stopped at its length limit, left the last brace out, or did
// not escape a line break, a quote or a backslash. ok is false when the
// text is no such answer, has other fields, or ends before its content.
func brokenAnswer(text string, input ...string) (a Answer, ok bool) {
	field := answerStart.FindStringSubmatch(text)
	if field == nil { // its thinking may come first
		text = stripControlMarkup(text, input...)
		field = answerStart.FindStringSubmatch(text)
	}
	fields := map[string]string{}
	for ; field != nil; field = nextField.FindStringSubmatch(text) {
		name, last := field[1], len(fields) > 0
		if _, twice := fields[name]; twice || name == "" { // the user may have asked for this JSON
			return Answer{}, false
		}
		fields[name], text = brokenString(text[len(field[0]):], name, last)
		if !last && cutTitle.MatchString(text) {
			break
		}
	}
	a.Title = fields["title"]
	a.Content, ok = fields["content"]
	return a, ok
}

// brokenString decodes the JSON string whose text s starts with, up to the
// quote that ends field name; last says that no other field comes after it. A
// quote before it is text that the model did not escape, and after the first of
// them so is every one inside braces that the content has not closed yet. rest
// is what comes after the string.
func brokenString(s, name string, last bool) (text, rest string) {
	var b strings.Builder
	open := 0 // the number of those braces
	for bare := false; ; bare = true {
		part, n, closed := decodePartialStringAt(s)
		b.WriteString(part)
		s = s[n:]
		// A brace in quotes opens nothing, nor does one before a quoted word
		// that is no item: Type { "x".
		for i, c := range part {
			switch {
			case name != "content" || bare && quotedBrace(part, s):
			case c == '}':
				open = max(0, open-1)
			case c == '{' && (strings.TrimSpace(part[i+1:]) != "" || quotedItem.MatchString(s)):
				open++
			}
		}
		inObject := bare && open > 0
		if !closed || strings.TrimLeft(s, ",}` \r\n\t") == "" || !inObject && endsField(s, last) {
			return b.String(), s
		}
		b.WriteByte('"')
	}
}

// quotedBrace reports whether part, which stands between two quotes with s
// after them, is a brace that the text is about (the "{" key), and not one that
// opens or closes something ("{"id": 1}").
func quotedBrace(part, s string) bool {
	return part == "{" && !quotedKey.MatchString(s) || part == "}" && strings.HasPrefix(strings.TrimSpace(s), ":")
}

// endsField reports whether a quote with s after it ends a field: the next
// field or the object's end follows. None can follow the last one but a field
// that is no answer's.
func endsField(s string, last bool) bool {
	return nextField.MatchString(s) || !last && cutTitle.MatchString(s) || endsObject(s)
}

// endsObject reports whether a quote with s after it ends the object: a brace
// follows, and words of the model may come after it. A later quote and brace
// are the end instead when they do not close an object that begins in between.
func endsObject(s string) bool {
	s, ok := strings.CutPrefix(strings.TrimLeft(s, " \t\r\n"), "}")
	if !ok {
		return false
	}
	open, quote := 0, false
	for _, c := range s {
		switch {
		case c == '{':
			open++
		case c == '}' && open > 0:
			open--
		case c == '}' && quote:
			return false
		}
		quote = c == '"' || quote && unicode.IsSpace(c)
	}
	return true
}

// escapeBare escapes the backslashes of a JSON text that the model left bare.
func escapeBare(text string) string {
	var b strings.Builder
	for {
		i := strings.IndexByte(text, '\\')
		if i < 0 || i+1 == len(text) {
			b.WriteString(text)
			return b.String()
		}
		if bareBackslash.MatchString(text[i:]) {
			b.WriteString(text[:i] + `\\`)
			text = text[i+1:]
		} else { // an escape
			b.WriteString(text[:i+2])
			text = text[i+2:]
		}
	}
}

// PartialField is the string value of key in a JSON object that may be
// cut short, decoded as far as it goes ("" when the key has not come).
func PartialField(obj, key string) string {
	rest, ok := findPartialKeyValue(obj, key)
	if !ok || !strings.HasPrefix(rest, `"`) {
		return ""
	}
	return decodePartialString(rest[1:])
}

// PartialStringArray extracts string elements of an array field named key in a
// JSON object that may still be streaming (cut short mid-array or mid-string).
func PartialStringArray(raw, key string) []string {
	rest, ok := findPartialKeyValue(raw, key)
	if !ok || !strings.HasPrefix(rest, "[") {
		return nil
	}
	s := rest[1:]
	var out []string
	for len(s) > 0 {
		s = strings.TrimLeft(s, " \t\r\n,")
		if len(s) == 0 || s[0] == ']' {
			break
		}
		if s[0] != '"' {
			break
		}
		val, consumed, closed := decodePartialStringAt(s[1:])
		if val != "" {
			out = append(out, val)
		}
		if !closed {
			break
		}
		s = s[1+consumed:]
	}
	return out
}

// findPartialKeyValue locates an unescaped `"key"` followed by `:` and returns
// the whitespace-trimmed remainder starting at the value.
func findPartialKeyValue(obj, key string) (string, bool) {
	k := `"` + key + `"`
	i := strings.Index(obj, k)
	for i >= 0 {
		if i == 0 || obj[i-1] != '\\' {
			rest := strings.TrimLeft(obj[i+len(k):], " \t\r\n")
			if strings.HasPrefix(rest, ":") {
				return strings.TrimLeft(rest[1:], " \t\r\n"), true
			}
		}
		next := strings.Index(obj[i+1:], k)
		if next < 0 {
			return "", false
		}
		i += 1 + next
	}
	return "", false
}

// decodePartialString decodes a JSON string's body up to its closing
// quote or the end of s, dropping an escape cut in half.
func decodePartialString(s string) string {
	val, _, _ := decodePartialStringAt(s)
	return val
}

// decodePartialStringAt decodes a JSON string body (after its opening quote)
// and reports the decoded value, bytes consumed (including closing quote when
// closed is true), and whether a closing quote was reached.
func decodePartialStringAt(s string) (string, int, bool) {
	var b strings.Builder
	for i := 0; i < len(s); {
		c := s[i]
		switch {
		case c == '"':
			return b.String(), i + 1, true
		case c != '\\':
			r, n := utf8.DecodeRuneInString(s[i:])
			if r == utf8.RuneError && n == 1 && !utf8.FullRuneInString(s[i:]) {
				return b.String(), len(s), false
			}
			b.WriteString(s[i : i+n])
			i += n
			continue
		}
		if i+1 >= len(s) {
			return b.String(), len(s), false
		}
		if bareBackslash.MatchString(s[i:]) {
			b.WriteByte(c)
			i++
			continue
		}
		switch e := s[i+1]; e {
		case 'n':
			b.WriteByte('\n')
		case 't':
			b.WriteByte('\t')
		case 'r':
		case 'u':
			// \uXXXX, or a surrogate pair of two.
			var out string
			adv := 0
			if i+12 <= len(s) && s[i+6] == '\\' && s[i+7] == 'u' &&
				json.Unmarshal([]byte(`"`+s[i:i+12]+`"`), &out) == nil && !strings.ContainsRune(out, utf8.RuneError) {
				adv = 12
			} else {
				if i+6 > len(s) {
					return b.String(), len(s), false
				}
				out = ""
				if json.Unmarshal([]byte(`"`+s[i:i+6]+`"`), &out) == nil && strings.ContainsRune(out, utf8.RuneError) && i+12 > len(s) {
					return b.String(), len(s), false // a pair's second half is still coming
				}
				adv = 6
			}
			b.WriteString(out)
			i += adv
			continue
		default:
			b.WriteByte(e) // \" \\ \/
		}
		i += 2
	}
	return b.String(), len(s), false
}
