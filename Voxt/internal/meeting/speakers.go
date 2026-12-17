package meeting

import (
	"encoding/json"
	"strings"
)

type speakerTracker struct{ names map[string]string }

func speakerNamesJSON(names map[string]string) string {
	if len(names) == 0 {
		return ""
	}
	b, _ := json.Marshal(names) // a string-to-string map is always encodable
	return string(b)
}

func cleanSpeakerName(s string) string {
	s = strings.TrimSpace(s)
	for _, suffix := range []string{" (You)", " (you)", " (Me)", "（我）", " (我)", "（您）"} {
		s = strings.TrimSuffix(s, suffix)
	}
	s = strings.TrimSpace(s)
	if s == "" || len([]rune(s)) > 80 || strings.ContainsAny(s, "\n\r\t") {
		return ""
	}
	return s
}
