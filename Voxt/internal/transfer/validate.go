package transfer

import (
	"bytes"
	"encoding/hex"
	"errors"
	"net/url"
	"regexp"
	"slices"
	"strings"

	"github.com/sgl-project/sglang-omni/Voxt/internal/appctx"
	"github.com/sgl-project/sglang-omni/Voxt/internal/llm"
	"github.com/sgl-project/sglang-omni/Voxt/internal/providers"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/snippet"
)

var (
	errValue   = errors.New("unsupported value or size")
	langTag    = regexp.MustCompile(`^[a-zA-Z]{2,8}(-[a-zA-Z0-9]{1,8}){0,5}$`)
	hexColor   = regexp.MustCompile(`^#[0-9a-fA-F]{6}$`)
	modelID    = regexp.MustCompile(`^[a-zA-Z0-9_][a-zA-Z0-9._:@+-]{0,199}$`)
	secretPath = regexp.MustCompile(`(?i)(?:sk-|api[_-]?key[=:/]|token[=:/]|password[=:/]|bearer[ +]|[a-z0-9_-]{36,})`)
)

func validDevice(s string) bool {
	_, err := hex.DecodeString(s)
	return len(s) == 32 && s == strings.ToLower(s) && err == nil
}

func validOption(r Item) bool {
	isLanguage := func(s string) bool { return s == "" || langTag.MatchString(s) }
	switch fields[r.ID].typ {
	case "bool":
		_, err := strictValue[bool](r.Value)
		return err == nil
	case "count":
		n, err := strictValue[int](r.Value)
		return err == nil && n >= 0 && n <= 10000
	case "opacity":
		n, err := strictValue[float64](r.Value)
		return err == nil && n >= 0.5 && n <= 1
	case "languages":
		values, err := strictValue[[]string](r.Value)
		if err != nil || len(values) > 512 {
			return false
		}
		for _, tag := range values {
			if !isLanguage(tag) {
				return false
			}
		}
		return true
	}
	s, err := strictValue[string](r.Value)
	if err != nil || strings.ContainsRune(s, 0) {
		return false
	}
	switch fields[r.ID].typ {
	case "text":
		return len(s) <= 1<<20
	case "language", "interface":
		return isLanguage(s)
	case "theme":
		return slices.Contains(settings.Themes, s)
	case "color":
		return hexColor.MatchString(s)
	case "position":
		return s == "bottom" || s == "top"
	case "model":
		return s == "" || modelID.MatchString(s)
	}
	return false
}

func goodLabel(s string, maxLen int) bool {
	return strings.TrimSpace(s) != "" && len(s) <= maxLen && !strings.ContainsAny(s, "\x00\r\n")
}

func validateItem(r Item) error {
	switch r.Kind {
	case "option":
		if !validOption(r) {
			return errValue
		}
	case "profile":
		n, err := strictValue[string](r.Value)
		if err != nil || !goodLabel(n, 1000) {
			return errValue
		}
	case "term":
		t, err := strictValue[word](r.Value)
		if err != nil || !goodLabel(t.Term, 8192) || len(t.Note) > 1<<18 || len(t.Aliases) > 1024 {
			return errValue
		}
		for _, a := range t.Aliases {
			if !goodLabel(a, 8192) {
				return errValue
			}
		}
	case "snippet":
		p, err := strictValue[phrase](r.Value)
		if err != nil || snippet.Check(snippet.List{}, snippet.Snippet{ID: r.ID, Trigger: p.Trigger, Text: p.Text}) != "" {
			return errValue
		}
	case "rule":
		s, err := strictValue[scene](r.Value)
		if err != nil || !goodLabel(s.Name, 4096) || len(s.URLs) > 2000 || len(s.Apps) > 2000 || len(s.Prompt) > 1<<20 {
			return errValue
		}
		if s.Cleanup != "" && s.Cleanup != appctx.CleanupOn && s.Cleanup != appctx.CleanupOff {
			return errValue
		}
		for _, u := range s.URLs {
			if !safePattern(u) {
				return errValue
			}
		}
		for _, a := range s.Apps {
			if !goodLabel(a, 1000) || strings.ContainsAny(a, "/\\") {
				return errValue
			}
		}
	case "provider":
		ns, id, _ := strings.Cut(r.ID, ".")
		p, err := strictValue[settings.Provider](r.Value)
		if err != nil || id != p.ID {
			return errValue
		}
		clean, ok := portableProvider(ns, p)
		if !ok || !bytes.Equal(marshal(p), marshal(clean)) {
			return errValue
		}
	case "keys":
		if r.ID != "features" || !validKeys(r.Value) {
			return errValue
		}
	default:
		return errValue
	}
	return nil
}

func safePattern(p string) bool {
	return len(p) <= 4096 && !strings.ContainsAny(p, "?#@\x00\r\n") && appctx.CheckPattern(p) == nil
}

// Resolve using the same preset table as the app. This never opens a socket.
func endpoint(ns string, p settings.Provider) string {
	switch ns {
	case "llm":
		a, err := providers.Config(p).Resolve()
		if err != nil || a.SignIn {
			return ""
		}
		return a.BaseURL
	case "asr":
		a, ok := providers.LookupSpeech(p.ID)
		if !ok {
			return ""
		}
		if p.Endpoint != "" {
			return p.Endpoint
		}
		return a.EndpointOf(p.Model)
	}
	return ""
}

func safeEndpoint(raw string) bool {
	u, err := url.Parse(raw)
	return err == nil && len(raw) <= 2048 && u.Hostname() != "" && u.User == nil && u.RawQuery == "" && !u.ForceQuery && u.Fragment == "" &&
		!strings.ContainsAny(raw, "#\\\r\n\t ") && !secretPath.MatchString(u.Path) &&
		(u.Scheme == "https" || u.Scheme == "wss" || ((u.Scheme == "http" || u.Scheme == "ws") && (u.Hostname() == "localhost" || u.Hostname() == "127.0.0.1" || u.Hostname() == "::1")))
}

func portableProvider(ns string, p settings.Provider) (settings.Provider, bool) {
	if !modelID.MatchString(p.ID) || len(p.Model) > 512 || strings.ContainsAny(p.Model, "\x00\r\n\\") || strings.HasPrefix(p.Model, "/") || secretPath.MatchString(p.Model) {
		return settings.Provider{}, false
	}
	if ns == "llm" {
		if _, ok := llm.LookupPreset(p.ID); !ok {
			return settings.Provider{}, false
		}
		if !slices.Contains([]string{"", "messages", "responses", "chat"}, p.APIFormat) {
			return settings.Provider{}, false
		}
		p.SpeechTransport = ""
	} else if ns == "asr" {
		if !slices.Contains([]string{"", "websocket", "sse", "batch"}, p.SpeechTransport) {
			return settings.Provider{}, false
		}
	} else {
		return settings.Provider{}, false
	}
	if p.Endpoint != "" && !safeEndpoint(p.Endpoint) || !safeEndpoint(endpoint(ns, p)) {
		return settings.Provider{}, false
	}
	p.AppID = ""
	p.Generation.ExtraBodyJSON = ""
	p.Generation.JSONSchema = ""
	if p.Generation.ResponseFormat == "jsonSchema" {
		p.Generation.ResponseFormat = ""
	}
	if providers.CheckGeneration(p.Generation) != nil {
		return settings.Provider{}, false
	}
	return p, true
}
