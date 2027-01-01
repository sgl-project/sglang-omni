package harness

import (
	"encoding/json"
	"net/url"
	"slices"
	"strings"
)

// stringArgs are the arguments of a call, nil if one is not a string, comes
// twice or has another name. The plugin and encoding/json could each take
// another value from such a call.
func stringArgs(input string, names ...string) map[string]string {
	if !json.Valid([]byte(input)) {
		return nil
	}
	d := json.NewDecoder(strings.NewReader(input))
	if token, _ := d.Token(); token != json.Delim('{') {
		return nil
	}
	fields := map[string]string{}
	for d.More() {
		key, _ := d.Token()
		k, ok := key.(string)
		if !ok || !slices.Contains(names, k) {
			return nil
		}
		if _, dup := fields[k]; dup {
			return nil
		}
		token, _ := d.Token()
		s, ok := token.(string)
		if !ok {
			return nil
		}
		fields[k] = s
	}
	return fields
}

// browserTarget is the actual call, without trusting its description.
func (a *Ask) browserTarget() (fields map[string]string, u *url.URL) {
	fields = stringArgs(a.Step.Input, "action", "url", "part", "description", "element", "label", "value", "changes")
	action := fields["action"]
	control := action == "click" || action == "fill"
	// The plugin looks up what is missing. The card names the control by its facts.
	if control && fields["element"] == "" && fields["label"] == "" {
		return nil, nil
	}
	for _, k := range []string{"element", "label", "value", "changes"} {
		if _, ok := fields[k]; ok && !control && (k != "changes" || action != "open") {
			return nil, nil
		}
	}
	raw := fields["url"]
	u, err := url.Parse(raw)
	if err != nil || u.User != nil || u.Hostname() == "" || (u.Scheme != "https" && u.Scheme != "http") || strings.ContainsAny(raw, "\\\r\n\t") {
		return nil, nil
	}
	return fields, u
}
