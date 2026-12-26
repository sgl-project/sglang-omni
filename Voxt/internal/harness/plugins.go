package harness

import (
	"encoding/json"
	"strconv"
	"strings"
)

// ListsPlugins recognizes only the read-only page request. Harness asks
// for the same escalation for every plugin_manager action, even installs.
// Never infer this from the shortened detail or the approval reason.
func (step Step) ListsPlugins() bool {
	if step.Tool != "plugin_manager" || !json.Valid([]byte(step.Input)) {
		return false
	}
	d := json.NewDecoder(strings.NewReader(step.Input))
	d.UseNumber()
	if start, _ := d.Token(); start != json.Delim('{') {
		return false
	}
	// A struct or map would silently accept duplicate keys.
	seen := make(map[string]bool)
	for d.More() {
		key, _ := d.Token()
		name, _ := key.(string)
		if seen[name] {
			return false
		}
		seen[name] = true
		value, _ := d.Token()
		switch name {
		case "action":
			if value != "list_plugins" {
				return false
			}
		case "limit", "offset":
			number, _ := value.(json.Number)
			n, err := strconv.ParseUint(number.String(), 10, 53)
			if err != nil || (name == "limit" && (n < 1 || n > 100)) {
				return false
			}
		default:
			return false
		}
	}
	return seen["action"]
}
