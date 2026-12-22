package harness

import "encoding/json"

// NeedsReview reports whether continuing a stopped turn needs fresh user
// instructions. An interrupted write may already have changed the file.
// Saved browser actions omit their input and cannot be assumed read-only.
func (step Step) NeedsReview() bool {
	switch step.Tool {
	case "read", "read_image", "glob", "grep", "web_search", "job_list", "job_output", "present":
		return false
	case "edit", "write", "apply_patch":
		return !step.Done || step.Failed || step.Denied
	case "voxt_browser", "voxt_computer":
		var args struct{ Action string }
		return json.Unmarshal([]byte(step.Input), &args) != nil || args.Action != "read"
	default:
		return true
	}
}

// A spoken follow-up can end a turn before its plan finishes. Do not
// prompt the agent to continue a change whose outcome is uncertain.
func (s Snapshot) uncertainChange() bool {
	for _, step := range s.Steps {
		if (!step.Done || step.Failed || step.Denied) && step.NeedsReview() {
			return true
		}
	}
	return false
}
