package harness

import "testing"

func TestInterruptedChanges(t *testing.T) {
	for _, tc := range []struct {
		step              Step
		review, uncertain bool
	}{
		{Step{Tool: "edit", Done: true}, false, false},
		{Step{Tool: "write"}, true, true},
		{Step{Tool: "apply_patch", Done: true, Failed: true}, true, true},
		{Step{Tool: "write", Done: true, Denied: true}, true, true},
		{Step{Tool: "send_email", Done: true}, true, false},
		{Step{Tool: "send_email", Done: true, Failed: true}, true, true},
		{Step{Tool: "voxt_computer", Input: `{"action":"read"}`}, false, false},
		{Step{Tool: "voxt_browser", Input: `{"action":"read","action":42}`}, true, true},
		{Step{Tool: "voxt_browser", Input: `{"action":"click"}`}, true, true},
		{Step{Tool: "unknown"}, true, true},
	} {
		snap := Snapshot{State: Working, Steps: []Step{tc.step, {Tool: "read", Done: true}}}
		if tc.step.NeedsReview() != tc.review || snap.uncertainChange() != tc.uncertain {
			t.Errorf("incorrect recovery for %+v", tc.step)
		}
		if !tc.uncertain {
			continue
		}
		s := New(Config{})
		s.snap = snap
		s.idle = true
		s.end.Kind = "completed"
		s.snap.Said = []Said{{Text: "Check the outcome."}}
		s.atRest()
		if s.nudged || s.snap.State != Waiting || s.snap.Result != "Check the outcome." {
			t.Fatalf("continued an uncertain change: %+v", tc.step)
		}
	}
}
