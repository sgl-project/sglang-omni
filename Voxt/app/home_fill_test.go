package main

import "testing"

func TestHomeFillSectionOrder(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/home-recent")
	tt := newMeetingDemoTester(t, host)
	for _, width := range []int{windowMinWidth, windowWidth, 1600} {
		tt.SetSize(width, 1600)
		frames(tt)
		activity, okActivity := tt.Find("Activity")
		button, okButton := tt.Find("Share")
		recent, okRecent := tt.Find("Recent transcripts")
		row, okRow := tt.Find("The design review moves to Thursday.")
		legend, okLegend := tt.Find("Less often")
		stats, okStats := tt.Find("120")
		if !okActivity || !okButton || !okRecent || !okRow || !okLegend || !okStats || hasExact(tt, "Me and Voxt, lately") {
			t.Fatalf("width %d: unexpected Home content: %q", width, tt.Texts())
		}
		day, ok := tt.Find("Aug 3, 2025 No activity")
		last, hasLast := tt.Find("Latency")
		if !ok || !hasLast || day.W > 12.01 || day.W <= 0 || stats.X <= day.X+day.W || last.Y <= stats.Y || last.Y >= recent.Y {
			t.Errorf("width %d: expected compact calendar with stats on right: day=%v stats=%v latency=%v", width, day, stats, last)
		}
		if !(activity.Y < legend.Y && button.Y < legend.Y && activity.Y < stats.Y && legend.Y < recent.Y && stats.Y < recent.Y && recent.Y < row.Y) {
			t.Errorf("width %d: expected Activity and Share above calendar, stats and recent transcripts", width)
		}
	}
}

// TestHomeRecentEmptyState: no history leaves one existing hint in the
// recent section, not a large blank area or a second empty-state design.
func TestHomeRecentEmptyState(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/home-empty")
	tt := newMeetingDemoTester(t, host)
	if !tt.HasText("Speak anywhere and Voxt types at your cursor") {
		t.Errorf("empty recent section has no hint: %q", tt.Texts())
	}
	if tt.HasText("The design review moves to Thursday.") {
		t.Error("empty recent section shows a record")
	}
}
