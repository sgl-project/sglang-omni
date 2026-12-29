package main

import (
	"math"
	"testing"

	"github.com/egoist/mygo/ui"
)

// TestHomeHeatmapFillsActivityColumn checks the space on both sides of the
// heatmap, not just the cell size: the grid fills the column left of the
// usage separator, so its two insets stay equal at every window width.
func TestHomeHeatmapFillsActivityColumn(t *testing.T) {
	host, err := loadMeetingDemoHost("testdata/meeting")
	if err != nil {
		t.Fatal(err)
	}
	selectMeetingDemoFixture(t, host, "en/home-recent")
	tt := newMeetingDemoTester(t, host)
	theme := &ui.Theme{}
	styleTheme(theme, "")
	theme.FontSize = baseFontSize
	for _, width := range []int{windowMinWidth, 900, 1600} {
		tt.SetSize(width, 1600)
		frames(tt)
		legend, okLegend := tt.Find("Less often")
		first, okFirst := tt.Find("Aug 3, 2025 No activity")
		last, okLast := tt.Find("Jan 2, 2026 1 result 120 characters")
		stats, okStats := tt.Find("120")
		if !okLegend || !okFirst || !okLast || !okStats {
			t.Fatalf("width %d: missing heatmap geometry labels: %q", width, tt.Texts())
		}
		leftInset := first.X - legend.X - px(theme, activityDayW) - px(theme, activityGap)
		separatorX := stats.X - px(theme, sp2) - px(theme, sp6)
		columnRight := separatorX - px(theme, sp6) - 1
		rightInset := columnRight - (last.X + last.W)
		t.Logf("width %d: left inset %.4f, right inset %.4f; legend=%+v first=%+v last=%+v stats=%+v", width, leftInset, rightInset, legend, first, last, stats)
		if math.Abs(float64(leftInset-rightInset)) > 0.01 {
			t.Errorf("width %d: heatmap insets differ: left %.4f, right %.4f", width, leftInset, rightInset)
		}
	}
}
