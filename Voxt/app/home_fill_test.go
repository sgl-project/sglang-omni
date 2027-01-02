package main

import (
	"image"
	"image/color"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
)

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

// TestHomeHeatmapsStayCompact covers the shared share-card renderer: an
// oversized deck input must not survive as a heatmap cell wider than 12pt.
func TestHomeHeatmapsStayCompact(t *testing.T) {
	face := homeShareCardTestFace()
	inks := insightsThemeInks(face.Theme)
	img := ui.Render(func(c *ui.Context) {
		// The deck's days card used to pass 17pt cells here. The shared
		// renderer must keep them compact no matter where it is placed.
		insightsCalendar(c, &face, inks, 2*time.Second, 17, 4, 4.5, true)
	}, 600, 300, 1)
	if hasSolidCell(img, rgbaOf(inks.Accent), 13, 4) {
		t.Error("a heatmap cell wider than 12pt survived the shared renderer's cap")
	}
}

// TestHomeSummaryHeatmapStaysNineCells: the deck's 12pt cap must not enlarge
// the summary card's original squares or push them out of the days tile.
func TestHomeSummaryHeatmapStaysNineCells(t *testing.T) {
	face := homeShareCardTestFace()
	inks := insightsThemeInks(face.Theme)
	img := ui.Render(func(c *ui.Context) {
		insightsCardFace(c, &face, insightsSettled, false)
	}, insightsCardW, insightsCardH, 1)
	accent := rgbaOf(inks.Accent)
	if !hasSolidCell(img, accent, 7, 7) {
		t.Error("summary heatmap has no full-strength 9pt cell")
	}
	if hasSolidCell(img, accent, 10, 4) {
		t.Error("summary heatmap cell exceeds 9pt and overflows its days tile")
	}
}

func hasSolidCell(img *image.RGBA, want color.RGBA, width, height int) bool {
	for y := 0; y+height <= img.Bounds().Dy(); y++ {
		for x := 0; x+width <= img.Bounds().Dx(); x++ {
			if img.RGBAAt(x, y) != want {
				continue
			}
			solid := true
			for dy := 0; dy < height && solid; dy++ {
				for dx := 0; dx < width; dx++ {
					if img.RGBAAt(x+dx, y+dy) != want {
						solid = false
						break
					}
				}
			}
			if solid {
				return true
			}
		}
	}
	return false
}
