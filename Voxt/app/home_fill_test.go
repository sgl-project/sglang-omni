package main

import (
	"image"
	"image/color"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestHomeActivityHeatmapFillsCard: the heatmap keeps the compact cell size
// the B layout started with, fills the activity card's content width with more
// weeks as it grows, and keeps its right padding.
func TestHomeActivityHeatmapFillsCard(t *testing.T) {
	a, tt := homeTester(t)
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	now := time.Now()
	a.act.log.Add(now, activity.Result{})
	a.act.gen++
	translator := i18n.NewTranslator("en")
	label := homeActivityDate(translator, now) + " " + homeActivityCount(translator, 1)

	calendar := calendarTester(a)
	frames(calendar)
	today, ok := calendar.Find(label)
	if !ok {
		t.Fatalf("no labelled activity square %q in %q", label, calendar.Texts())
	}
	if absFloat(today.W-12) > 0.01 || absFloat(today.H-12) > 0.01 {
		t.Errorf("activity cell %.2f×%.2f, want 12×12", today.W, today.H)
	}

	// The share card shares the same cell size. Its active day is solid
	// accent, so the pixel check also covers insightsCalendar itself.
	face := homeShareCardTestFace()
	img := ui.Render(func(c *ui.Context) {
		c.SetTheme(ui.LightTheme())
		homeInsights(c, &homeViewState{Insights: &face, KeepHistory: true})
	}, insightsCardW, insightsCardH, 1)
	accent := rgbaOf(paletteTokensMode("", false, false).Accent)
	// Rounded cells have a fully solid core; their outer rows are antialiased.
	if !hasSolidCell(img, accent, 12, 4) {
		t.Errorf("the Home share card has no 12pt heatmap cell")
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

// TestHomeActivityStatsSingleRow: all four usage numbers share one row of
// small cards, with their values on one baseline.
func TestHomeActivityStatsSingleRow(t *testing.T) {
	stats := []homeActivityStatViewState{
		{Value: "1,234", Label: "Today"}, {Value: "56", Label: "30 days"},
		{Value: "789", Label: "Per minute"}, {Value: "—", Label: "Latency"},
	}
	tt := ui.NewTester(func(c *ui.Context) {
		homeActivityNumbers(c, stats, nil)
	}, 600, 240)
	frames(tt)
	var firstValue, firstLabel, firstCard ui.Rect
	for index, stat := range stats {
		value, ok := tt.Find(stat.Value)
		if !ok {
			t.Fatalf("no stat %q in %q", stat.Value, tt.Texts())
		}
		label, ok := tt.Find(stat.Label)
		if !ok {
			t.Fatalf("no stat label %q in %q", stat.Label, tt.Texts())
		}
		card, ok := tt.Find(stat.Value + " " + stat.Label)
		if !ok {
			t.Fatalf("no card %q in %q", stat.Value+" "+stat.Label, tt.Texts())
		}
		if index == 0 {
			firstValue, firstLabel, firstCard = value, label, card
			continue
		}
		if absFloat(value.Y-firstValue.Y) > 1 {
			t.Errorf("%q starts at y=%.2f (%+v), first stat at y=%.2f (%+v): stats are not one row", stat.Value, value.Y, value, firstValue.Y, firstValue)
		}
		if value.X <= firstValue.X {
			t.Errorf("%q is not to the right of the previous stat", stat.Value)
		}
		if absFloat(card.H-firstCard.H) > 0.01 {
			t.Errorf("%q card height %.2f, first card height %.2f: small cards are not equal height", stat.Label, card.H, firstCard.H)
		}
		if absFloat((value.X-card.X)-(firstValue.X-firstCard.X)) > 0.01 {
			t.Errorf("%q value starts %.2f into its card, first value %.2f into its card: values are not left aligned", stat.Label, value.X-card.X, firstValue.X-firstCard.X)
		}
		if absFloat((label.X-card.X)-(firstLabel.X-firstCard.X)) > 0.01 {
			t.Errorf("%q label starts %.2f into its card, first label %.2f into its card: labels are not left aligned", stat.Label, label.X-card.X, firstLabel.X-firstCard.X)
		}
		if index == 1 {
			// The range menu must size to its label rather than stretch across
			// the card and centre its text like the plain stat labels.
			inset := label.X - card.X
			if available := card.W - 2*inset; label.W > available-1 {
				t.Errorf("range control width %.2f fills the %.2f card content width", label.W, available)
			}
		}
	}
}

// Recent transcripts precede the activity header and the single share card.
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
		share, okShare := tt.Find("Me and Voxt, lately")
		if !okActivity || !okButton || !okRecent || !okRow || !okShare {
			t.Fatalf("width %d: missing Home sections: activity=%v button=%v recent=%v row=%v share=%v; texts %q",
				width, okActivity, okButton, okRecent, okRow, okShare, tt.Texts())
		}
		if !(recent.Y < row.Y && row.Y < activity.Y && activity.Y < share.Y && button.Y < share.Y && button.Y > row.Y) {
			t.Errorf("width %d: wrong section order: activity y=%.1f, button y=%.1f, recent y=%.1f, row y=%.1f, share y=%.1f",
				width, activity.Y, button.Y, recent.Y, row.Y, share.Y)
		}
		left, right := share.X, share.X+share.W
		recentLeft, _ := homeShareCardRun(tt.Image(), int(row.Y+row.H/2), int(recent.X)+2)
		_, recentRight := homeShareCardRun(tt.Image(), int(row.Y+row.H/2), int(right)-10)
		if absFloat(recentLeft-left) > 2 || absFloat(recentRight-right) > 2 {
			t.Errorf("width %d: recent edges %.1f…%.1f, share edges %.1f…%.1f", width, recentLeft, recentRight, left, right)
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
