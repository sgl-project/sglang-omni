package main

import (
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// TestHomeActivityHeatmapFillsCard: the heatmap reaches the activity card's
// right padding instead of stopping at its old fixed width.
func TestHomeActivityHeatmapFillsCard(t *testing.T) {
	state := buildHomeViewState(i18n.NewTranslator("en"), homeFixtureInput())
	tt := ui.NewTester(func(c *ui.Context) {
		pageColumn(c).Children(func() {
			fillCard(c.Key("home-activity")).Children(func() {
				ui.Column(c).Gap(px(c.Theme(), activityGap)).MinWidth(0).Children(func() {
					homeActivityCalendar(c, state.Activity, nil)
				})
			})
		})
	}, 816, 500)
	frames(tt)
	monday, ok := tt.Find("M")
	if !ok {
		t.Fatalf("no activity weekdays in %q", tt.Texts())
	}
	img := tt.Image()
	y := int(monday.Y + monday.H/2)
	inside := int(monday.X) - 2
	if inside < 0 || inside >= img.Bounds().Dx() {
		t.Fatalf("weekday at %v is outside the image", monday)
	}
	cardColor := img.RGBAAt(inside, y)
	cardLeft, _ := homeShareCardRun(img, y, inside)
	cardRight := -1
	for x := img.Bounds().Dx() - 1; x > inside; x-- {
		if img.RGBAAt(x, y) == cardColor {
			cardRight = x + 1
			break
		}
	}
	if cardRight < 0 {
		t.Fatal("no activity card background at the window's right")
	}
	gridRight := cardRight
	for x := cardRight - 1; x > inside; x-- {
		if img.RGBAAt(x, y) != cardColor {
			gridRight = x + 1
			break
		}
	}
	padding := monday.X - cardLeft
	if want := float32(cardRight) - padding; absFloat(float32(gridRight)-want) > 1 {
		t.Errorf("heatmap right edge %.1f, card inner right edge %.1f (card %.1f…%.1f, padding %.1f)",
			float32(gridRight), want, cardLeft, float32(cardRight), padding)
	}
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
		left, right := share.X-insightsPad, share.X+share.W+insightsPad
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
