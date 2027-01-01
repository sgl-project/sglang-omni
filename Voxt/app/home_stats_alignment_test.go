package main

import (
	"math"
	"testing"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestHomeStatsSerifNumbersShareBaseline: mixed Latin and CJK values must
// not change height or baseline in the reading serif. The long duration is
// the case that exposed the CJK fallback line-height difference.
func TestHomeStatsSerifNumbersShareBaseline(t *testing.T) {
	// Stats stack vertically. Compare the same row across frames to catch
	// baseline shifts when a value includes fallback glyphs.
	stats := []homeActivityStatViewState{{Label: "时长"}, {Value: "42", Label: "今天"}}
	tt := ui.NewTester(func(c *ui.Context) {
		th := *c.Theme()
		styleTheme(&th, "")
		th.Font = settings.ResolveFont(settings.FontSerif)
		c.SetTheme(&th)
		ui.Row(c).Children(func() { homeActivityNumbers(c, stats, nil) })
	}, 600, 240)
	values := []string{"435,840", "178 小时 36 分钟", "2,421"}
	var first struct {
		y, h float32
	}
	for i, value := range values {
		stats[0].Value = value
		frames(tt)
		rect, ok := tt.Find(value)
		if !ok {
			t.Fatalf("no home stat %q in %q", value, tt.Texts())
		}
		if i == 0 {
			first.y, first.h = rect.Y, rect.H
			continue
		}
		if math.Abs(float64(rect.Y-first.y)) > 0.01 {
			t.Errorf("%q starts at y=%.4f, want %.4f (difference %.4f)", value, rect.Y, first.y, rect.Y-first.y)
		}
		if math.Abs(float64(rect.H-first.h)) > 0.01 {
			t.Errorf("%q height=%.4f, want %.4f (difference %.4f)", value, rect.H, first.h, rect.H-first.h)
		}
	}
}

// TestHomeStatsNumbersAndCaptionsShareRow: a duration and its caption share a row.
func TestHomeStatsNumbersAndCaptionsShareRow(t *testing.T) {
	stats := []homeActivityStatViewState{{Value: "178 小时 36 分钟", Label: "比打字省下"}}
	tt := ui.NewTester(func(c *ui.Context) {
		th := *c.Theme()
		styleTheme(&th, "")
		c.SetTheme(&th)
		ui.Row(c).Children(func() { homeActivityNumbers(c, stats, nil) })
	}, 600, 240)
	frames(tt)
	value, ok := tt.Find("178 小时 36 分钟")
	if !ok {
		t.Fatalf("no large duration in %q", tt.Texts())
	}
	caption, ok := tt.Find("比打字省下")
	if !ok {
		t.Fatalf("no caption in %q", tt.Texts())
	}
	if caption.X < value.X+value.W || caption.Y >= value.Y+value.H {
		t.Errorf("expected caption %v beside value %v", caption, value)
	}
}
