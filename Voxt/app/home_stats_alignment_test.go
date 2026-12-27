package main

import (
	"math"
	"testing"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
)

// TestHomeStatsSerifNumbersShareBaseline: mixed Latin and CJK values must
// not change height or baseline in the reading serif. The long duration is
// the case that exposed the CJK fallback line-height difference.
func TestHomeStatsSerifNumbersShareBaseline(t *testing.T) {
	a, tt := homeTester(t)
	previousLocale := i18n.Locale()
	i18n.SetLocale("zh-Hans")
	t.Cleanup(func() { i18n.SetLocale(previousLocale) })
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	a.updateSettings(func(s *settings.Settings) { s.Appearance.Font = settings.FontSerif })
	a.act.log.Add(time.Now(), activity.Result{Chars: 435840, Spoken: 435840, Audio: 3 * time.Hour})
	a.act.gen++
	frames(tt)

	values := []string{"435,840", "178 小时 36 分钟", "2,421"}
	var first struct {
		y, h float32
	}
	for i, value := range values {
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
