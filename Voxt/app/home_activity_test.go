package main

import (
	"context"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/egoist/mygo/ui"
	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
	"github.com/sgl-project/sglang-omni/Voxt/internal/session"
	"github.com/sgl-project/sglang-omni/Voxt/internal/settings"
	"github.com/sgl-project/sglang-omni/Voxt/internal/store"
)

// untilActivity runs frames until ok, or fails after a few seconds (as
// waitFor does).
func untilActivity(t *testing.T, tt *ui.Tester, what string, ok func() bool) {
	t.Helper()
	for deadline := time.Now().Add(5 * time.Second); time.Now().Before(deadline); {
		frames(tt)
		if ok() {
			return
		}
	}
	t.Fatalf("no %s", what)
}

// TestActivityCountsHistoryThenSessions: the first read counts the
// history into the log and stores it; a later result adds to today; a
// try, a failure and an empty result do not; the history off counts
// nothing.
func TestActivityCountsHistoryThenSessions(t *testing.T) {
	a, tt := homeTester(t)
	ctx := context.Background()
	now := time.Now()
	h := a.lib.store.History()
	for i, e := range []store.Entry{
		{Kind: store.KindTranscribe, CreatedAt: now.AddDate(0, 0, -2), Status: store.StatusDone, Result: "two days ago"},
		{Kind: store.KindTranslate, CreatedAt: now.AddDate(0, 0, -1), Status: store.StatusDone, Result: "yesterday"},
		{Kind: store.KindRewrite, CreatedAt: now.AddDate(0, 0, -1), Status: store.StatusFailed},
	} {
		e.ID = "act-" + string(rune('a'+i))
		if err := h.Put(ctx, e); err != nil {
			t.Fatal(err)
		}
	}
	// Home's first visit stored a log of the empty history: forget it, as
	// a store from before the calendar has none.
	docs := a.lib.store.Documents()
	untilActivity(t, tt, "the first log stored", func() bool { _, ok, _ := docs.Get(ctx, activity.Key); return ok })
	if err := docs.Delete(ctx, activity.Key); err != nil {
		t.Fatal(err)
	}
	a.act = homeActivity{}
	a.loadActivity()
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	if got := activeDays(a.act.log); got != 2 {
		t.Fatalf("from the history: %d active days", got)
	}

	rev := func() uint64 { return a.sess.Rev + 1 }
	end := func(id string, s session.Snapshot) {
		a.sessionChanged(session.Snapshot{Rev: rev(), ID: id, Kind: store.KindTranscribe, State: session.Recording, Try: s.Try})
		s.Rev, s.ID, s.Kind = rev(), id, store.KindTranscribe
		a.sessionChanged(s)
	}
	end("done", session.Snapshot{State: session.Done, Result: "Hello."})
	end("try", session.Snapshot{State: session.Done, Result: "Hello.", Try: true})
	end("failed", session.Snapshot{State: session.Failed})
	end("rejected", session.Snapshot{State: session.Failed, Usage: session.Usage{LanguageMicros: 12000}})
	end("blank", session.Snapshot{State: session.Done, Result: "  "})
	if got := a.act.log.Get(now); got.Count != 1 || got.Cost.Micros != 12000 {
		t.Fatalf("today: %+v", got)
	}
	untilActivity(t, tt, "the log stored with today", func() bool {
		data, ok, err := a.lib.store.Documents().Get(ctx, activity.Key)
		if err != nil || !ok {
			return false
		}
		log, err := activity.Unmarshal(data)
		return err == nil && log.Get(now).Count == 1
	})

	a.prefs.Privacy.KeepHistory = false
	end("off", session.Snapshot{State: session.Done, Result: "Not kept."})
	if got := a.act.log.Get(now).Count; got != 1 {
		t.Fatalf("the history off counted a result: %d", got)
	}
}

// TestActivityPendingBeforeRead: a result that ends before the stored
// log is read is added to it once it lands.
func TestActivityPendingBeforeRead(t *testing.T) {
	a, tt := homeTester(t)
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	var stored activity.Log
	stored.Add(time.Now().AddDate(0, 0, -1), activity.Result{})
	data, _ := stored.Marshal()
	if err := a.lib.store.Documents().Put(context.Background(), activity.Key, data); err != nil {
		t.Fatal(err)
	}
	a.act = homeActivity{}
	rev := func() uint64 { return a.sess.Rev + 1 }
	a.sessionChanged(session.Snapshot{Rev: rev(), ID: "p", Kind: store.KindTranscribe, State: session.Recording})
	a.sessionChanged(session.Snapshot{Rev: rev(), ID: "p", Kind: store.KindTranscribe, State: session.Done, Result: "Hi."})
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	if got := activeDays(a.act.log); got != 2 {
		t.Fatalf("stored day and the pending result: %d active days", got)
	}
}

func TestHomeUsageNumbersAndHeatmap(t *testing.T) {
	now := time.Date(2026, 11, 20, 15, 0, 0, 0, time.Local)
	var log activity.Log
	log.Add(now, activity.Result{Chars: 120, Spoken: 120, Audio: 30 * time.Second})
	log.Add(now.AddDate(0, 0, -10), activity.Result{Chars: 30})
	log.Add(now.AddDate(0, 0, -30), activity.Result{Chars: 999})
	state := buildHomeViewState(i18n.NewTranslator("en"), homeViewStateInput{
		Activity: log, ActivityRead: true, Now: now,
	})
	want := []homeActivityStatViewState{
		{Value: "120", Label: "Today"},
		{Value: "150", Label: "30 days"},
		{Value: "240", Label: "Per minute"},
		{Value: "—", Label: "Latency"},
	}
	if state.Activity == nil || len(state.Activity.Stats) != len(want) {
		t.Fatalf("usage stats %+v, want %+v", state.Activity, want)
	}
	for index := range want {
		if state.Activity.Stats[index] != want[index] {
			t.Errorf("stat %d = %+v, want %+v", index, state.Activity.Stats[index], want[index])
		}
	}
	if len(state.Activity.Weeks) != homeActivityWeeks {
		t.Fatalf("the existing heatmap changed: %d weeks", len(state.Activity.Weeks))
	}
}

func TestHomeStatsPeriods(t *testing.T) {
	zone, err := time.LoadLocation("America/New_York")
	if err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 3, 10, 0, 30, 0, 0, zone)
	var log activity.Log
	for _, ago := range []int{-1, 0, 6, 7, 29, 30, 89, 90} {
		log.Add(now.AddDate(0, 0, -ago), activity.Result{Chars: 120, Spoken: 120, Audio: time.Minute, Cost: activity.Cost{Tracked: true, Micros: 1000, ValueDeltaMicros: 500}})
	}
	for _, tc := range []struct{ period, count, label, menuPeriod string }{
		{"1d", "120", "1 day", "1d"},
		{"1w", "240", "Last week", "1w"},
		{"7d", "240", "Last week", "1w"}, // a value saved by the previous picker
		{"", "480", "30 days", ""},
		{"30d", "480", "30 days", "30d"},
		{"1y", "840", "Last year", "1y"},
		{"all", "840", "All time", "all"},
		{"90d", "720", "90 days", "90d"}, // a value saved by the previous picker
		{"unknown", "480", "30 days", ""},
	} {
		state := buildHomeViewState(i18n.NewTranslator("en"), homeViewStateInput{Activity: log, ActivityRead: true, Now: now, StatsRange: tc.period})
		count, err := strconv.Atoi(tc.count)
		if err != nil {
			t.Fatal(err)
		}
		n := int64(count / 120)
		chart := state.Activity.Costs
		stats := state.Activity.Stats
		if chart == nil || chart.Spend.Total != homeCostAmount(n*1000) || chart.Value.Total != homeCostAmount(n*1500) || stats[4].Value != chart.Spend.Total {
			t.Fatalf("range %s: unexpected costs %+v", tc.period, chart)
		}
		if stats[1].Value != tc.count || stats[1].Label != tc.label || stats[1].Period != tc.menuPeriod || stats[0].Value != "120" || stats[2].Value != "120" {
			t.Errorf("%q: %+v", tc.period, stats)
		}
	}
}

func TestHomeActivityShowsCharacters(t *testing.T) {
	a, tester := homeTester(t)
	untilActivity(t, tester, "log read", func() bool { return a.act.loaded })
	a.act.log.Add(time.Now(), activity.Result{Chars: 12})
	a.act.gen++
	frames(tester)
	translator := i18n.CurrentTranslator()
	tester = calendarTester(a)
	frames(tester)
	tip := homeActivityDate(translator, time.Now()) + " 1 result 12 characters"
	square, ok := tester.Find(tip)
	if !ok {
		t.Fatalf("no square with its date, results and characters (%q): %q", tip, tester.Texts())
	}
	tester.Move(square.X+square.W/2, square.Y+square.H/2)
	tester.Advance(time.Second)
	if !hasExact(tester, homeActivityDate(translator, time.Now())) || !hasExact(tester, "1 result 12 characters") {
		t.Fatalf("tooltip does not show its date and characters: %q", tester.Texts())
	}
}

func TestHomeActivityViewState(t *testing.T) {
	now := time.Date(2026, 11, 20, 15, 0, 0, 0, time.Local) // a Friday
	var log activity.Log
	for _, d := range []int{-1, 0} {
		log.Add(now.AddDate(0, 0, d), activity.Result{})
	}
	for range 12 {
		log.Add(now.AddDate(0, 0, -3), activity.Result{})
	}
	log.Add(now.AddDate(0, -9, 0), activity.Result{}) // before this page
	tr := i18n.NewTranslator("en")
	state := buildHomeActivityViewState(tr, log, 0, now, homeUsage{}, "")
	if len(state.Weeks) != homeActivityWeeks || !state.CanBack || state.CanForward || state.Levels != activity.Levels {
		t.Fatalf("%d weeks, back %v forward %v", len(state.Weeks), state.CanBack, state.CanForward)
	}
	last := state.Weeks[len(state.Weeks)-1]
	if friday := last[5]; friday.Level != 1 || friday.Future || friday.Date != "Nov 20, 2026" || friday.Count != "1 result" {
		t.Fatalf("today %+v", friday)
	}
	if tuesday := last[2]; tuesday.Level != 4 {
		t.Fatalf("12 results: %+v", tuesday)
	}
	if saturday := last[6]; !saturday.Future {
		t.Fatalf("tomorrow is not future: %+v", saturday)
	}
	if monday := last[1]; monday.Date != "Nov 16, 2026" || monday.Count != "No activity" {
		t.Fatalf("an empty day: %q %q", monday.Date, monday.Count)
	}
	if n := len(state.Months); n < 5 || state.Months[n-1].Label != "Nov" {
		t.Fatalf("months %+v", state.Months)
	}
	zh := buildHomeActivityViewState(i18n.NewTranslator("zh-Hans"), log, 0, now, homeUsage{}, "")
	if day := zh.Weeks[len(zh.Weeks)-1][5]; day.Date != "2026年11月20日" || day.Count != "1 次" || zh.Weekdays[1] != "一" {
		tip := day.Date + " " + day.Count
		t.Fatalf("zh-Hans: %q %q", tip, zh.Weekdays)
	}
	older := buildHomeActivityViewState(tr, log, 1, now, homeUsage{}, "")
	if !older.CanForward || older.Weeks[len(older.Weeks)-1][5].Date != "Jun 19, 2026" {
		t.Fatalf("a page back: forward %v, %q", older.CanForward, older.Weeks[len(older.Weeks)-1][5].Date)
	}
}

// Exercise the calendar controls separately from the embedded share card.
func calendarTester(a *app) *ui.Tester {
	return ui.NewTester(func(c *ui.Context) {
		act := buildHomeActivityViewState(i18n.CurrentTranslator(), a.act.log, a.act.page, a.now(), a.hm.usage, a.prefs.Appearance.HomeStatsRange)
		ui.Column(c).Width(620).Children(func() {
			homeActivityCalendar(c, &act, a)
			ui.Row(c).Children(func() { homeActivityNumbers(c, act.Stats, a) })
		})
	}, 760, 600)
}

func TestHomeActivityShows(t *testing.T) {
	a, tt := homeTester(t)
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	a.act.log.Add(time.Now(), activity.Result{})
	a.act.gen++
	frames(tt)
	heading, hasActivity := tt.Find("Activity")
	models, hasModels := tt.Find("Models")
	if !hasActivity || !hasModels || heading.Y <= models.Y {
		t.Fatal("expected Activity below Models")
	}
	title := a.insightsFaceOf(0, a.now()).Title
	if !hasExact(tt, title) || hasExact(tt, "Less often") {
		t.Fatal("expected only the first share card on Home")
	}
	if !hasExact(tt, "Share") || hasExact(tt, "View activity details") || hasExact(tt, "Show overview") {
		t.Fatal("Home should offer only Share beside Activity")
	}
}

func TestHomeCalendarControls(t *testing.T) {
	a, home := homeTester(t)
	untilActivity(t, home, "log read", func() bool { return a.act.loaded })
	a.act.log.Add(time.Now(), activity.Result{})
	tt := calendarTester(a)
	frames(tt)
	for _, s := range []string{"Less often", "More often"} {
		if !hasExact(tt, s) {
			t.Errorf("no %q: %q", s, firstTexts(tt))
		}
	}
	for _, period := range []struct{ before, after, setting string }{
		{"30 days", "1 day", "1d"},
		{"1 day", "Last week", "1w"},
		{"Last week", "30 days", ""},
		{"30 days", "Last year", "1y"},
		{"Last year", "All time", "all"},
		{"All time", "30 days", ""},
	} {
		clickControl(t, tt, period.before)
		if err := tt.ChooseMenuItem(period.after); err != nil {
			t.Fatal(err)
		}
		frames(tt)
		if !hasExact(tt, period.after) || a.settings.Get().Appearance.HomeStatsRange != period.setting {
			t.Fatalf("range did not change to %s", period.after)
		}
	}
	tr := i18n.CurrentTranslator()
	today := homeActivityDate(tr, time.Now()) + " " + homeActivityCount(tr, 1)
	if _, ok := tt.Find(today); !ok {
		t.Fatalf("no square for today (%q)", today)
	}
	a.act.log.Add(time.Now().AddDate(-1, 0, 0), activity.Result{})
	a.act.gen++
	click(t, tt, "Earlier weeks")
	if a.act.page != 1 {
		t.Fatalf("page %d", a.act.page)
	}
	click(t, tt, "Later weeks")
	if a.act.page != 0 {
		t.Fatalf("back to today: page %d", a.act.page)
	}

}

func TestHomeShowsSharedInsightsWithoutShareClick(t *testing.T) {
	a, tt := homeTester(t)
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	frames(tt)
	if a.share.insights.open {
		t.Fatal("the share deck was opened to render Home")
	}
	if !hasExact(tt, "Me and Voxt, lately") {
		t.Fatalf("Home does not show the shared insights card: %q", tt.Texts())
	}
}

// TestActivityPendingSeenByTheCount: a result that ended while the first
// count read the history is added once: not again when the count saw its
// entry, and when the count read that day before the entry was written.
func TestActivityPendingSeenByTheCount(t *testing.T) {
	a, tt := homeTester(t)
	ctx := context.Background()
	docs := a.lib.store.Documents()
	untilActivity(t, tt, "the first log stored", func() bool { _, ok, _ := docs.Get(ctx, activity.Key); return ok })
	if err := docs.Delete(ctx, activity.Key); err != nil {
		t.Fatal(err)
	}
	now := time.Now()
	if err := a.lib.store.History().Put(ctx, store.Entry{ID: "counted", Kind: store.KindTranscribe, CreatedAt: now, Status: store.StatusDone, Result: "In the history."}); err != nil {
		t.Fatal(err)
	}
	a.act = homeActivity{loading: true} // the count is on its way
	a.recordActivity(session.Snapshot{ID: "counted", State: session.Done, Usage: session.Usage{LanguageMicros: 800}, Result: "In the history.", StartedAt: now})
	a.recordActivity(session.Snapshot{ID: "missed", State: session.Done, Usage: session.Usage{LanguageMicros: 1200}, Result: "Written after the count.", StartedAt: now})
	a.recordExtraUsage(now, session.Usage{LanguageMicros: 400})
	a.act.loading = false
	a.loadActivity()
	untilActivity(t, tt, "log read", func() bool { return a.act.loaded })
	if got := a.act.log.Get(now).Cost.Micros; got != 2400 || a.act.log.Cost.Micros != got {
		t.Fatalf("pending costs: day %d, total %d", got, a.act.log.Cost.Micros)
	}
	if got := a.act.log.Get(now).Count; got != 2 {
		t.Fatalf("today counted %d, want the history's entry once and the missed result", got)
	}
}

// activeDays is how many days of the log had a result.
func activeDays(log activity.Log) int {
	n := 0
	for _, day := range log.Days {
		if day.Count > 0 {
			n++
		}
	}
	return n
}

func TestHomeSessionCosts(t *testing.T) {
	a := new(app)
	a.prefs.Privacy.KeepHistory = true
	a.act.loaded = true
	now := time.Now()
	total := func() homeActivityStatViewState {
		t.Helper()
		data, err := a.act.log.Marshal()
		if err != nil {
			t.Fatal(err)
		}
		log, err := activity.Unmarshal(data)
		if err != nil {
			t.Fatal(err)
		}
		state := buildHomeViewState(i18n.NewTranslator("en"), homeViewStateInput{Activity: log, ActivityRead: true, KeepHistory: true, Now: now})
		stats := state.Activity.Stats
		return stats[len(stats)-1]
	}
	s := session.Snapshot{State: session.Done, Result: "hello", StartedAt: now, Timings: session.Timings{Audio: time.Minute}}
	a.recordActivity(s)
	if got := total(); got.Value != "$0.00" {
		t.Fatal(got)
	}
	s.SpeechSetup = settings.Provider{ID: "openai", Model: "gpt-transcribe"}
	// A minute was sent after trimming silence from a longer recording.
	s.Timings.Audio, s.Timings.Sent = 2*time.Minute, time.Minute
	s.LanguageMicros = 500
	a.recordActivity(s)
	s.Timings.Audio, s.Timings.Sent = time.Minute, 0
	s.SpeechSetup = settings.Provider{ID: "gemini", Model: "gemini-transcribe-live-1"}
	s.LanguageMicros = 0
	a.recordActivity(s)
	if got := total(); !got.IsCost || got.Value != "$0.0114" || got.Label != "Estimated spend" {
		t.Fatal(got)
	}
	s.MissingRate = true
	s.Timings.Audio = 0
	a.recordActivity(s)
	if got := total(); got.Value != "$0.0114" || got.Label != "Estimated spend (partial)" {
		t.Fatal(got)
	}
}

func TestHomeRetryUsage(t *testing.T) {
	a := new(app)
	a.act.loaded = true
	a.prefs.Privacy.KeepHistory = true
	now := time.Now()
	yesterday := now.AddDate(0, 0, -1)
	a.recordActivity(session.Snapshot{State: session.Done, Result: "first", StartedAt: yesterday, Timings: session.Timings{Audio: time.Minute}})
	before := a.act.log.Get(yesterday)
	usage := session.Usage{LanguageMicros: 12000, SpeechSetup: settings.Provider{ID: "openai", Model: "gpt-transcribe"}}
	usage.SpeechUsage.Seconds = 40
	a.recordExtraUsage(now, usage)
	a.prefs.Privacy.KeepHistory = false
	a.recordExtraUsage(now, usage)
	day := a.act.log.Get(now)
	if day.Cost.Micros != 15000 || day.Cost.SpeechMicros != 3000 || a.act.log.Cost.Micros != 15000 {
		t.Fatalf("retry costs %+v", day.Cost)
	}
	if day.Count != 0 || day.AudioMS != 0 || day.Chars != 0 || a.act.log.Get(yesterday) != before {
		t.Fatal("retry changed activity counts")
	}
}

func TestHomeDailySpend(t *testing.T) {
	now := time.Date(2026, 1, 2, 12, 0, 0, 0, time.Local)
	tr := i18n.NewTranslator("en")
	log := activity.Log{Cost: activity.Cost{Tracked: true, Micros: 90000}}
	add := func(back int, cost activity.Cost) {
		log.Add(now.AddDate(0, 0, -back), activity.Result{Cost: cost})
	}
	add(30, activity.Cost{Tracked: true, Micros: 30000})
	add(0, activity.Cost{Tracked: true})
	first := activity.DayKey(now.AddDate(0, 0, -29))
	if homeDailyCosts(tr, log, now, first).Spend.Total != "$0.00" {
		t.Fatal("old totals and free activity should not draw bars")
	}
	add(29, activity.Cost{Tracked: true, Micros: 2000, SpeechMicros: 2000})
	add(0, activity.Cost{Tracked: true, Micros: 1000, SpeechMicros: 1000, SpeechValueDelta: -1000, ValueDeltaMicros: -1000})
	add(0, activity.Cost{Tracked: true, Micros: 3000})
	data, err := log.Marshal()
	if err != nil {
		t.Fatal(err)
	}
	restored, err := activity.Unmarshal(data)
	if err != nil {
		t.Fatal(err)
	}
	costs := homeDailyCosts(tr, restored, now, first)
	if costs.Value.Total != "$0.0050" || costs.Value.Days[29].Speech != 0 || costs.Value.Days[29].Language != 1 {
		t.Fatal("API value must use the speech reference amount")
	}
	chart := costs.Spend
	if len(chart.Days) != 30 || chart.Total != "$0.0060" || chart.Peak != "$0.0040" {
		t.Fatalf("unexpected 30-day spend: %+v", chart)
	}
	if chart.Days[0].Speech != 0.5 || chart.Days[1].Detail != "" || chart.Days[29].Speech != 0.25 || chart.Days[29].Language != 0.75 {
		t.Fatalf("unexpected daily segments: %+v", chart.Days)
	}
	add(5, activity.Cost{Tracked: true, MissingRate: true})
	if got := homeDailyCosts(i18n.NewTranslator("zh-Hans"), log, now, first).Spend.Label; got != "预计支出（部分）" {
		t.Fatal(got)
	}
	add(0, activity.Cost{Tracked: true, MissingRate: true, MissingValue: true})
	partial := homeDailyCosts(tr, log, now, first)
	detail := partial.Spend.Days[29].Detail
	if !strings.Contains(detail, "Speech recognition $0.0010") || !strings.Contains(detail, "Language models $0.0030") ||
		!strings.Contains(partial.Value.Days[29].Detail, "Language models $0.0030") {
		t.Fatalf("partial breakdown: %q", detail)
	}
}
