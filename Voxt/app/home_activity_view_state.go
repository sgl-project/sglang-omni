package main

import (
	"fmt"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// homeActivityWeeks is how many weeks a calendar page shows: about five
// months, so the days keep a readable size beside the numbers.
const homeActivityWeeks = 22

// homeActivityStatViewState is one of the numbers beside the calendar:
// "12,345" and "characters".
type homeActivityStatViewState struct {
	IsCost bool   `json:"is_cost,omitempty"`
	Period string `json:"period,omitempty"`
	Value  string `json:"value"`
	Label  string `json:"label"`
}

type homeActivityDayViewState struct {
	// Level is the square's shade (activity.Level); Future a day after
	// today, drawn empty.
	Level int `json:"level"`
	// Date, Count and Characters are the square's tooltip: its day, its
	// results or that it had none, and the characters those results wrote.
	Date       string `json:"date"`
	Count      string `json:"count"`
	Characters string `json:"characters,omitempty"`
	Future     bool   `json:"future,omitempty"`
}

type homeActivityMonthViewState struct {
	Week  int    `json:"week"`
	Label string `json:"label"`
}

type homeCostDay struct {
	Tick     string  `json:"tick,omitempty"`
	Detail   string  `json:"detail,omitempty"`
	Speech   float32 `json:"speech,omitempty"`
	Language float32 `json:"language,omitempty"`
}

type homeCostChart struct {
	Spend homeCostSeries `json:"spend"`
	Value homeCostSeries `json:"value"`
	Range string         `json:"range"`
}

type homeCostSeries struct {
	Label string        `json:"label"`
	Days  []homeCostDay `json:"days"`
	Peak  string        `json:"peak"`
	Total string        `json:"total"`
}

type homeActivityViewState struct {
	Costs *homeCostChart `json:"costs,omitempty"`
	// Stats are today's and the selected period's characters, speech rate and
	// average recognition time.
	Stats    []homeActivityStatViewState   `json:"stats"`
	Weekdays [7]string                     `json:"weekdays"`
	Weeks    [][7]homeActivityDayViewState `json:"weeks"`
	Months   []homeActivityMonthViewState  `json:"months"`
	// Levels is how many shades a day with results has (the legend).
	Levels int `json:"levels"`
	// CanBack: an older page has days; CanForward: this is not today's.
	CanBack    bool `json:"can_back"`
	CanForward bool `json:"can_forward"`
}

// buildHomeActivityViewState lays out page (0: the weeks up to today) of
// the log's calendar.
func buildHomeActivityViewState(translator *i18n.Translator, log activity.Log, page int, now time.Time, usage homeUsage, period string) homeActivityViewState {
	state := homeActivityViewState{CanForward: page > 0, Levels: activity.Levels}
	state.Stats, state.Costs = homeActivityStats(translator, log, now, usage, period)
	names := []rune("SMTWTFS")
	if translator.Locale() == "zh-Hans" {
		names = []rune("日一二三四五六")
	}
	for weekday, name := range names {
		state.Weekdays[weekday] = string(name)
	}
	today := activity.DayKey(now)
	end := now.AddDate(0, 0, -7*homeActivityWeeks*page)
	weeks := activity.Weeks(end, homeActivityWeeks)
	state.Weeks = make([][7]homeActivityDayViewState, len(weeks))
	for week, days := range weeks {
		for weekday, day := range days {
			key := activity.DayKey(day)
			result := log.Get(day)
			viewDay := homeActivityDayViewState{
				Level: activity.Level(result.Count), Future: key > today,
				Date: homeActivityDate(translator, day), Count: homeActivityCount(translator, result.Count),
			}
			if result.Chars > 0 {
				viewDay.Characters = groupDigits(result.Chars) + " " + translator.N(result.Chars, "character", "characters")
			}
			state.Weeks[week][weekday] = viewDay
			if day.Day() == 1 {
				state.Months = append(state.Months, homeActivityMonthViewState{Week: week, Label: homeActivityMonth(translator, day.Month())})
			}
		}
	}
	first := activity.DayKey(weeks[0][0])
	for key, day := range log.Days {
		if day.Count > 0 && key < first {
			state.CanBack = true
			break
		}
	}
	return state
}

// homeActivityDate is a square's day, as its tooltip's first line says it.
func homeActivityDate(translator *i18n.Translator, day time.Time) string {
	if translator.Locale() == "zh-Hans" {
		return fmt.Sprintf("%d年%d月%d日", day.Year(), day.Month(), day.Day())
	}
	return day.Format("Jan 2, 2006")
}

// homeActivityCount is a square's results, its tooltip's second line.
func homeActivityCount(translator *i18n.Translator, count int) string {
	if count == 0 {
		return translator.T("No activity")
	}
	return translator.N(count, "%d result", "%d results", count)
}

func (day homeActivityDayViewState) summary() string {
	if day.Characters != "" {
		return day.Count + " " + day.Characters
	}
	return day.Count
}

func homeActivityMonth(translator *i18n.Translator, month time.Month) string {
	if translator.Locale() == "zh-Hans" {
		return fmt.Sprintf("%d月", month)
	}
	return month.String()[:3]
}

// homeActivityStats are Home's usage numbers. Speed and latency are
// dashes until their timings exist.
func homeActivityStats(translator *i18n.Translator, log activity.Log, now time.Time, usage homeUsage, period string) ([]homeActivityStatViewState, *homeCostChart) {
	s := log.Stats(now)
	total, label := s.MonthChars, translator.T("30 days")
	first := ""
	switch period {
	case "1d":
		first, label = activity.DayKey(now), translator.T("1 day")
	case "1w", "7d":
		period = "1w" // the old persisted id selects the same menu item
		first, label = activity.DayKey(now.AddDate(0, 0, -6)), translator.T("Last week")
	case "30d":
		first, label = activity.DayKey(now.AddDate(0, 0, -29)), translator.T("30 days")
	case "1y":
		first, label = activity.DayKey(now.AddDate(0, 0, -364)), translator.T("Last year")
	case "90d":
		first, label = activity.DayKey(now.AddDate(0, 0, -89)), translator.T("90 days")
	case "all":
		label = translator.T("All time")
	default:
		period = ""
	}
	if period != "" {
		total = 0
		today := activity.DayKey(now)
		for key, day := range log.Days {
			if key >= first && key <= today {
				total += day.Chars
			}
		}
	}
	speed, latency := "—", "—"
	if s.PerMinute > 0 {
		speed = groupDigits(s.PerMinute)
	}
	if usage.asrCount > 0 {
		latency = translator.T("%.1f s", float64(usage.asrMS)/float64(usage.asrCount)/1000)
	}
	stats := []homeActivityStatViewState{
		{Value: groupDigits(s.TodayChars), Label: translator.T("Today")},
		{Value: groupDigits(total), Label: label, Period: period},
		{Value: speed, Label: translator.T("Per minute")},
		{Value: latency, Label: translator.T("Latency")},
	}
	if !log.Cost.Tracked {
		return stats, nil
	}
	if first == "" && period != "all" {
		first = activity.DayKey(now.AddDate(0, 0, -29))
	}
	chart := homeDailyCosts(translator, log, now, first)
	stats = append(stats, homeActivityStatViewState{IsCost: true, Value: chart.Spend.Total, Label: chart.Spend.Label})
	return stats, chart
}

func homeCostAmount(micros int64) string {
	if micros == 0 {
		return "$0.00"
	}
	if micros < 100 {
		return "<$0.0001"
	}
	return fmt.Sprintf("$%.4f", float64(micros)/1e6)
}

// Use calendar dates in UTC for day arithmetic, independent of DST changes.
func homeDailyCosts(translator *i18n.Translator, log activity.Log, now time.Time, first string) *homeCostChart {
	today := activity.DayKey(now)
	if first == "" {
		first = today
		for key, day := range log.Days {
			if day.Cost.Tracked && key < first {
				first = key
			}
		}
	}
	end, _ := time.Parse(time.DateOnly, today)
	start, err := time.Parse(time.DateOnly, first)
	if err != nil || start.After(end) {
		start = end
	}
	days := int(end.Sub(start)/(24*time.Hour)) + 1
	// Daily for short ranges. Group longer spans into at most 31 equal-width columns.
	step := (days + 30) / 31
	count := (days + step - 1) / step
	buckets := make([]activity.Cost, count)
	var total activity.Cost
	for key, day := range log.Days {
		if !day.Cost.Tracked || key < first || key > today {
			continue
		}
		date, err := time.Parse(time.DateOnly, key)
		if err != nil {
			continue
		}
		index := int(date.Sub(start)/(24*time.Hour)) / step
		if index < 0 || index >= count {
			continue
		}
		buckets[index].Add(day.Cost)
		total.Add(day.Cost)
	}
	chart := &homeCostChart{Range: homeActivityDate(translator, start)}
	if days > 1 {
		chart.Range += " – " + homeActivityDate(translator, end)
	}
	chart.Spend = homeCostSeriesFor(translator, buckets, total, start, end, step, false)
	chart.Value = homeCostSeriesFor(translator, buckets, total, start, end, step, true)
	return chart
}

func homeCostSeriesFor(translator *i18n.Translator, buckets []activity.Cost, total activity.Cost, start, end time.Time, step int, value bool) homeCostSeries {
	label := translator.T("Estimated spend")
	if total.MissingRate {
		label = translator.T("Estimated spend (partial)")
	}
	if value {
		label = translator.T("Estimated API value")
		if total.MissingValue {
			label = translator.T("Estimated API value (partial)")
		}
	}
	amount := func(cost activity.Cost) int64 {
		if value {
			return cost.Micros + cost.ValueDeltaMicros
		}
		return cost.Micros
	}
	partial := func(cost activity.Cost) bool {
		if value {
			return cost.MissingValue
		}
		return cost.MissingRate
	}
	series := homeCostSeries{Label: label, Total: homeCostAmount(amount(total))}
	if !total.Tracked || (partial(total) && amount(total) == 0) {
		series.Total = "—"
	}
	var peak int64
	for _, cost := range buckets {
		peak = max(peak, amount(cost))
	}
	if peak == 0 {
		return series
	}
	series.Peak = homeCostAmount(peak)
	last := len(buckets) - 1
	for i, cost := range buckets {
		date := start.AddDate(0, 0, i*step)
		var bar homeCostDay
		if i == 0 || i == last || (last >= 6 && (i == last/4 || i == last/2 || i == 3*last/4)) {
			if i == last {
				bar.Tick = end.Format("1/2")
			} else {
				bar.Tick = date.Format("1/2")
			}
			if step >= 12 {
				bar.Tick = date.Format("2006/01")
			}
		}
		if cost.Tracked {
			speech := cost.SpeechMicros
			if value {
				speech += cost.SpeechValueDelta
			}
			language := amount(cost) - speech
			bar.Speech = float32(speech) / float32(peak)
			bar.Language = float32(language) / float32(peak)
			bar.Detail = homeActivityDate(translator, date)
			until := date.AddDate(0, 0, step-1)
			if until.After(end) {
				until = end
			}
			if until.After(date) {
				bar.Detail += " – " + homeActivityDate(translator, until)
			}
			if partial(cost) {
				bar.Detail += " · " + label
			}
			if !partial(cost) || amount(cost) > 0 {
				bar.Detail += " · " + homeCostAmount(amount(cost))
			}
			if !partial(cost) || speech > 0 {
				bar.Detail += "\n" + translator.T("Speech recognition") + " " + homeCostAmount(speech)
			}
			if !partial(cost) || language > 0 {
				bar.Detail += "\n" + translator.T("Language models") + " " + homeCostAmount(language)
			}
		}
		series.Days = append(series.Days, bar)
	}
	return series
}
