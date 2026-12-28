package main

import (
	"fmt"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

const (
	// homeActivityWeeks is the data window a page of the log holds: as many
	// weeks as the widest page-column card can show. The view shows its most
	// recent weeks that fit the available width.
	homeActivityWeeks = 44
	// homeActivityMinWeeks keeps the calendar usable before the view has a
	// measured width, and in a very narrow card.
	homeActivityMinWeeks = 4
)

// homeActivityStatViewState is one of the numbers beside the calendar:
// "12,345" and "characters".
type homeActivityStatViewState struct {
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

type homeActivityViewState struct {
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

// buildHomeActivityViewState lays out the data window weeksBack weeks before
// today (0: the weeks up to today).
func buildHomeActivityViewState(translator *i18n.Translator, log activity.Log, weeksBack int, now time.Time, usage homeUsage, period string) homeActivityViewState {
	state := homeActivityViewState{CanForward: weeksBack > 0, Levels: activity.Levels, Stats: homeActivityStats(translator, log, now, usage, period)}
	names := []rune("SMTWTFS")
	if translator.Locale() == "zh-Hans" {
		names = []rune("日一二三四五六")
	}
	for weekday, name := range names {
		state.Weekdays[weekday] = string(name)
	}
	today := activity.DayKey(now)
	end := now.AddDate(0, 0, -7*weeksBack)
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

// homeActivityStats are Home's four usage numbers. Speed and latency are
// dashes until their timings exist.
func homeActivityStats(translator *i18n.Translator, log activity.Log, now time.Time, usage homeUsage, period string) []homeActivityStatViewState {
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
	return []homeActivityStatViewState{
		{Value: groupDigits(s.TodayChars), Label: translator.T("Today")},
		{Value: groupDigits(total), Label: label, Period: period},
		{Value: speed, Label: translator.T("Per minute")},
		{Value: latency, Label: translator.T("Latency")},
	}
}
