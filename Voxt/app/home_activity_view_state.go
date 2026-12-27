package main

import (
	"fmt"
	"time"

	"github.com/sgl-project/sglang-omni/Voxt/internal/activity"
	"github.com/sgl-project/sglang-omni/Voxt/internal/i18n"
)

// homeActivityWeeks is how many weeks the calendar shows: about five
// months, so the days keep a readable size beside the numbers.
const homeActivityWeeks = 22

// homeActivityStatViewState is one of the numbers beside the calendar:
// "12,345" and "characters".
type homeActivityStatViewState struct {
	Value string `json:"value"`
	Label string `json:"label"`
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

type homeActivityViewState struct {
	// Any: the log has a result.
	Any bool `json:"any"`
	// Stats are the last 30 days' characters spoken, time saved and speed.
	Stats []homeActivityStatViewState   `json:"stats"`
	Weeks [][7]homeActivityDayViewState `json:"weeks"`
}

// buildHomeActivityViewState lays out the weeks up to today.
func buildHomeActivityViewState(translator *i18n.Translator, log activity.Log, now time.Time) homeActivityViewState {
	state := homeActivityViewState{Any: len(log.Days) > 0, Stats: homeMonthStats(translator, log, now)}
	today := activity.DayKey(now)
	weeks := activity.Weeks(now, homeActivityWeeks)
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

// homeMonthStats are the last 30 days: the characters spoken, the time saved on typing them (insightsTypingRate) and the speed; a dash until speech was timed.
func homeMonthStats(translator *i18n.Translator, log activity.Log, now time.Time) []homeActivityStatViewState {
	var month activity.Log
	for ago := range 30 {
		day := now.AddDate(0, 0, -ago)
		if result, ok := log.Days[activity.DayKey(day)]; ok {
			if month.Days == nil {
				month.Days = map[string]activity.Day{}
			}
			month.Days[activity.DayKey(day)] = result
		}
	}
	spoken := 0
	for _, day := range month.Days {
		spoken += day.Spoken
	}
	saved, speed := "—", "—"
	typing, audio := insightsTyping(month)
	if audio > 0 && typing-audio >= time.Minute {
		saved = meetingLengthText(translator, typing-audio)
	}
	if rate := month.Stats(now).PerMinute; rate > 0 {
		speed = groupDigits(rate)
	}
	return []homeActivityStatViewState{
		{Value: groupDigits(spoken), Label: translator.N(spoken, "character spoken", "characters spoken")},
		{Value: saved, Label: translator.T("saved compared with typing")},
		{Value: speed, Label: translator.T("characters a minute")},
	}
}
