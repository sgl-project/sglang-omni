// Package activity counts the finished results of each day, for Home's
// activity calendar: the days Voxt was used and how much each day had,
// and the numbers beside it. It keeps counts only, no text, in a document
// of its own (Key), so the history's clean-up does not take the older days
// with it.
package activity

import (
	"encoding/json"
	"time"
)

// Key is the document the log is stored under (store.Documents).
const Key = "activity:days"

// Day is one day's finished results: how many, the characters they wrote
// and the characters of speech they were made from (without spaces), and
// how long that speech was.
type Day struct {
	Cost    Cost  `json:"cost,omitzero"`
	Count   int   `json:"count"`
	Chars   int   `json:"chars,omitempty"`
	Spoken  int   `json:"spoken,omitempty"`
	AudioMS int64 `json:"audio_ms,omitempty"`
}

// Result is one finished result as the log counts it.
type Result struct {
	Cost          Cost
	CostOnly      bool // a retry or additional call for an existing result
	Chars, Spoken int
	Audio         time.Duration
}

// Cost tracks USD in millionths since metering started. Older days lack usage.
type Cost struct {
	// API value equals spend plus this difference for plans and discounted calls.
	SpeechValueDelta int64 `json:"speech_value_delta,omitempty"`
	ValueDeltaMicros int64 `json:"value_delta_micros,omitempty"`
	MissingValue     bool  `json:"missing_value,omitempty"`
	SpeechMicros     int64 `json:"speech_micros,omitempty"`
	Micros           int64 `json:"micros,omitempty"`
	Tracked          bool  `json:"tracked,omitempty"`
	MissingRate      bool  `json:"missing_rate,omitempty"`
}

func (c *Cost) Add(next Cost) {
	c.ValueDeltaMicros += next.ValueDeltaMicros
	c.MissingValue = c.MissingValue || next.MissingValue
	c.Micros += next.Micros
	c.SpeechMicros += next.SpeechMicros
	c.SpeechValueDelta += next.SpeechValueDelta
	c.Tracked = c.Tracked || next.Tracked
	c.MissingRate = c.MissingRate || next.MissingRate
}

// Log stores days with finished results or additional charges, by local date.
type Log struct {
	Cost Cost           `json:"cost,omitzero"`
	Days map[string]Day `json:"days"`
}

// DayKey is t's local date, the log's key for its day.
func DayKey(t time.Time) string { return t.Format("2006-01-02") }

// Add counts a finished result r on t's day.
func (l *Log) Add(t time.Time, r Result) {
	if l.Days == nil {
		l.Days = map[string]Day{}
	}
	key := DayKey(t)
	day := l.Days[key]
	l.Cost.Add(r.Cost)
	day.Cost.Add(r.Cost)
	if !r.CostOnly {
		day.Count++
		day.Chars += r.Chars
		day.Spoken += r.Spoken
		day.AudioMS += r.Audio.Milliseconds()
	}
	l.Days[key] = day
}

// Stats are the numbers beside the calendar.
type Stats struct {
	// TodayChars and MonthChars are the characters written today and in
	// the 30-day window ending today. Chars is every result's characters;
	// PerMinute the characters of speech a minute of it held, 0 before any;
	// Streak the run of days with a result that ends today, or yesterday
	// while today has none yet.
	TodayChars, MonthChars   int
	Chars, PerMinute, Streak int
}

// Stats counts the log's days as of today.
func (l Log) Stats(today time.Time) Stats {
	var s Stats
	day := midnight(today)
	s.TodayChars = l.Get(day).Chars
	for ago := range 30 {
		s.MonthChars += l.Get(day.AddDate(0, 0, -ago)).Chars
	}
	var spoken, ms int64
	for _, day := range l.Days {
		s.Chars += day.Chars
		spoken += int64(day.Spoken)
		ms += day.AudioMS
	}
	if ms > 0 {
		s.PerMinute = int(float64(spoken) * 60000 / float64(ms))
	}
	if l.Get(day).Count == 0 {
		day = day.AddDate(0, 0, -1) // today is not over: the run goes on
	}
	for l.Get(day).Count > 0 {
		s.Streak++
		day = day.AddDate(0, 0, -1)
	}
	return s
}

// Get is t's day (zero when nothing finished then).
func (l Log) Get(t time.Time) Day { return l.Days[DayKey(t)] }

// Marshal and Unmarshal are the stored form.
func (l Log) Marshal() ([]byte, error) { return json.Marshal(l) }

func Unmarshal(data []byte) (Log, error) {
	var l Log
	err := json.Unmarshal(data, &l)
	return l, err
}

// Levels is how many shades the calendar has for a day with results.
const Levels = 4

// Level is a day's shade: 0 for none, then 1–Levels as it had more
// results (1–2, 3–5, 6–10, more).
func Level(count int) int {
	switch {
	case count <= 0:
		return 0
	case count <= 2:
		return 1
	case count <= 5:
		return 2
	case count <= 10:
		return 3
	}
	return 4
}

// Weeks are the calendar's columns: weeks of seven days from Sunday, the
// last one holding end's day, weeks columns in all.
func Weeks(end time.Time, weeks int) [][7]time.Time {
	last := midnight(end)
	last = last.AddDate(0, 0, -int(last.Weekday())) // that week's Sunday
	first := last.AddDate(0, 0, -7*(weeks-1))
	out := make([][7]time.Time, weeks)
	for week := range out {
		for weekday := range 7 {
			out[week][weekday] = first.AddDate(0, 0, 7*week+weekday)
		}
	}
	return out
}

func midnight(t time.Time) time.Time {
	y, m, d := t.Date()
	return time.Date(y, m, d, 0, 0, 0, 0, t.Location())
}
