package i18n

import (
	"fmt"
	"strings"
	"time"
)

// DateTime formats a moment for lists and cards in the active language:
// day, month and time, with the year when it is not the current one.
func DateTime(t time.Time) string {
	return CurrentTranslator().DateTimeAt(t, time.Now())
}

// Date formats a day in the active language.
func Date(t time.Time) string {
	return CurrentTranslator().Date(t.Local())
}

// DateTimeAt formats value relative to now in the translator's locale.
func (t *Translator) DateTimeAt(value, now time.Time) string {
	value = value.In(now.Location())
	return formatDateTimeForLocale(t.Locale(), value, value.Year() == now.Year())
}

// Date formats a calendar day in the translator's locale.
func (t *Translator) Date(value time.Time) string {
	return formatDateForLocale(t.Locale(), value)
}

// ShortMonth returns an abbreviated month label for calendars in the translator's locale.
func (t *Translator) ShortMonth(month time.Month) string {
	return shortMonthForLocale(t.Locale(), month)
}

// WeekdayInitials returns the 7 Sunday-first single-glyph weekday headers in the translator's locale.
func (t *Translator) WeekdayInitials() [7]string {
	return weekdayInitialsForLocale(t.Locale())
}

func primaryLang(locale string) string {
	p, _, _ := strings.Cut(strings.ToLower(strings.ReplaceAll(locale, "_", "-")), "-")
	return p
}

func formatDateTimeForLocale(locale string, value time.Time, sameYear bool) string {
	hm := value.Format("15:04")
	switch primaryLang(locale) {
	case "zh", "ja":
		if sameYear {
			return fmt.Sprintf("%d月%d日 %s", value.Month(), value.Day(), hm)
		}
		return fmt.Sprintf("%d年%d月%d日 %s", value.Year(), value.Month(), value.Day(), hm)
	case "ko":
		if sameYear {
			return fmt.Sprintf("%d월 %d일 %s", value.Month(), value.Day(), hm)
		}
		return fmt.Sprintf("%d년 %d월 %d일 %s", value.Year(), value.Month(), value.Day(), hm)
	case "es", "fr", "hi", "ru":
		m := shortMonthForLocale(locale, value.Month())
		if sameYear {
			return fmt.Sprintf("%d %s %s", value.Day(), m, hm)
		}
		return fmt.Sprintf("%d %s %d %s", value.Day(), m, value.Year(), hm)
	default:
		if sameYear {
			return value.Format("Jan 2 15:04")
		}
		return value.Format("Jan 2, 2006 15:04")
	}
}

func formatDateForLocale(locale string, value time.Time) string {
	switch primaryLang(locale) {
	case "zh", "ja":
		return fmt.Sprintf("%d年%d月%d日", value.Year(), value.Month(), value.Day())
	case "ko":
		return fmt.Sprintf("%d년 %d월 %d일", value.Year(), value.Month(), value.Day())
	case "es", "fr", "hi", "ru":
		return fmt.Sprintf("%d %s %d", value.Day(), shortMonthForLocale(locale, value.Month()), value.Year())
	default:
		return value.Format("Jan 2, 2006")
	}
}

var localizedShortMonths = map[string][12]string{
	"es": {"ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"},
	"fr": {"janv.", "févr.", "mars", "avr.", "mai", "juin", "juil.", "août", "sept.", "oct.", "nov.", "déc."},
	"hi": {"जन", "फ़र", "मार्च", "अप्रै", "मई", "जून", "जुला", "अग", "सित", "अक्तू", "नवं", "दिस"},
	"ru": {"янв.", "февр.", "мар.", "апр.", "мая", "июн.", "июл.", "авг.", "сент.", "окт.", "нояб.", "дек."},
}

func shortMonthForLocale(locale string, month time.Month) string {
	if month < time.January || month > time.December {
		return ""
	}
	switch primaryLang(locale) {
	case "zh", "ja":
		return fmt.Sprintf("%d月", month)
	case "ko":
		return fmt.Sprintf("%d월", month)
	default:
		if table, ok := localizedShortMonths[primaryLang(locale)]; ok {
			return table[int(month)-1]
		}
		return month.String()[:3]
	}
}

var localizedWeekdayInitials = map[string][7]string{
	"zh": {"日", "一", "二", "三", "四", "五", "六"},
	"ja": {"日", "月", "火", "水", "木", "金", "土"},
	"ko": {"일", "월", "화", "수", "목", "금", "토"},
	"es": {"D", "L", "M", "X", "J", "V", "S"},
	"fr": {"D", "L", "M", "M", "J", "V", "S"},
	"hi": {"र", "सो", "मं", "बु", "गु", "शु", "श"},
	"ru": {"В", "П", "В", "С", "Ч", "П", "С"},
}

func weekdayInitialsForLocale(locale string) [7]string {
	if table, ok := localizedWeekdayInitials[primaryLang(locale)]; ok {
		return table
	}
	return [7]string{"S", "M", "T", "W", "T", "F", "S"}
}
