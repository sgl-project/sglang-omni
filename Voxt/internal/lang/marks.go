package lang

// The punctuation marks of scripts that have their own, for code that knows
// those of Latin script, Chinese and Japanese. A full stop or a comma that no
// space follows can be inside a number, a time or an abbreviation (10،000,
// 10։30, پی۔ٹی۔وی).
const (
	FullStops = "\u0964\u0965" + // । ॥ Hindi, Bengali, Nepali, Punjabi
		"\u06d4" + // ۔ Urdu
		"\u104b" + // ။ Burmese
		"\u17d4\u17d5" + // ។ ៕ Khmer
		"\u1362" + // ። Amharic
		"\u0589" // ։ Armenian
	// QuestionMarks are ؟ (Arabic, Persian, Urdu) and ፧ (Amharic).
	QuestionMarks = "\u061f\u1367"
	// Semicolons are ؛ (Arabic, Persian, Urdu) and ፤ (Amharic).
	Semicolons = "\u061b\u1364"
	// Commas are ، (Arabic, Persian, Urdu), ၊ (Burmese) and ፣ (Amharic).
	Commas = "\u060c\u104a\u1363"
)
