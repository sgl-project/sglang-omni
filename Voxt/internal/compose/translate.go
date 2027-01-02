package compose

import (
	"regexp"
	"slices"
	"strings"
	"unicode"

	"github.com/sgl-project/sglang-omni/Voxt/internal/lang"
)

// TargetLanguages are the languages Translate offers, in the menu's
// order (Voxt's list, with Simplified and Traditional Chinese apart).
var TargetLanguages = []string{
	"en", "zh-Hans", "zh-Hant", "ja", "ko", "es", "fr", "de", "it", "pt", "ru",
	"nl", "tr", "pl", "uk", "ar", "he", "hi", "th", "vi", "id", "ms",
}

// LanguageName names a language in a template set's language: the lang
// table's name, with "zh-Hans" and "zh-Hant" as Simplified and
// Traditional Chinese.
func LanguageName(code, set string) string {
	zh := set == Chinese || strings.HasPrefix(strings.ToLower(set), "zh")
	switch strings.ToLower(strings.TrimSpace(code)) {
	case "zh-hans", "zh-cn", "zh-sg":
		if zh {
			return "简体中文"
		}
		return "Simplified Chinese"
	case "zh-hant", "zh-tw", "zh-hk", "zh-mo":
		if zh {
			return "繁体中文"
		}
		return "Traditional Chinese"
	}
	if l, ok := lang.Lookup(code); ok {
		return l.NameIn(set)
	}
	return code
}

// Untranslated reports whether a translation into target looks like it
// was not made, and is worth asking again (Input.Strict):
//
//   - it is the source again, ignoring case, spaces and punctuation;
//   - or the whole source appears unparenthesized beside its translation;
//   - or it is mostly outside the target's script while the source is too.
//     At least a quarter of the answer in that script can preserve names;
//     an echo of the whole source plus a word does not count.
//
// A source already in the target's script (Chinese into Chinese) is never
// judged untranslated. Ambiguous Latin text is still retried, then accepted
// unless LanguageMismatch gives positive evidence for a hard failure.
func Untranslated(source, result, target string) bool {
	tags := strings.NewReplacer("<指令>", "", "</指令>", "")
	source, result = tags.Replace(source), tags.Replace(result)
	src, res := fold(source), fold(result)
	if src == "" || res == "" {
		return false
	}
	is := scriptOf(target)
	if is == nil {
		return src == res
	}
	srcShare, srcLetters := share(source, is)
	resShare, resLetters := share(result, is)
	if srcLetters > 0 && srcShare >= 0.5 && !isLatin(target) {
		return false // the source is in the target's script already
	}
	if src == res {
		return isLatin(target) || ScriptMismatch(source, target)
	}
	glossed := parenthesizedSource(source, result)
	if containsWholeSource(source, result) && !glossed && (isLatin(target) || ScriptMismatch(source, target)) {
		return true // a whole source beside its translation is an echo, not a preserved name
	}
	if resLetters > 0 && resShare >= 0.25 && (!containsWholeSource(source, result) || glossed) {
		return false // enough target text to allow preserved names, not a source echo
	}
	return resLetters > 0 && resShare < 0.5 && srcShare < 0.5
}

// parenthesizedSource reports an original name kept as a gloss beside its
// translation, such as Doubao (豆包) or 谷歌（Google）.
func parenthesizedSource(source, result string) bool {
	return strings.Contains(result, "("+source+")") || strings.Contains(result, "（"+source+"）")
}

// containsWholeSource reports source as a whole letter-token sequence in
// result. Short words inside another word, such as it in petit, are not echoes.
func containsWholeSource(source, result string) bool {
	sourceTokens, resultTokens := letterTokens(source), letterTokens(result)
	if len(sourceTokens) == 0 || len(sourceTokens) > len(resultTokens) {
		return false
	}
	for start := 0; start+len(sourceTokens) <= len(resultTokens); start++ {
		matched := true
		for offset, token := range sourceTokens {
			if !strings.EqualFold(resultTokens[start+offset], token) {
				matched = false
				break
			}
		}
		if matched {
			return true
		}
	}
	return false
}

func letterTokens(text string) []string {
	var tokens []string
	start, latin := -1, false
	for i, r := range text {
		if !unicode.IsLetter(r) {
			if start >= 0 {
				tokens = append(tokens, text[start:i])
				start = -1
			}
			continue
		}
		currentLatin := unicode.Is(unicode.Latin, r)
		if start < 0 {
			start, latin = i, currentLatin
			continue
		}
		if currentLatin != latin {
			tokens = append(tokens, text[start:i])
			start, latin = i, currentLatin
		}
	}
	if start >= 0 {
		tokens = append(tokens, text[start:])
	}
	return tokens
}

// ScriptMismatch reports a letter outside target's script. Latin-only text
// has no such evidence, so it never distinguishes English from French.
func ScriptMismatch(text, target string) bool {
	is := scriptOf(target)
	if is == nil {
		return false
	}
	for _, r := range text {
		if unicode.IsLetter(r) && !is(r) {
			return true
		}
	}
	return false
}

// LanguageMismatch reports positive evidence that text is not in target.
// Script mismatches count. For Latin text, common vocabulary can establish
// another language: it has more common words in text than target has words
// there, and a larger share of text. So can all the words together, when not
// half of them are target's: "Not now." is English. Unknown words and
// language-neutral names are not evidence.
func LanguageMismatch(text, target string) bool {
	if neutralName(text) {
		return false
	}
	if ScriptMismatch(text, target) {
		return true
	}
	if !isLatin(target) {
		return false
	}
	fits := latinFits(text)
	fit := fits[lang.Canonical(target)]
	for _, another := range fits {
		if another.common > fit.words && another.share > fit.share ||
			another.share == 1 && fit.share < 0.5 && laterWord.MatchString(text) {
			return true
		}
	}
	return false
}

// laterWord matches a word in lower case that is not the first one. A name or a
// title such as Black Friday has none.
var laterWord = regexp.MustCompile(`\p{L}[^\p{L}'’]+\p{Ll}`)

// ratherIn says whether text is in language code and not in other. No third
// language may have a larger share of text. Then code has either more common
// words in it than other has words, or more than half of text and a larger
// share than other: "Not now." is all English. If all of text fits both, the
// common words decide: "No." is English rather than Portuguese, whose "no" is
// "in the".
func ratherIn(text, code, other string) bool {
	if LanguageMismatch(text, code) {
		return false
	}
	if ScriptMismatch(text, other) {
		return true // Japanese, and not Chinese
	}
	fits := latinFits(text)
	fit, otherFit := fits[lang.Canonical(code)], fits[lang.Canonical(other)]
	for _, another := range fits {
		if another.share > fit.share {
			return false
		}
	}
	if fit.common > otherFit.words {
		return true
	}
	return fit.share > 0.5 && (fit.share > otherFit.share || fit.share == 1 && fit.common > otherFit.common)
}

// neutralName reports a single capitalized Latin token with no vocabulary
// evidence. Product and personal names stay valid across target scripts.
func neutralName(text string) bool {
	tokens := letterTokens(text)
	if len(tokens) != 1 {
		return false
	}
	for _, words := range commonLatinWords {
		for _, common := range words {
			if strings.EqualFold(tokens[0], common) {
				return false
			}
		}
	}
	for _, r := range tokens[0] {
		return unicode.Is(unicode.Latin, r) && unicode.IsUpper(r)
	}
	return false
}

// commonLatinWords identifies a language from function words and common
// greetings. A shared word stands with each of its languages, so that it does
// not decide between them.
var commonLatinWords = map[string][]string{
	"en": {"the", "a", "an", "and", "or", "but", "if", "then", "else", "when", "where", "why", "how", "what", "who", "which", "is", "are", "am", "was", "were", "be", "been", "do", "does", "did", "have", "has", "had", "will", "would", "can", "could", "should", "may", "might", "must", "to", "of", "in", "on", "at", "by", "from", "with", "without", "this", "that", "these", "those", "i", "me", "my", "we", "us", "our", "you", "your", "he", "she", "it", "its", "they", "them", "their", "good", "morning", "goodbye", "hello", "hi", "night", "evening", "day", "week", "month", "year", "time", "work", "life", "world", "friends", "people", "person", "man", "woman", "new", "old", "big", "small", "long", "short", "high", "low", "early", "late", "right", "left", "next", "last", "first", "second", "best", "better", "worse", "worst", "nice", "happy", "sad", "easy", "hard", "free", "full", "sure", "real", "great", "little", "own", "same", "different", "thank", "thanks", "please", "yes", "no", "english"},
	"fr": {"le", "la", "les", "des", "de", "du", "et", "ou", "est", "sont", "à", "au", "aux", "ce", "cette", "ces", "bonjour", "salut", "bonsoir", "bonne", "journée", "comment", "ça", "va", "merci", "je", "tu", "il", "elle", "une", "un", "nous", "vous", "ils", "elles", "pas", "oui", "non", "on", "a", "son", "français", "jour", "nuit", "semaine", "mois", "année", "temps", "travail", "vie", "monde", "gens", "homme", "femme", "bon", "nouveau", "vieux", "grand", "petit", "long", "court", "haut", "bas", "tôt", "tard", "premier", "dernier", "meilleur", "pire", "beau", "facile", "difficile", "libre", "plein", "sûr", "vrai", "super", "même", "autre"},
	"es": {"el", "la", "los", "las", "de", "del", "y", "o", "es", "son", "en", "con", "por", "para", "una", "un", "hola", "adiós", "gracias", "cómo", "como", "qué", "que", "sí", "no", "buenos", "buenas", "días", "noches", "señor", "señora", "yo", "tú", "usted", "nosotros", "ellos", "ellas", "a", "español", "día", "noche", "semana", "mes", "año", "tiempo", "trabajo", "vida", "mundo", "gente", "hombre", "mujer", "bueno", "nuevo", "viejo", "grande", "pequeño", "largo", "corto", "alto", "bajo", "temprano", "tarde", "primero", "último", "mejor", "peor", "bonito", "fácil", "difícil", "libre", "lleno", "seguro", "real", "genial", "mismo", "otro"},
	"de": {"guten", "tag", "hallo", "danke", "ich", "du", "ist", "nicht", "und", "der", "die", "das", "ein", "eine", "zu", "den", "mit", "für", "auf", "kein", "keine", "ja", "nein", "bitte", "morgen", "abend", "nacht", "heute", "gestern", "woche", "monat", "jahr", "zeit", "arbeit", "leben", "welt", "menschen", "gut", "neu", "alt", "groß", "klein", "lang", "kurz", "hoch", "früh", "spät", "erste", "letzte", "beste", "besser", "schlechter", "schön", "einfach", "schwer", "frei", "voll", "sicher", "echt", "super", "gleich", "anders", "deutsch", "was"},
	"it": {"ciao", "buongiorno", "come", "stai", "il", "lo", "la", "gli", "le", "di", "a", "da", "in", "con", "su", "per", "non", "sono", "sei", "è", "grazie", "buon", "giorno", "sera", "notte", "oggi", "ieri", "domani", "settimana", "mese", "anno", "tempo", "vita", "mondo", "persone", "buono", "nuovo", "vecchio", "grande", "piccolo", "lungo", "corto", "alto", "basso", "presto", "tardi", "primo", "ultimo", "meglio", "peggio", "bello", "facile", "difficile", "libero", "pieno", "sicuro", "vero", "grande", "stesso", "diverso", "italiano", "no"},
	"pt": {"olá", "oi", "obrigado", "obrigada", "como", "você", "está", "bom", "dia", "de", "do", "da", "em", "um", "uma", "não", "é", "para", "com", "boa", "tarde", "noite", "hoje", "ontem", "amanhã", "semana", "mês", "ano", "tempo", "vida", "mundo", "pessoas", "novo", "velho", "grande", "pequeno", "longo", "curto", "alto", "baixo", "cedo", "primeiro", "último", "melhor", "pior", "bonito", "fácil", "difícil", "livre", "cheio", "certo", "real", "ótimo", "mesmo", "diferente", "português"},
	"nl": {"hallo", "goedemorgen", "dank", "je", "jij", "de", "het", "een", "van", "voor", "met", "niet", "is", "zijn", "en", "goed", "morgen", "avond", "nacht", "vandaag", "gisteren", "week", "maand", "jaar", "tijd", "werk", "leven", "wereld", "mensen", "nieuw", "oud", "groot", "klein", "lang", "kort", "hoog", "laag", "vroeg", "laat", "eerste", "laatste", "beste", "beter", "slechter", "mooi", "makkelijk", "moeilijk", "vrij", "vol", "zeker", "echt", "geweldig", "zelfde", "anders", "nederlands"},
	"tr": {"merhaba", "günaydın", "teşekkür", "nasılsın", "bir", "ve", "bu", "için", "de", "mi", "mı", "yok", "var", "ben", "sen", "gün", "gece", "bugün", "dün", "yarın", "hafta", "ay", "yıl", "zaman", "iş", "hayat", "dünya", "insanlar", "iyi", "yeni", "eski", "büyük", "küçük", "uzun", "kısa", "yüksek", "alçak", "erken", "geç", "sağ", "sol", "ilk", "son", "en", "daha", "kötü", "güzel", "kolay", "zor", "özgür", "dolu", "emin", "gerçek", "harika", "aynı", "farklı", "türkçe"},
	"pl": {"cześć", "dzień", "dobry", "dziękuję", "jak", "się", "jest", "nie", "tak", "do", "na", "to", "za", "że", "wieczór", "noc", "dziś", "wczoraj", "jutro", "tydzień", "miesiąc", "rok", "czas", "praca", "życie", "świat", "ludzie", "nowy", "stary", "duży", "mały", "długi", "krótki", "wysoki", "niski", "wcześnie", "późno", "pierwszy", "ostatni", "najlepszy", "lepszy", "gorszy", "ładny", "łatwy", "trudny", "wolny", "pełny", "pewny", "prawdziwy", "świetny", "samy", "inny", "polski"},
	"vi": {"xin", "chào", "cảm", "ơn", "bạn", "khỏe", "không", "có", "của", "cho", "và", "là", "tôi", "buổi", "sáng", "chiều", "tối", "ngày", "hôm", "qua", "mai", "tuần", "tháng", "năm", "thời", "gian", "công", "việc", "cuộc", "sống", "thế", "giới", "người", "tốt", "mới", "cũ", "lớn", "nhỏ", "dài", "ngắn", "cao", "thấp", "sớm", "muộn", "đầu", "cuối", "nhất", "xấu", "đẹp", "dễ", "khó", "tự", "đầy", "chắc", "thật", "tuyệt", "cùng", "khác", "tiếng", "việt", "con"},
	"id": {"halo", "selamat", "pagi", "terima", "kasih", "apa", "kabar", "saya", "kamu", "di", "dan", "yang", "untuk", "dengan", "tidak", "itu", "ini", "siang", "malam", "hari", "kemarin", "besok", "minggu", "bulan", "tahun", "waktu", "kerja", "hidup", "dunia", "orang", "baik", "baru", "lama", "besar", "kecil", "panjang", "pendek", "tinggi", "rendah", "awal", "akhir", "pertama", "terakhir", "terbaik", "lebih", "buruk", "bagus", "mudah", "sulit", "bebas", "penuh", "pasti", "benar", "hebat", "sama", "berbeda", "indonesia"},
	"ms": {"halo", "selamat", "pagi", "terima", "kasih", "apa", "kabar", "saya", "kamu", "di", "dan", "yang", "untuk", "dengan", "tidak", "itu", "ini", "siang", "malam", "hari", "kemarin", "besok", "minggu", "bulan", "tahun", "waktu", "kerja", "hidup", "dunia", "orang", "baik", "baru", "lama", "besar", "kecil", "panjang", "pendek", "tinggi", "rendah", "awal", "akhir", "pertama", "terakhir", "terbaik", "lebih", "buruk", "bagus", "mudah", "sulit", "bebas", "penuh", "pasti", "benar", "hebat", "sama", "berbeda", "melayu"},
}

// moreLatinWords count for a language beside its common words, but are no
// evidence against another. They are common words of another language, or
// englishWords, that it has too: without Spanish "me", "Me voy a casa." reads
// as English. Dutch, Turkish, Polish and Vietnamese have a few more of their
// own.
// Words far more common in English are left out: Dutch "of", French "second",
// Italian "do", Polish "a", "my", "no" and "on", Portuguese "time", Turkish "a",
// "an", "at", "in" and "on", Vietnamese "an", "in" and "to". English lacks "die",
// "tag" and those of borrowedWords that are common elsewhere: with "per",
// "Per favore." would no longer read as Italian.
var moreLatinWords = map[string][]string{
	"en": {"son", "comment", "con"},
	"fr": {"en", "y", "me", "es", "mes", "que", "sera", "là", "week", "but", "grande", "livre", "vol", "mai"},
	"es": {"me", "he", "has", "mi", "tu", "su", "lo", "le", "les", "está", "va", "ve", "da", "come", "diferente", "super"},
	"de": {"in", "an", "am", "es", "um", "da", "des", "na", "nie", "man", "will", "sei", "los", "hi", "per", "person", "mai", "dank", "problem"},
	"it": {"i", "o", "me", "un", "una", "del", "mi", "tu", "ce", "va", "mai", "certo", "super"},
	"pt": {"a", "o", "no", "na", "me", "à", "ou", "que", "por", "das", "la", "lo", "las", "los", "tu", "sei", "sono", "come", "gente", "super"},
	"nl": {"in", "we", "me", "was", "had", "die", "dan", "dat", "wat", "na", "man", "ja", "geen", "maar", "ook", "nog", "naar", "ik", "hij", "heb", "per", "pas", "ben", "been", "best", "hard", "later", "hi", "super"},
	"tr": {"i", "o", "da", "dan", "den", "et", "su", "alt", "can", "ne", "bana", "saat", "sonra", "çok", "evet", "tamam", "problem"},
	"pl": {"i", "o", "we", "ja", "je", "ich", "mi", "tu", "co", "ty", "kto", "czy", "jestem", "super", "problem"},
	"vi": {"em", "do", "lo", "may", "lên", "quá"},
	"id": {"dia", "tak", "per", "pas", "es", "bu", "lo", "hi", "super"},
	"ms": {"dia", "tak", "per", "had", "bas", "sen", "best", "hi", "super"},
}

// englishWords are more words of English, and the ends of "I've", "don't",
// "I'm", "I'll" and "you're". They only tell how much of a text is English,
// for other languages have English titles and names in them (Let It Go).
var englishWords = []string{
	"'ve", "'t", "'m", "'ll", "'re",
	"able", "about", "actually", "afraid", "after", "again", "against", "ago", "agree", "agreed", "alive", "almost", "alone", "already", "always", "amazing", "angry", "another", "answer", "anybody", "anyone", "anything", "anyway", "around", "arrived",
	"ask", "asked", "asking", "asleep", "awesome", "bad", "beautiful", "because", "before", "behind", "believe", "between", "birthday", "black", "book", "boss", "both", "bought", "boys", "breakfast", "bring", "broke", "broken", "brother", "brought",
	"busy", "buy", "called", "calm", "cannot", "careful", "catch", "child", "children", "choice", "choose", "clean", "clear", "clock", "close", "closed", "clothes", "coffee", "cold", "coming", "cook", "country", "couple", "crazy", "cry", "cut", "dad",
	"dance", "dangerous", "dark", "daughter", "days", "dead", "deal", "dear", "decided", "died", "dinner", "doctor", "dog", "doing", "done", "doubt", "down", "dream", "dress", "drink", "driving", "each", "eat", "eating", "eight", "either", "enjoy",
	"enough", "ever", "every", "everybody", "everyone", "everything", "exactly", "except", "expect", "explain", "eyes", "fact", "family", "father", "fault", "feel", "feeling", "felt", "fight", "finally", "find", "finish", "finished", "fire", "five",
	"fix", "follow", "food", "forever", "forget", "forgive", "forgot", "found", "friday", "friend", "fun", "funny", "gave", "get", "getting", "girl", "give", "given", "going", "gone", "got", "guess", "gun", "guy", "guys", "hair", "hands", "happen",
	"happened", "happens", "hate", "having", "hear", "heard", "heart", "help", "here", "him", "himself", "his", "hit", "holiday", "honey", "hope", "hospital", "hours", "house", "hundred", "hungry", "hurry", "hurt", "husband", "imagine", "inside",
	"instead", "interesting", "into", "join", "joke", "just", "keep", "kidding", "kids", "kill", "kilometers", "knew", "knows", "later", "laugh", "learn", "leave", "leaving", "less", "let", "lie", "listen", "look", "looking", "lose", "lost", "love", "lovely", "luck",
	"lucky", "lunch", "made", "make", "making", "many", "married", "matter", "maybe", "mean", "meet", "met", "mile", "miles", "mind", "mine", "miss", "missed", "mistake", "mom", "monday", "money", "months", "more", "mother", "moved", "movie", "moving", "much", "myself",
	"near", "need", "needs", "neither", "never", "nine", "nobody", "not", "nothing", "now", "often", "ones", "only", "opened", "ordered", "other", "others", "outside", "paid", "phone", "pick", "picture", "piece", "play", "playing", "pretty", "probably",
	"problem", "promise", "proud", "put", "quick", "quiet", "quit", "quite", "rain", "read", "ready", "really", "relax", "remember", "remind", "room", "run", "running", "safe", "said", "save", "saw", "say", "saying", "says", "scared", "school", "seconds", "seems",
	"send", "sense", "sent", "serious", "seriously", "seven", "shoes", "show", "shut", "sick", "since", "sing", "sister", "sit", "sleep", "slow", "someone", "something", "sometimes", "soon", "speak", "speaking", "spend", "started", "stay", "stopped",
	"strange", "street", "strong", "stuck", "stuff", "stupid", "such", "sunday", "supposed", "swear", "sweet", "take", "taken", "talk", "talking", "teacher", "tell", "there", "thing", "things", "think", "thinking", "though", "thought", "thousand",
	"three", "through", "throw", "tired", "together", "told", "tomorrow", "tonight", "too", "took", "totally", "traffic", "tried", "trouble", "trust", "truth", "try", "trying", "turn", "twenty", "twice", "two", "understand", "understood", "until",
	"used", "usually", "very", "visit", "voice", "wait", "waiting", "wake", "walk", "want", "wanted", "wants", "watch", "water", "way", "wear", "weather", "weeks", "weird", "welcome", "well", "went", "whatever", "while", "whole", "wife", "win", "wish",
	"won", "wonder", "wonderful", "word", "words", "worked", "working", "works", "worries", "worry", "worth", "write", "writing", "wrong", "wrote", "yeah", "years", "yesterday", "yet", "young", "yours", "yourself",
}

// ownLetters are letters that only this one of the languages has. A word with
// one counts like those of moreLatinWords.
var ownLetters = map[string]string{
	"tr": "ğış",
	"pl": "ąćęłńśźż",
	"vi": "ăđơưạảấầẩẫậắằẳẵặẹẻẽếềểễệỉịọỏốồổỗộớờởỡợụủứừửữựỳỵỷỹ",
}

// borrowedWords are English words that other languages use as well (Team Call,
// Know-how), and the ends of "it's" and "I'd". They count in the share of every
// language: "On part ?" is as French as it is English.
var borrowedWords = []string{
	"s", "d",
	"all", "also", "any", "as", "back", "boy", "call", "car", "change", "check", "come", "court", "door", "drive", "email", "even", "excuse", "fine", "for", "four", "go", "grand", "half", "hand", "hang", "head",
	"hey", "hold", "home", "hour", "idea", "job", "know", "live", "lot", "meeting", "message", "minute", "minutes", "move", "name", "number", "off", "office", "ok", "okay", "once", "one", "open", "out", "over", "part",
	"per", "place", "plan", "possible", "question", "see", "side", "six", "so", "some", "sorry", "start", "still", "stop", "story", "super", "ten", "than", "today", "true", "under", "up", "use",
}

// latinFit says how well a text fits a language: how many of its words are
// among the common ones, how many among these or moreLatinWords, and what
// share of the text they are together with its englishWords and borrowedWords.
type latinFit struct {
	common, words int
	share         float64
}

// latinFits says how well text fits each language that has common words.
func latinFits(text string) map[string]latinFit {
	words := latinWords(text)
	fits := map[string]latinFit{}
	for code, common := range commonLatinWords {
		fit, others := latinFit{}, 0
		for _, word := range words {
			switch {
			case slices.Contains(common, word):
				fit.common++
				fit.words++
			case slices.Contains(moreLatinWords[code], word), strings.ContainsAny(word, ownLetters[code]):
				fit.words++
			case slices.Contains(borrowedWords, word), code == "en" && slices.Contains(englishWords, word):
				others++
			}
		}
		fit.share = float64(fit.words+others) / float64(max(1, len(words)))
		fits[code] = fit
	}
	return fits
}

// nonPrefix is the start of "non-stop", which is as much English as French.
var nonPrefix = regexp.MustCompile(`\bnon-`)

// latinWords are the words of text in lower case. They end at an apostrophe,
// which stays with the end of an English short form: "I've" is "i" and "'ve",
// so that it is not Turkish "ve", nor the "m" of "500 m" the end of "I'm".
// "don't" and "won't" are the one word "'t".
func latinWords(text string) []string {
	apostrophe := func(r rune) bool { return r == '\'' || r == '’' }
	text = nonPrefix.ReplaceAllString(strings.ToLower(text), "")
	var words []string
	for _, word := range strings.FieldsFunc(text, func(r rune) bool { return !unicode.IsLetter(r) && !apostrophe(r) }) {
		parts := strings.FieldsFunc(word, apostrophe)
		if last := len(parts) - 1; last > 0 && slices.Contains(englishWords, "'"+parts[last]) {
			parts[last] = "'" + parts[last]
			if parts[last] == "'t" {
				parts = parts[last:]
			}
		}
		words = append(words, parts...)
	}
	return words
}

// Written says whether most of text's words are in the script of the
// language code; false for no words or an unknown script.
func Written(text, code string) bool {
	is := scriptOf(code)
	if is == nil {
		return false
	}
	s, n := share(text, is)
	return n > 0 && s >= 0.5
}

// TranslateInto is the language Translate writes text in when the user
// did not pick one for this text: target, but the main language when text
// is already in target's script and not in the main language's (Chinese
// into English and English into Chinese, #3897). Where both share a
// script (English and French), common words tell them apart; text they do
// not tell apart keeps target.
//
// others are the other languages the user uses, when the target is
// Automatic: text in one of them goes into the main language, whatever
// the target is (Japanese into Chinese for someone who uses Chinese,
// English and Japanese).
func TranslateInto(target, main, text string, others ...string) string {
	if main == "" {
		return target
	}
	if slices.ContainsFunc(others, func(other string) bool { return inOther(text, other, main) }) {
		return targetCode(main)
	}
	if !Written(text, target) {
		return target
	}
	if Written(text, main) && !ratherIn(text, target, main) {
		return target
	}
	return targetCode(main)
}

// WrittenIn is the language of text among codes, the likeliest first; ""
// when it reads as none of them.
func WrittenIn(text string, codes ...string) string {
	for _, code := range codes {
		if code != "" && reads(text, code) && !LanguageMismatch(text, code) {
			return code
		}
	}
	return ""
}

// targetCode is Translate's code (TargetLanguages) for a lang code.
func targetCode(code string) string {
	if lang.Canonical(code) == "zh" {
		return "zh-Hans"
	}
	return code
}

// inOther says whether text is in the language other rather than in main.
// Text that could be in either is not.
func inOther(text, other, main string) bool {
	if lang.Canonical(other) == lang.Canonical(main) || !reads(text, other) {
		return false
	}
	if !reads(text, main) {
		return true
	}
	return isLatin(main) && ratherIn(text, other, main)
}

// minHanOnly is the length from which text in Chinese characters alone is
// taken as Chinese and not as a Japanese word such as 会議室予約: a Japanese
// sentence has kana.
const minHanOnly = 6

// reads is Written, but tells Chinese, Japanese and Korean apart, which
// share the Chinese characters.
func reads(text, code string) bool {
	if !Written(text, code) {
		return false
	}
	kana, _ := share(text, func(r rune) bool { return unicode.In(r, unicode.Hiragana, unicode.Katakana) })
	han, n := share(text, func(r rune) bool { return unicode.Is(unicode.Han, r) })
	switch lang.Canonical(code) {
	case "ja":
		return kana >= 0.2 || han*float64(n) < minHanOnly
	case "ko":
		return han < 0.5
	case "zh", "yue":
		return kana < 0.2
	}
	return true
}

// fold is s without case, spaces and punctuation.
func fold(s string) string {
	return strings.Map(func(r rune) rune {
		if unicode.IsSpace(r) || unicode.IsPunct(r) || unicode.IsSymbol(r) {
			return -1
		}
		return unicode.ToLower(r)
	}, s)
}

// scriptOf is a test of the letters a target language is written in; nil
// when unknown.
func scriptOf(target string) func(rune) bool {
	code := strings.ToLower(target)
	script := ""
	switch {
	case strings.HasPrefix(code, "zh"), code == "yue":
		script = "Hani"
	default:
		if l, ok := lang.Lookup(target); ok {
			script = l.Script
		}
	}
	switch script {
	case "Hans", "Hant", "Hani":
		return func(r rune) bool { return unicode.Is(unicode.Han, r) }
	case "Jpan":
		return func(r rune) bool {
			return unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana)
		}
	case "Kore":
		return func(r rune) bool { return unicode.In(r, unicode.Hangul, unicode.Han) }
	case "":
		return nil
	}
	if t, ok := unicode.Scripts[scriptNames[script]]; ok {
		return func(r rune) bool { return unicode.Is(t, r) }
	}
	return nil
}

func isLatin(target string) bool {
	l, ok := lang.Lookup(target)
	return ok && l.Script == "Latn" && !strings.HasPrefix(strings.ToLower(target), "zh")
}

// scriptNames maps ISO 15924 codes to package unicode's script names.
var scriptNames = map[string]string{
	"Latn": "Latin", "Cyrl": "Cyrillic", "Arab": "Arabic", "Hebr": "Hebrew", "Deva": "Devanagari",
	"Thai": "Thai", "Grek": "Greek", "Hang": "Hangul", "Beng": "Bengali", "Taml": "Tamil",
	"Telu": "Telugu", "Gujr": "Gujarati", "Guru": "Gurmukhi", "Knda": "Kannada", "Mlym": "Malayalam",
	"Khmr": "Khmer", "Laoo": "Lao", "Mymr": "Myanmar", "Geor": "Georgian", "Armn": "Armenian",
	"Ethi": "Ethiopic", "Sinh": "Sinhala",
}

// share is the part of s's words that is in the script, and how many
// words s has. A word is a run of letters of an alphabet, or one
// ideograph, kana or Hangul syllable (a Chinese name in Latin text weighs
// what an English one in Chinese text does).
func share(s string, in func(rune) bool) (float64, int) {
	n, k := 0, 0
	inWord := false
	for _, r := range s {
		switch {
		case !unicode.IsLetter(r):
			inWord = false
		case unicode.In(r, unicode.Han, unicode.Hiragana, unicode.Katakana, unicode.Hangul):
			inWord = false
			n++
			if in(r) {
				k++
			}
		case !inWord:
			inWord = true
			n++
			if in(r) {
				k++
			}
		}
	}
	if n == 0 {
		return 0, 0
	}
	return float64(k) / float64(n), n
}
