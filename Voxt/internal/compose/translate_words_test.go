package compose

import (
	"slices"
	"testing"
)

// TestLanguageMismatchSharedWords: a sentence is not taken for another
// language because of the words it shares with it, and goes into the target.
// Spanish "me" and "he" are English words too, and Portuguese "que" is a
// Spanish one.
func TestLanguageMismatchSharedWords(t *testing.T) {
	for code, sentences := range map[string][]string{
		"en": {"Come here."},
		"fr": {"J'en veux deux.", "Me voilà.", "Que faire ?", "Mes amis arrivent.", "Quel but !", "Quel livre ?", "Très grande.", "Vol annulé.", "Fin mai."},
		"es": {"Me voy a casa.", "No me gusta.", "He hablado con Ana.", "¿Has visto a mi hermano?", "Lo siento mucho.", "Está lloviendo.", "Dame tu número.", "Muy diferente.", "No."},
		"de": {"Was gibt es Neues?", "Am Freitag liefern wir aus.", "Er will nach Hause.", "Wir treffen uns um drei.", "Vielen Dank!", "Los geht's!", "Hi zusammen!", "Was?"},
		"it": {"Me ne vado.", "Mi piace.", "Ti chiamo tra un'ora.", "Va bene.", "Mai visto!", "I bambini dormono.", "No.", "Con me.", "Che ne dici?", "Certo."},
		"pt": {"A reunião começou.", "O que você acha?", "Me liga depois.", "A gente se fala por lá.", "Fica na esquina.", "Vou à praia.", "No carro."},
		"nl": {"Ik was ziek.", "Ik ben moe.", "Ja of nee?", "We eten om zes uur.", "Let op!", "Ik heb late dienst.", "In 't weekend.", "Ben zo terug.", "Gebroken been.", "Later."},
		"tr": {"O geldi.", "Şu an toplantıdayım.", "On dakika sonra.", "Ankara'da kar yağıyor.", "Ahmet'i gördüm.", "Ali ve Can geldi."},
		"pl": {"Kasia i Tomek już idą.", "On wyjechał.", "O której?", "Ja też.", "Dobrze by było."},
		"vi": {"Em đang ở nhà.", "Con đi học chưa?", "Đừng lo.", "Nói to lên.", "Em à?"},
		"id": {"Dia sudah pulang.", "Aku tak tahu.", "Satu per satu.", "Super enak!"},
		"ms": {"Dia sudah balik.", "Tak perlu.", "Melebihi had.", "Super sedap!"},
	} {
		target := "en"
		if code == "en" {
			target = "es"
		}
		for _, text := range sentences {
			if LanguageMismatch(text, code) {
				t.Errorf("%q does not read as %s", text, code)
			}
			if got := TranslateInto(target, code, text); got != target {
				t.Errorf("main %s: %q goes into %s", code, text, got)
			}
		}
	}
}

// TestLanguageMismatchBorrowedWords: a word that English shares with many
// languages (ok, plan, minutes) does not make a short sentence English.
func TestLanguageMismatchBorrowedWords(t *testing.T) {
	for code, sentences := range map[string][]string{
		"fr": {"On est d'accord.", "On s'est trompés.", "On s’excuse.", "On part ?", "On a cinq minutes.", "Son message est clair.", "Non, stop !"},
		"es": {"No, ok.", "No idea.", "A real plan.", "Con ok."},
		"de": {"So was!", "Also was?", "Bin am Start."},
		"it": {"Non so.", "Non so con chi.", "Per me ok.", "No, ok.", "Siamo in call."},
		"pt": {"For real?", "Do job."},
		"nl": {"Is open.", "Is over.", "Was half zes."},
		"tr": {"Son plan.", "Son problem."},
		"pl": {"To ten.", "To problem.", "To ok."},
		"vi": {"Con ok."},
	} {
		for _, text := range sentences {
			if LanguageMismatch(text, code) {
				t.Errorf("%q does not read as %s", text, code)
			}
			if got := TranslateInto("en", code, text); got != "en" {
				t.Errorf("main %s: %q goes into %s", code, text, got)
			}
		}
	}
}

// TestTranslateIntoShortEnglish: English sentences with words that other
// languages use too still go into the main language. "No." is Spanish and
// Italian as well, and stays for these.
func TestTranslateIntoShortEnglish(t *testing.T) {
	for main := range commonLatinWords {
		for _, text := range []string{
			"I've got a question.", "I don't know.", "I'm hungry.", "I'll be there.", "Call me.", "Me too.", "No way!", "Wait a second.", "It's nine o'clock.",
			"I’ve graduated.", "No.", "No problem.", "Hi.", "I do.", "I see.", "Not me.", "Let me in.", "In an hour.", "So do I.", "Not now.", "Let's go.", "Come here.",
			"Help me!", "Excuse me.", "I understand.", "I don't care.", "He has a meeting.", "Was Tom sick?", "Meeting in an hour.", "Not bad.", "Really?", "They met.",
			"I agree.", "Trust me.", "Follow me.", "He has a dog.", "No kidding!", "I promise.",
		} {
			want := main
			if text == "No." && slices.Contains([]string{"es", "it"}, main) {
				want = "en"
			}
			if got := TranslateInto("en", main, text); got != want {
				t.Errorf("main %s: %q goes into %s, want %s", main, text, got, want)
			}
		}
	}
}

// TestTranslateIntoWordsOfOne: a word that two languages have can be far more
// common in one of them, and then counts for that one only. "Per", "come" and
// "super" are English words too, but "Per favore." is Italian. "Second" is a
// French word too, but "Second floor." is English. The "non" of "non-refundable"
// is not the Italian word.
func TestTranslateIntoWordsOfOne(t *testing.T) {
	for _, tc := range []struct{ target, main, text, want string }{
		{"it", "en", "Per favore.", "en"},
		{"it", "en", "Come ti chiami?", "en"},
		{"de", "en", "Super Idee!", "en"},
		{"it", "en", "Miles per hour.", "it"},
		{"it", "en", "Non capisco.", "en"},
		{"it", "en", "Non-refundable.", "it"},
		{"en", "fr", "Second floor.", "fr"},
		{"pt", "it", "Certo, perfetto.", "pt"},
		{"pt", "es", "Muy diferente.", "pt"},
	} {
		if got := TranslateInto(tc.target, tc.main, tc.text); got != tc.want {
			t.Errorf("main %s: %q goes into %s, want %s", tc.main, tc.text, got, tc.want)
		}
	}
}

// TestLanguageMismatchAllEnglish: a short sentence of English words alone is
// not taken for its own translation, though none of them is a common word.
func TestLanguageMismatchAllEnglish(t *testing.T) {
	for code := range commonLatinWords {
		for _, text := range []string{"Not now.", "Can't sleep.", "Everything's ready.", "Leave me alone.", "Never again!"} {
			if got := LanguageMismatch(text, code); got != (code != "en") {
				t.Errorf("LanguageMismatch(%q, %s) = %v", text, code, got)
			}
		}
	}
}

// TestTranslateIntoLoanwords: English words that another language borrows, and
// an English title, do not make a sentence English.
func TestTranslateIntoLoanwords(t *testing.T) {
	for main, sentences := range map[string][]string{
		"de": {"Nächster Call 15 Uhr.", "Team Call verschoben.", "Uns fehlt das Know-how.", "Ich höre gerade Let It Go.", "Ich habe Here Comes the Sun gehört."},
		"es": {"Call con Marta.", "Tenemos el know-how."},
		"fr": {"Prochain call lundi.", "Happy hour ce soir ?"},
		"it": {"Call con Marco.", "Ci manca il know-how."},
		"nl": {"Call met Anna."},
		"pl": {"Call z Anną."},
		"pt": {"Próxima call segunda.", "Happy hour hoje?", "Temos o know-how."},
	} {
		for _, text := range sentences {
			if LanguageMismatch(text, main) {
				t.Errorf("%q does not read as %s", text, main)
			}
			if got := TranslateInto("en", main, text); got != "en" {
				t.Errorf("main %s: %q goes into %s", main, text, got)
			}
		}
	}
}

// TestLanguageMismatchNames: units, keys and names that stay as they are in
// a translation do not read as English text left untranslated.
func TestLanguageMismatchNames(t *testing.T) {
	for code := range commonLatinWords {
		for _, text := range []string{"500 m", "2 t", "T-shirt", "3:30 p.m.", "Ctrl+M", "Re: Voxt", "Google Now", "Here Maps", "Teams Call", "Office for Mac", "Don't Starve", "Today", "Black Friday", "Take Two", "Don't Look Up", "Don’t Look Up", "Follow-up", "Non-stop"} {
			if LanguageMismatch(text, code) {
				t.Errorf("%q does not read as %s", text, code)
			}
		}
	}
}
