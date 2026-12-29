package compose

import "testing"

// TestLanguageMismatchSharedWords: a sentence is not taken for another
// language because of the words it shares with it. Spanish "me" and "he" are
// English words too, and Portuguese "que" is a Spanish one.
func TestLanguageMismatchSharedWords(t *testing.T) {
	for code, sentences := range map[string][]string{
		"en": {"Come here.", "Miles per hour.", "Super cool!"},
		"fr": {"J'en veux deux.", "Me voilà.", "Que faire ?", "Mes amis arrivent."},
		"es": {"Me voy a casa.", "He hablado con Ana.", "¿Has visto a mi hermano?", "Lo siento mucho.", "Está lloviendo.", "Dame tu número."},
		"de": {"Was gibt es Neues?", "Am Freitag liefern wir aus.", "Er will nach Hause.", "Wir treffen uns um drei.", "Vielen Dank!", "Los geht's!", "Hi zusammen!"},
		"it": {"Me ne vado.", "Mi piace.", "Ti chiamo tra un'ora.", "Va bene.", "Mai visto!", "I bambini dormono."},
		"pt": {"A reunião começou.", "O que você acha?", "Me liga depois.", "A gente se fala por lá.", "Fica na esquina.", "Vou à praia."},
		"nl": {"Ik was ziek.", "Ik ben moe.", "Koffie of thee?", "We eten om zes uur.", "Let op!", "Ik heb late dienst."},
		"tr": {"O geldi.", "Şu an toplantıdayım.", "On dakika sonra.", "Ankara'da kar yağıyor.", "Ahmet'i gördüm.", "Ali ve Can geldi."},
		"pl": {"Kasia i Tomek już idą.", "On wyjechał.", "O której?", "Ja też.", "Dobrze by było."},
		"vi": {"Em đang ở nhà.", "Con đi học chưa?", "Đừng lo.", "Nói to lên."},
		"id": {"Dia sudah pulang.", "Aku tak tahu.", "Satu per satu.", "Super enak!"},
		"ms": {"Dia sudah balik.", "Tak perlu.", "Melebihi had.", "Super sedap!"},
	} {
		for _, text := range sentences {
			if LanguageMismatch(text, code) {
				t.Errorf("%q does not read as %s, but as %v", text, code, latinLanguages(text))
			}
		}
	}
}

// TestTranslateIntoShortEnglish: English sentences made up mostly of words
// that other languages use too still go into the main language.
func TestTranslateIntoShortEnglish(t *testing.T) {
	for main := range commonLatinWords {
		for _, text := range []string{"I've got a question.", "I don't know.", "I'm hungry.", "I'll be there.", "Call me.", "Me too.", "No way!", "Wait a second.", "It's nine o'clock."} {
			if got := TranslateInto("en", main, text); got != main {
				t.Errorf("main %s: %q goes into %s", main, text, got)
			}
		}
	}
}
