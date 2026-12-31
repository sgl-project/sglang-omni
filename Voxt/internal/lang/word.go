package lang

import (
	"strings"
	"unicode"
)

// WordMark says whether r is a mark inside a word, such as a vowel sign of
// Hindi, Bengali or Tamil. Unicode does not count these as letters, though
// they spell the word ("पता" is an address, "पिता" a father). The scripts
// here put spaces between words; Thai, Lao, Khmer and Burmese, which have
// such marks too, do not.
func WordMark(r rune) bool {
	return unicode.IsMark(r) && unicode.In(r, unicode.Devanagari, unicode.Bengali, unicode.Gurmukhi, unicode.Gujarati,
		unicode.Oriya, unicode.Tamil, unicode.Telugu, unicode.Kannada, unicode.Malayalam, unicode.Sinhala, unicode.Thaana)
}

// OptionalSign says whether r is a sign that is often left out, so that a
// snippet matches with and without it: a point of Arabic or Hebrew, an
// accent that no letter includes, a zero-width joiner (Unicode's inherited
// script), the dot of Hindi and Punjabi ("फ़ोन" or "फोन"), the visarga of
// Hindi ("दुःख" or "दुख"), a nasal sign of Hindi, Bengali, Punjabi,
// Gujarati or Odia ("माँ" or "मां", "পাঁচ" or "পাচ"), or the silent sign of
// Thai ("อีเมล์" or "อีเมล").
func OptionalSign(r rune) bool {
	return unicode.Is(unicode.Inherited, r) || unicode.IsMark(r) && unicode.In(r, unicode.Arabic, unicode.Hebrew) ||
		strings.ContainsRune("\u093c\u0a3c\u0903\u0901\u0902\u0981\u0a01\u0a02\u0a70\u0a81\u0a82\u0b01\u0e4c", r)
}
