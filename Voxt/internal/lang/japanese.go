package lang

import (
	"strings"
	"unicode"
)

// japaneseForms are common characters only Japanese writes: neither Chinese
// script has them (駅 is 驛 and 驿).
const japaneseForms = "駅図売読働込円気対実営単発変楽経済験関県圧仏広転辺団仮価労帰応択沢浄渋焼総続縄覚訳銭鉄闘齢歳権検様歩毎戻渉黒黙児亜悪囲隠栄桜穏絵壊懐拡勧歓観陥巻犠拠挙郷暁恵掲渓蛍軽鶏撃剣圏険顕厳竜峠畑"

// chineseOnly are everyday Chinese characters Japanese does not write: a
// Chinese sentence may name a place in Japan (我去金沢).
const chineseOnly = "你您她它们們这這吗嗎呢吧啊么麼没很还還让讓哪谁我"

// WrittenInJapanese reports whether text's characters say it is Japanese:
// kana, or a form only Japanese has. Words in characters both languages have
// (日本語, 国会) are not told apart: only the speech model's language does that.
func WrittenInJapanese(text string) bool {
	if strings.ContainsFunc(text, func(r rune) bool { return unicode.In(r, unicode.Hiragana, unicode.Katakana) }) {
		return true
	}
	return strings.ContainsAny(text, japaneseForms) && !strings.ContainsAny(text, chineseOnly)
}

// spokenCode is the lang code of a language as a speech model reports it: a
// code ("ja") or an English name (Qwen's "Japanese", Whisper's "japanese").
func spokenCode(said string) string {
	if c := Canonical(said); c != "" {
		return c
	}
	for _, l := range load().all {
		if strings.EqualFold(l.Name, strings.TrimSpace(said)) {
			return l.Code
		}
	}
	return ""
}
