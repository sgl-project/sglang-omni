package org.sglang.voxt

import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import java.io.IOException
import java.lang.Character.UnicodeScript
import java.util.Locale

private val latin_words = mapOf(
    "en" to setOf("hello", "the", "and", "are", "is", "please", "thanks", "thank", "you", "this", "what", "with", "tomorrow", "we", "meet", "at", "my"),
    "fr" to setOf("bonjour", "merci", "nous", "vous", "je", "suis", "les", "une", "pour", "avec", "pas", "demain", "est", "et"),
    "de" to setOf("hallo", "danke", "ich", "sie", "wir", "der", "die", "das", "und", "ist", "mit", "für", "morgen", "nicht"),
    "es" to setOf("hola", "gracias", "los", "las", "una", "el", "qué", "con", "para", "por", "mañana", "buenos", "días", "es"),
    "it" to setOf("ciao", "grazie", "domani", "sono", "una", "con", "per", "come", "buongiorno", "gli", "il", "della"),
    "pt" to setOf("olá", "obrigado", "obrigada", "amanhã", "com", "uma", "você", "para", "não", "bom", "dia"),
    "nl" to setOf("hallo", "dank", "het", "jij", "een", "voor", "met", "vandaag", "morgen", "en", "niet"),
)
private val words = Regex("""\p{IsLatin}+|[\p{L}&&[^\p{IsLatin}]]+""")
private const val MAJORITY = 0.5
private const val MIN_TRANSLATED_SHARE = 0.25

private fun scripts(language: String): Set<UnicodeScript> = when (language.substringBefore('-')) {
    "zh", "yue" -> setOf(UnicodeScript.HAN)
    "ja" -> setOf(UnicodeScript.HAN, UnicodeScript.HIRAGANA, UnicodeScript.KATAKANA)
    "ko" -> setOf(UnicodeScript.HAN, UnicodeScript.HANGUL)
    "ru", "uk", "bg", "be", "mk", "kk", "tg", "tt", "ba" -> setOf(UnicodeScript.CYRILLIC)
    "ar", "fa", "ur", "ps", "sd" -> setOf(UnicodeScript.ARABIC)
    "hi", "mr", "ne", "sa" -> setOf(UnicodeScript.DEVANAGARI)
    "bn", "as" -> setOf(UnicodeScript.BENGALI)
    "he", "yi" -> setOf(UnicodeScript.HEBREW)
    "th" -> setOf(UnicodeScript.THAI)
    "el" -> setOf(UnicodeScript.GREEK)
    "ta" -> setOf(UnicodeScript.TAMIL)
    "te" -> setOf(UnicodeScript.TELUGU)
    "gu" -> setOf(UnicodeScript.GUJARATI)
    "ms", "tr", "vi", "pl", "id", "sv", "da", "fi", "cs", "fil", "hu", "ro", "af", "ca", "hr", "sk", "sl",
    in latin_words -> setOf(UnicodeScript.LATIN)
    else -> emptySet()
}

private fun String.script_share(scripts: Set<UnicodeScript>): Double {
    val letters = filter(Char::isLetter)
    return if (letters.isEmpty()) 0.0 else letters.count { UnicodeScript.of(it.code) in scripts }.toDouble() / letters.length
}

private fun String.likely_languages(): Set<String> {
    val tokens = words.findAll(lowercase(Locale.ROOT)).map { it.value }.toList()
    val scores = latin_words.mapValues { (_, common) -> tokens.count { it in common } }
    val best = scores.values.max()
    return if (best > 0) scores.filterValues { it == best }.keys else emptySet()
}

internal fun WritingRequest.translation_target(main: String): String {
    if (main.isEmpty() || main == target || source.script_share(scripts(target)) < MAJORITY) return target
    if (source.script_share(scripts(main)) >= MAJORITY) {
        val likely = source.likely_languages()
        if (target !in likely || main in likely) return target
    } else Unit
    return if (main == "zh") "zh-Hans" else main
}

internal class Untranslated : IOException("The model returned untranslated text")

internal suspend fun translate_part(prompt: Prompt, target: String, generate: suspend (Prompt) -> String): String {
    val source = prompt.input
    val expected = scripts(target)
    val latin = UnicodeScript.LATIN in expected
    val source_share = source.script_share(expected)
    val tokens = words.findAll(source.lowercase(Locale.ROOT)).map { it.value }.toList()
    val first = generate(prompt).trim()
    if (tokens.isEmpty() || source_share >= MAJORITY && !latin) return first
    val folded = source.filter(Char::isLetterOrDigit)
    fun looks_untranslated(answer: String): Boolean {
        if (folded.equals(answer.filter(Char::isLetterOrDigit), ignoreCase = true)) return true
        if (expected.isEmpty() || answer.none(Char::isLetter)) return false
        if ("($source)" in answer || "（$source）" in answer) return false
        val translated = words.findAll(answer.lowercase(Locale.ROOT)).map { it.value }.toList()
        return translated.asSequence().windowed(tokens.size).any { it == tokens } ||
            source_share < MAJORITY && answer.script_share(expected) < MIN_TRANSLATED_SHARE
    }
    if (!looks_untranslated(first)) return first
    currentCoroutineContext().ensureActive()
    val language = Locale.forLanguageTag(target).getDisplayName(Locale.ENGLISH)
    val strict = "Return only the translation in $language. Translate the entire input, without echoing the source or explaining it."
    val second = generate(prompt.copy(system = "${prompt.system}\n$strict")).trim()
    currentCoroutineContext().ensureActive()
    if (looks_untranslated(second) && expected.isNotEmpty()) {
        val likely = source.likely_languages()
        val name = tokens.size == 1 && source.firstOrNull(Char::isLetter)?.isUpperCase() == true &&
            source.script_share(setOf(UnicodeScript.LATIN)) == 1.0 && likely.isEmpty()
        if (!name && (source_share < MAJORITY || latin && likely.isNotEmpty() && target !in likely)) throw Untranslated()
    } else Unit
    return second
}
