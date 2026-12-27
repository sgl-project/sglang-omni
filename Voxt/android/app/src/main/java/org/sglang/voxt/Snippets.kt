package org.sglang.voxt

internal const val MAX_SNIPPET_LENGTH = 10_000
internal const val MAX_TRIGGER_LENGTH = 80
private const val MIN_CJK_TRIGGER_LENGTH = 3
private const val SENTENCE_MARKS = "。！？；，、：．"
private val sentence_break = Regex("[。！？\\r\\n]|[.!?]\\s")
private val kana = Regex("[\\p{IsHiragana}\\p{IsKatakana}]")

internal fun String.trigger_key(): String = filter(Char::isLetterOrDigit).map(Char::lowercaseChar).joinToString("")

private fun Char?.word_letter(): Boolean = this != null && isLetterOrDigit() && when (Character.UnicodeScript.of(code)) {
    Character.UnicodeScript.HAN, Character.UnicodeScript.HIRAGANA, Character.UnicodeScript.KATAKANA, Character.UnicodeScript.HANGUL -> false
    else -> true
}

internal fun String.valid_trigger(): Boolean = isNotEmpty() && (length >= MIN_CJK_TRIGGER_LENGTH || any { it.word_letter() })

internal fun match_snippet(speech: String, snippets: List<Term>): String? {
    if (snippets.isEmpty()) return null
    val phrase = speech.trim { !it.isLetterOrDigit() }
    if (phrase.isEmpty() || sentence_break.containsMatchIn(phrase)) return null
    val trigger = phrase.trigger_key()
    return snippets.firstOrNull { it.spoken.trigger_key() == trigger }?.written?.trim()
}

private data class SpokenSnippet(val start: Int, val end: Int, val term: Term)

internal fun expand_snippets(source: String, cleaned: String, snippets: List<Term>): String {
    if (snippets.isEmpty()) return cleaned
    // Previously saved short CJK triggers still work alone, but would match ordinary words inside a sentence.
    val triggers = snippets.map { it.spoken.trigger_key() to it }.filter { it.first.valid_trigger() }
        .sortedByDescending { it.first.length }.groupBy { it.first.first() }
    fun matches(text: String): List<SpokenSnippet> = buildList {
        val letters = text.trigger_key()
        val positions = text.indices.filter { text[it].isLetterOrDigit() }
        var index = 0
        while (index < letters.length) {
            val start = positions[index]
            val match = triggers[letters[index]]?.firstOrNull { (trigger, _) ->
                if (!letters.startsWith(trigger, index)) return@firstOrNull false
                val end = positions[index + trigger.length - 1] + 1
                val whole_word = trigger.first().word_letter() || trigger.last().word_letter()
                (!whole_word || !text.getOrNull(start - 1).word_letter() && !text.getOrNull(end).word_letter()) &&
                    !sentence_break.containsMatchIn(text.substring(start, end))
            }
            if (match == null) index++ else {
                index += match.first.length
                add(SpokenSnippet(start, positions[index - 1] + 1, match.second))
            }
        }
    }
    val spoken = matches(source)
    if (spoken.isEmpty()) return cleaned
    val candidates = if (source == cleaned) spoken else matches(cleaned)
    // A punctuation edit must never cause a new private snippet to be inserted.
    val preserve_cleanup = candidates.map { it.term } == spoken.map { it.term }
    val text = if (preserve_cleanup) cleaned else source
    val matches = if (preserve_cleanup) candidates else spoken
    fun gap(left: Char?, right: Char?): Boolean {
        fun han(letter: Char?): Boolean = letter != null && Character.UnicodeScript.of(letter.code) == Character.UnicodeScript.HAN
        fun latin(letter: Char?): Boolean = letter.word_letter() || letter != null && letter in "@#$%"
        return han(left) && latin(right) || latin(left) && han(right)
    }
    val japanese = kana.containsMatchIn(text)
    return buildString {
        var offset = 0
        for (match in matches) {
            append(text, offset, match.start)
            val following = text.getOrNull(match.end)
            var value = match.term.written.trim { it != '\n' && it.isWhitespace() }
            if (following != null && following in "$SENTENCE_MARKS.!?;:,") {
                value = value.trimEnd { it in SENTENCE_MARKS || it in ",;:" }.removeSuffix(following.toString()).ifEmpty { value }
            }
            val spaced = !japanese && !kana.containsMatchIn(value)
            if (spaced && gap(lastOrNull(), value.firstOrNull())) append(' ')
            append(value)
            if (spaced && gap(value.lastOrNull(), following)) append(' ')
            offset = match.end
        }
        append(text, offset, text.length)
    }
}
