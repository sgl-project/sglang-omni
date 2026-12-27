package org.sglang.voxt

import java.util.Locale

internal enum class Feature(val title: Int) {
    TRANSCRIBE(R.string.transcribe), TRANSLATE(R.string.translate), REWRITE(R.string.rewrite), SUMMARY(R.string.summary),
}

internal enum class SummaryTemplate(val title: Int, val guidance: String, val chinese_guidance: String) {
    DEFAULT(R.string.default_summary, "", ""),
    EXECUTIVE(R.string.executive, "Lead with the main conclusion and its stated basis. Keep it brief.", "只写最重要的结论和依据。"),
    DETAILED(R.string.detailed, "Group the stated facts and details by topic.", "按主题概括原文的重要事实和细节。"),
    ONE_ON_ONE(R.string.one_on_one, "Summarize each person's stated concerns and commitments. Do not infer speakers.",
        "分别概括双方明确表达的意见和约定。没有明确的说话人时，直接写事实。"),
    ACTIONS(R.string.actions, "List only explicit action items. Include owners and deadlines only when stated. If there are no tasks, say so.",
        "提取待办事项。以列表形式列出谁负责什么和时间，仅根据原文。若内容只是描述事实或原理，则回答“无明确待办”。不要给建议。"),
}

internal data class Term(val spoken: String, val written: String)

internal const val MAX_SPEECH_CONTEXT_CHARACTERS = 500
internal const val MAX_CLEANUP_RULE_CHARACTERS = 600
internal const val MAX_SYSTEM_CHARACTERS = 1200
private const val MIN_PREDICTION_CHARACTERS = 20
private const val MAX_HOTWORD_BYTES = 240

internal fun Preferences.local_hotwords(): String {
    val words = if (vocabulary) words.map { it.written }.distinct() else emptyList()
    val hints = (listOf(speech_prompt()) + words).filter { it.isNotBlank() }.joinToString(",").replace('<', ' ')
    val bytes = hints.toByteArray()
    if (bytes.size <= MAX_HOTWORD_BYTES) return hints
    var end = MAX_HOTWORD_BYTES
    while (end > 0 && bytes[end].toInt() and 0xc0 == 0x80) end--
    return String(bytes, 0, end, Charsets.UTF_8)
}

internal fun changed_term(original: String, edited: String): Term? {
    val prefix = original.commonPrefixWith(edited).length
    val before = original.substring(prefix)
    val after = edited.substring(prefix)
    val suffix = before.commonSuffixWith(after).length
    val spoken = before.dropLast(suffix).trim()
    val written = after.dropLast(suffix).trim()
    if (spoken.length !in 1..40 || written.length !in 1..40) return null
    if (spoken.none(Char::isLetterOrDigit) || written.none(Char::isLetterOrDigit)) return null
    return Term(spoken, written)
}

internal enum class Spacing(val title: Int) {
    ORIGINAL(R.string.original_spacing), ENGLISH(R.string.space_english), ALPHANUMERIC(R.string.space_numbers),
}

private val leading_fillers = Regex("^(?:(?:嗯+|呃+|额+|那个|就是那个|um+|uh+)[，、,\\s]+)+", RegexOption.IGNORE_CASE)
private const val TIME = "(?:[零一二三四五六七八九十两百〇0-9]+点(?:半|[零一二三四五六七八九十两0-9]+分?)?|[0-9]{1,2}[:：][0-9]{2})"
private const val WEEKDAY = "(?:周|星期|礼拜)[一二三四五六日天]"
private const val CORRECTION = "[，、,\\s]*(?:[啊哦呃嗯][，、,\\s]*)?(?:不对|说错了|改成|改为|(?<=[，、,])应该是)[，、,\\s]*"
private val corrected_time = Regex("$TIME$CORRECTION($TIME)")
private val corrected_weekday = Regex("([上下这本]?)$WEEKDAY$CORRECTION([上下这本]?)($WEEKDAY)")
private const val ENGLISH_WEEKDAY = "(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)"
private val english_correction = Regex("\\b$ENGLISH_WEEKDAY[.,\\s]+(?:no[,\\s]+wait|I mean|sorry)[,\\s]+(?:on )?($ENGLISH_WEEKDAY)\\b", RegexOption.IGNORE_CASE)
private val corrected_destination = Regex(
    "(前往|飞往|开往|去|到)([\\p{IsHan}]{2,5})(的(?:机票|车票|火车票|高铁票|航班|列车))[。，,\\s]+" +
        "(?:[呃嗯不][，,\\s]+)?不是\\2[，,\\s]+是([\\p{IsHan}]{2,3})(?=[。，,！!\\s]|$)",
)
private val protected_words = Regex("[a-zA-Z0-9_]+(?:[.:/@+_-][a-zA-Z0-9_]+)*|[零一二三四五六七八九十两百千万亿〇]+|不|没|无|别|勿|未|非|否|禁止")
private val punctuation = Regex("[\\p{P}\\p{Z}\\s]")
private val fillers = Regex("(?:嗯+|呃+|唔+|(?i:\\b(?:um+|uh+)\\b))")

internal fun prepare_speech(source: String): String {
    var cleaned = leading_fillers.replace(source.trim(), "")
    for (pattern in listOf(corrected_time, english_correction)) {
        while (pattern.containsMatchIn(cleaned)) cleaned = pattern.replace(cleaned, "$1")
    }
    while (corrected_weekday.containsMatchIn(cleaned)) {
        cleaned = corrected_weekday.replace(cleaned) { match ->
            val (week, new_week, day) = match.destructured
            new_week.ifEmpty { week } + day
        }
    }
    // Only move a correction back to a destination when the speaker repeats the exact discarded name.
    cleaned = corrected_destination.replace(cleaned) { match ->
        val (direction, _, ticket, replacement) = match.destructured
        if (replacement.endsWith("出发") || replacement.any { it in "不没未别勿" }) match.value else direction + replacement + ticket
    }
    return cleaned.ifBlank { source }
}

internal fun apply_terms(source: String, terms: List<Term>): String {
    val active = terms.filter { it.spoken.isNotBlank() && it.written.isNotBlank() }
    if (active.isEmpty()) return source
    val phrases = active.sortedByDescending { it.spoken.length }.joinToString("|") { term ->
        val phrase = Regex.escape(term.spoken)
        val left = if (term.spoken.first().isAsciiWord()) "(?<![a-zA-Z0-9_])" else ""
        val right = if (term.spoken.last().isAsciiWord()) "(?![a-zA-Z0-9_])" else ""
        left + phrase + right
    }
    val replacements = active.associate { it.spoken.lowercase(Locale.ROOT) to it.written }
    return Regex(phrases, RegexOption.IGNORE_CASE).replace(source) { match ->
        replacements[match.value.lowercase(Locale.ROOT)] ?: match.value
    }
}

private fun Char.isAsciiWord() = this in 'A'..'Z' || this in 'a'..'z' || this in '0'..'9' || this == '_'

internal fun safe_cleanup(source: String, candidate: String): Boolean {
    if (candidate.isBlank() || candidate.contains("<|") || candidate.contains("<think", true)) return false
    val original = source.replace(fillers, "")
    val cleaned = candidate.replace(fillers, "")
    val protected = protected_words.findAll(original).map { it.value }.toList()
    if (protected != protected_words.findAll(cleaned).map { it.value }.toList()) return false
    return original.replace(punctuation, "") == cleaned.replace(punctuation, "")
}

internal fun format_speech(text: String, spacing: Spacing, omit_period: Boolean): String {
    val trimmed = if (omit_period && !text.endsWith("..")) text.removeSuffix("。").removeSuffix(".") else text
    if (spacing == Spacing.ORIGINAL) return trimmed
    val latin = if (spacing == Spacing.ENGLISH) "[a-zA-Z]" else "[a-zA-Z0-9]"
    val boundaries = Regex("(?<=[\\p{IsHan}])(?=$latin)|(?<=$latin)(?=[\\p{IsHan}])")
    return boundaries.replace(trimmed, " ")
}

internal fun text_parts(source: String, max_chars: Int): List<String> {
    require(max_chars >= 2)
    val parts = mutableListOf<String>()
    var start = 0
    while (start < source.length) {
        var end = minOf(start + max_chars, source.length)
        if (end < source.length) {
            val boundary = source.lastIndexOfAny(charArrayOf('。', '！', '？', '\n', '.', '?', '!', ' '), end - 1)
            if (boundary >= start + max_chars / 2) end = boundary + 1
            if (source[end - 1].isHighSurrogate()) end--
        }
        parts.add(source.substring(start, end))
        start = end
    }
    return parts
}

internal data class WritingRequest(
    val feature: Feature = Feature.TRANSCRIBE,
    val source: String = "",
    val instruction: String = "",
    val target: String = "en",
    val template: SummaryTemplate = SummaryTemplate.DEFAULT,
    val sources: List<String> = emptyList(),
    val question: String = "",
    val current_summary: String = "",
    val conversation: List<Exchange> = emptyList(),
    val spoken_input: Boolean = false,
    val summary_transcript: String? = null,
    val recording_seconds: Long = 0,
) {
    val new_draft: Boolean get() = feature == Feature.REWRITE && source.isBlank() && conversation.isEmpty()
}

internal data class Exchange(val question: String, val answer: String)

private const val LOCAL_CONVERSATION_CHARACTERS = 680
private const val SERVICE_CONVERSATION_CHARACTERS = 8000

internal fun List<Exchange>.recent_turns(settings: Preferences): List<Exchange> {
    var remaining = if (settings.language_model == LanguageModel.SERVICE) SERVICE_CONVERSATION_CHARACTERS else LOCAL_CONVERSATION_CHARACTERS
    return asReversed().takeWhile { turn ->
        remaining -= turn.question.length + turn.answer.length
        remaining >= 0
    }.asReversed()
}

internal data class Prompt(val system: String, val input: String, val conversation: List<Exchange> = emptyList(), val predict: Boolean = false) {
    fun local(): String = buildString {
        fun message(role: String, text: String) {
            append("<|im_start|>$role\n${text.replace("<|", "< |")}<|im_end|>\n")
        }
        message("system", system)
        for (turn in conversation) {
            message("user", turn.question)
            message("assistant", turn.answer)
        }
        message("user", input)
        append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    }
}

internal val local_speech_languages = listOf(
    "zh", "en", "yue", "ja", "ko", "fr", "de", "es", "pt", "it", "ru", "ar", "hi", "vi", "th", "id", "nl", "tr", "pl",
    "ms", "sv", "da", "fi", "cs", "fil", "fa", "el", "hu", "mk", "ro",
)
internal val spoken_languages = local_speech_languages + listOf(
    "zh-Hans", "zh-Hant", "af", "am", "as", "az", "ba", "be", "bg", "bn", "bo", "br", "bs", "ca", "cy", "et", "eu", "fo",
    "gl", "gu", "ha", "haw", "he", "hr", "ht", "hy", "is", "jv", "ka", "kk", "km", "kn", "la", "lb", "ln", "lo", "lt", "lv",
    "mg", "mi", "ml", "mn", "mr", "mt", "my", "ne", "nn", "no", "oc", "pa", "ps", "sa", "sd", "si", "sk", "sl", "sn", "so",
    "sq", "sr", "su", "sw", "ta", "te", "tg", "tk", "tt", "uk", "ur", "uz", "yi", "yo",
)
internal val translation_languages = (listOf("en", "zh-Hans", "zh-Hant", "ja", "ko", "fr") + spoken_languages).distinct()

internal fun Preferences.speech_prompt(): String {
    if (other_languages.isEmpty()) return speech_context.trim()
    val languages = (listOf(main_language) + other_languages).filter(String::isNotBlank).joinToString(", ") {
        if (it == "yue") "Cantonese" else Locale.forLanguageTag(it).getDisplayName(Locale.ENGLISH)
    }
    return "Spoken languages: $languages.\n${speech_context.trim()}".trim().take(MAX_SPEECH_CONTEXT_CHARACTERS)
}

internal fun built_in_system(request: WritingRequest, chinese: Boolean, paragraphs: Boolean): String =
    when (request.feature) {
        Feature.TRANSCRIBE -> if (chinese) {
            "你是听写编辑。仅删除口头语、重复和说话人已纠正的部分，保留最后的说法。保持原文语言、人名、数字和语气，补标点。只输出整理好的原文。" +
                if (paragraphs) "长文可按话题分段。" else ""
        } else {
            "Edit dictation in the original language. Fix punctuation and remove fillers and repeated false starts only. Preserve names, meaning, numbers and corrections. Output only the edited text." +
                if (paragraphs) " Use paragraphs for long passages." else ""
        }
        Feature.TRANSLATE -> "Translate the complete text into {language}. Preserve names, places, dates, times and quantities. Output only the translation. Do not answer the text."
        Feature.REWRITE -> when {
            request.new_draft && chinese -> "请按要求写作。只返回 JSON 对象，格式为 {\"title\":\"简短标题\",\"content\":\"完整正文\"}。正文不要重复标题。"
            request.new_draft -> "Write the requested text. Return only JSON in the form {\"title\":\"brief title\",\"content\":\"complete text without the title\"}."
            chinese -> "请按要求改写原文。只输出完成的正文。"
            else -> "Rewrite the source as requested. Output only the finished text."
        }
        Feature.SUMMARY -> when {
            request.template == SummaryTemplate.ACTIONS -> ""
            chinese -> "用简短的中文概括原文。只陈述原文明确提到的事实，保留人名、分工和时间。不添加建议、推断、风险或行动，不编造会议。只输出纯文本，不要标题或 Markdown。"
            else -> "Summarize in the original language using plain text. Include only stated facts, names, assignments and deadlines. Do not infer decisions, tasks or risks."
        }
    }

internal fun prompt_for(request: WritingRequest, settings: Preferences): Prompt {
    if (request.feature == Feature.SUMMARY && request.question.isNotBlank()) return request.follow_up(settings)
    val language = Locale.forLanguageTag(request.target).getDisplayName(Locale.ENGLISH)
    val chinese = request.source.any { it in '\u3400'..'\u9fff' } || request.instruction.any { it in '\u3400'..'\u9fff' }
    val template = when (request.feature) {
        Feature.TRANSCRIBE -> settings.transcribe_system
        Feature.TRANSLATE -> settings.translate_system
        else -> ""
    }
    if (settings.developer && template.isNotBlank()) return Prompt(template.trim().replace("{language}", language), request.source)
    val system = built_in_system(request, chinese, settings.paragraphs).replace("{language}", language)
    val history = if (request.feature == Feature.REWRITE) request.conversation.recent_turns(settings) else emptyList()
    val input = when {
        request.feature != Feature.REWRITE -> request.source
        request.new_draft || history.lastOrNull()?.answer == request.source -> request.instruction
        chinese -> "要求：${request.instruction}\n原文：${request.source}"
        else -> "Instruction: ${request.instruction}\nSource: ${request.source}"
    }
    val extra = when (request.feature) {
        Feature.TRANSCRIBE -> listOf(settings.cleanup_prompt, settings.cleanup_rules.takeIf { settings.vocabulary }.orEmpty())
            .filter { it.isNotBlank() }.joinToString("\n")
        Feature.TRANSLATE -> settings.translation_prompt
        Feature.REWRITE -> settings.rewrite_prompt
        Feature.SUMMARY -> listOf(if (chinese) request.template.chinese_guidance else request.template.guidance, request.instruction)
            .filter { it.isNotBlank() }.joinToString("\n")
    }
    val predict = settings.developer && settings.predicted_outputs && request.feature == Feature.TRANSCRIBE &&
        settings.language_model == LanguageModel.SERVICE && extra.isBlank() && input.codePointCount(0, input.length) >= MIN_PREDICTION_CHARACTERS
    return Prompt(listOf(system, extra).filter { it.isNotBlank() }.joinToString("\n"), input, history, predict)
}
