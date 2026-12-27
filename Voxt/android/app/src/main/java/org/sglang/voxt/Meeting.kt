package org.sglang.voxt

import org.json.JSONArray
import org.json.JSONObject
import java.io.IOException
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.util.Locale
import kotlin.math.roundToLong

internal const val MEETING_WINDOW_SECONDS = 120
private const val LONG_RECORDING_SECONDS = 90
private const val LONG_RECORDING_UNITS = 120
internal const val MAX_SPEAKER_LENGTH = 64
private val moss_turn = Regex("""\[(\d+(?:[.,]\d+)?)\]\s*\[(S\d+)\]\s*(.+?)\s*\[(\d+(?:[.,]\d+)?)\]""", RegexOption.DOT_MATCHES_ALL)
private val moss_labels = Regex("""\[\s*(?:S\d+|\d+(?:[.,]\d+)?(?:\s*-\s*\d+(?:[.,]\d+)?)?)\s*\]""")

internal data class SpeakerTurn(val start_ms: Long, val end_ms: Long, val speaker: String, val text: String) {
    val timestamp: String get() = String.format(Locale.ROOT, "%02d:%02d", start_ms / 60_000, start_ms / 1000 % 60)

    fun offset_by(offset_ms: Long, label: String = speaker): SpeakerTurn =
        copy(start_ms = start_ms + offset_ms, end_ms = end_ms + offset_ms, speaker = label)
}

internal data class Recognition(val text: String, val turns: List<SpeakerTurn> = emptyList())

internal data class SummaryVersion(val text: String, val model: String, val template: SummaryTemplate, val instruction: String,
    val title: String = "", val elapsed_ms: Long = 0)

// The active version occupies the history row so search, copy and export use the same text.
internal data class SummaryDetails(
    val sources: List<String> = emptyList(),
    val template: SummaryTemplate = SummaryTemplate.DEFAULT,
    val other_versions: List<SummaryVersion> = emptyList(),
    val active_index: Int = other_versions.size,
) {
    fun encode(): String = JSONObject().put("sources", JSONArray(sources)).put("template", template.name)
        .put("active_index", active_index).put("previous", JSONArray(other_versions.map {
            JSONArray(listOf(it.text, it.model, it.template.name, it.instruction, it.title, it.elapsed_ms))
        })).toString()
}

internal fun read_summary(serialized: String): SummaryDetails {
    if (serialized.isBlank()) return SummaryDetails()
    val json = JSONObject(serialized)
    val sources = json.getJSONArray("sources")
    val versions = json.getJSONArray("previous")
    val others = List(versions.length()) { index ->
        val version = versions.getJSONArray(index)
        SummaryVersion(version.getString(0), version.getString(1), SummaryTemplate.valueOf(version.getString(2)),
            version.getString(3), version.optString(4), version.optLong(5, 0))
    }
    val active = json.optInt("active_index", others.size).takeIf { it in 0..others.size } ?: others.size
    return SummaryDetails(List(sources.length()) { sources.getString(it) }, SummaryTemplate.valueOf(json.getString("template")), others, active)
}

private fun Entry.ordered_versions() = summary.other_versions.toMutableList().apply { add(summary.active_index, version) }

internal fun Entry.select_summary_version(index: Int): Entry {
    require(feature == Feature.SUMMARY && index in 0..summary.other_versions.size)
    if (index == summary.active_index) return this
    val others = ordered_versions()
    val selected = others.removeAt(index)
    return copy(text = selected.text, title = selected.title, model = selected.model, instruction = selected.instruction,
        elapsed_ms = selected.elapsed_ms, summary = summary.copy(template = selected.template, other_versions = others, active_index = index))
}

internal fun Entry.regenerated(text: String, model: String, elapsed_ms: Long, request: WritingRequest, title: String = ""): Entry {
    require(feature == Feature.SUMMARY && original == request.source && text.isNotBlank())
    return copy(text = text, title = title, model = model, elapsed_ms = elapsed_ms, instruction = request.instruction,
        summary = SummaryDetails(summary.sources, request.template, ordered_versions()))
}

internal data class Meeting(val turns: List<SpeakerTurn> = emptyList(), val names: Map<String, String> = emptyMap()) {
    val speakers: List<String> = turns.map { it.speaker }.distinct()
    val multiple: Boolean get() = speakers.size >= 2
    fun label(speaker: String): String = names[speaker] ?: speaker

    fun renamed(speaker: String, display: String): Meeting {
        val name = display.trim()
        require(speaker in speakers && name.length in 1..MAX_SPEAKER_LENGTH && name.none(Char::isISOControl))
        return copy(names = if (name == speaker) names - speaker else names + (speaker to name))
    }

    fun transcript(): String = turns.joinToString("\n") { "${label(it.speaker)}: ${it.text}" }

    fun encode(): String {
        if (turns.isEmpty()) return ""
        val rows = JSONArray(turns.map { JSONArray(listOf(it.start_ms, it.end_ms, it.speaker, it.text)) })
        return JSONObject().put("turns", rows).put("names", JSONObject(names)).toString()
    }
}

internal fun read_meeting(encoded: String): Meeting {
    if (encoded.isEmpty()) return Meeting()
    val json = JSONObject(encoded)
    val rows = json.getJSONArray("turns")
    val names = json.getJSONObject("names")
    return Meeting(List(rows.length()) { index ->
        val row = rows.getJSONArray(index)
        SpeakerTurn(row.getLong(0), row.getLong(1), row.getString(2), row.getString(3))
    }, names.keys().asSequence().associateWith { names.getString(it) })
}

internal fun speech_response(response: JSONObject, duration_ms: Long, speakers: Boolean, moss: Boolean): Recognition {
    val raw = (response.opt("text") as? String)?.trim()
    val text = if (moss) raw?.replace(moss_labels, "")?.trim() else raw
    if (!speakers) return Recognition(text ?: throw IOException("Missing transcription"))
    val rows = response.optJSONArray("segments")
    val turns = mutableListOf<SpeakerTurn>()
    fun add(start: Double, end: Double, speaker: String, words: String): Boolean {
        if (!start.isFinite() || !end.isFinite() || start < 0 || end <= start || start * 1000 >= duration_ms ||
            speaker.length !in 1..MAX_SPEAKER_LENGTH || speaker.any(Char::isISOControl) || words.isBlank()) return false
        val start_ms = (start * 1000).roundToLong()
        val end_ms = (end * 1000).roundToLong().coerceAtMost(duration_ms)
        val previous = turns.lastOrNull()
        if (start_ms >= end_ms || previous != null && start_ms < previous.start_ms) return false
        if (previous?.speaker == speaker) {
            turns[turns.lastIndex] = previous.copy(end_ms = maxOf(previous.end_ms, end_ms), text = join_transcript(previous.text, words))
        } else turns.add(SpeakerTurn(start_ms, end_ms, speaker, words))
        return true
    }
    if (rows != null && rows.length() > 0) {
        for (index in 0 until rows.length()) {
            val row = rows.optJSONObject(index)
            if (row == null || !add(row.optDouble("start"), row.optDouble("end"), (row.opt("speaker") as? String).orEmpty().trim(),
                    (row.opt("text") as? String).orEmpty().trim())) {
                turns.clear()
                break
            }
        }
    } else if (moss && raw != null && moss_turn.replace(raw, "").isBlank()) {
        for (match in moss_turn.findAll(raw)) {
            val (start, speaker, words, end) = match.destructured
            if (!add(start.replace(',', '.').toDouble(), end.replace(',', '.').toDouble(), speaker, words.trim())) {
                turns.clear()
                break
            }
        }
    }
    if (turns.isEmpty()) return Recognition(text ?: throw IOException("Missing transcription"))
    val dialogue = turns.fold("") { result, turn -> join_transcript(result, turn.text) }
    if (!text.isNullOrBlank() && text.filter(Char::isLetterOrDigit) != dialogue.filter(Char::isLetterOrDigit)) return Recognition(text)
    return Recognition(dialogue, turns)
}

internal fun Entry.should_summarize(settings: Preferences): Boolean =
    feature == Feature.TRANSCRIBE && !unfinished && text.isNotBlank() && settings.auto_summary &&
        (settings.cleanup || settings.summary_model != null) && settings.for_session(Feature.SUMMARY).language_model != LanguageModel.SERVICE &&
        (meeting.multiple || notes.isNotBlank() || duration_seconds >= LONG_RECORDING_SECONDS && count_units(text) >= LONG_RECORDING_UNITS)

internal fun List<Entry>.summary_request(history: List<Entry>): WritingRequest {
    require(isNotEmpty() && none { it.unfinished })
    val summaries = all { it.feature == Feature.SUMMARY }
    val recordings = if (summaries) {
        val ids = flatMap { it.summary.sources }.toSet()
        history.filter { it.id in ids && it.feature != Feature.SUMMARY && !it.unfinished }
    } else this
    val ordered = recordings.distinctBy { it.id }.sortedBy { it.created }
    val transcript = ordered.joinToString("\n\n") { it.summary_source() }
    // Two summaries may describe the same recording. Never treat their old drafts as extra recordings.
    val use_notes = summaries && ordered.size < 2
    val source = if (use_notes) sortedBy { it.created }.joinToString("\n\n") { it.copy_text } else transcript
    return WritingRequest(Feature.SUMMARY, source, sources = ordered.map { it.id },
        summary_transcript = transcript.takeIf { use_notes }, recording_seconds = ordered.sumOf { it.duration_seconds })
}

private const val TRANSCRIPT_WINDOW_CHARACTERS = 360
private const val LOCAL_TRANSCRIPT_WINDOWS = 3
private const val SERVICE_TRANSCRIPT_WINDOWS = 32
private const val LOCAL_SUMMARY_CHARACTERS = 280
private val search_words = Regex("""[\p{L}\p{N}]+""")

internal fun List<Entry>.question_context(zone: ZoneId): String {
    val completed = filter { !it.unfinished && it.text.isNotBlank() }.distinctBy { it.id }
    val covered = completed.filter { it.feature == Feature.SUMMARY }.flatMap { it.summary.sources }.toSet()
    val date = DateTimeFormatter.ofPattern("uuuu-MM-dd HH:mm", Locale.ROOT).withZone(zone)
    return completed.filterNot { it.id in covered }.sortedBy { it.created }.joinToString("\n\n") { entry ->
        "[${date.format(Instant.ofEpochMilli(entry.created))}]\n${entry.summary_source()}"
    }
}

internal fun WritingRequest.follow_up(settings: Preferences): Prompt {
    val local = settings.language_model != LanguageModel.SERVICE
    val limit = if (local) LOCAL_TRANSCRIPT_WINDOWS else SERVICE_TRANSCRIPT_WINDOWS
    val windows = text_parts(source, TRANSCRIPT_WINDOW_CHARACTERS)
    val transcript = if (windows.size <= limit) source else {
        val query = question + " " + conversation.lastOrNull()?.question.orEmpty()
        val terms = search_words.findAll(query.lowercase()).flatMap { match ->
            val word = match.value
            when {
                word.any { it in '\u3400'..'\u9fff' } -> word.windowed(2).ifEmpty { listOf(word) }
                word.length >= 3 || word.any(Char::isDigit) -> listOf(word)
                else -> emptyList()
            }
        }.toSet()
        val scores = windows.map { passage ->
            val words = passage.lowercase()
            terms.sumOf { if (it in words) it.length else 0 }
        }
        // Keep the beginning and closing decisions when a broad question has no matching terms.
        val selected = (listOf(0, windows.lastIndex) + windows.indices).distinct().sortedByDescending { scores[it] }.take(limit).sorted()
        selected.joinToString("\n…\n") { windows[it] }
    }
    val summary = if (local) current_summary.take(LOCAL_SUMMARY_CHARACTERS) else current_summary
    val language = if (settings.main_language.isEmpty()) "the question's language" else Locale.forLanguageTag(settings.main_language).getDisplayName(Locale.ENGLISH)
    val instruction = "Reply briefly in $language. Base your answer on the transcript. Use prior messages and the summary only as context. " +
        "If the transcript lacks the answer, say so. Do not invent details.\n\nSummary:\n$summary\n\nTranscript:\n$transcript"
    return Prompt(instruction, question.trim(), conversation.recent_turns(settings))
}
