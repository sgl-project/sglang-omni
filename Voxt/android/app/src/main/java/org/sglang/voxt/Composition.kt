package org.sglang.voxt

import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.suspendCancellableCoroutine
import kotlinx.coroutines.withContext
import org.json.JSONException
import org.json.JSONObject
import org.json.JSONTokener
import java.io.IOException
import java.util.concurrent.atomic.AtomicLong
import kotlin.coroutines.resume

private fun interface DraftListener {
    fun update(bytes: ByteArray)
}

private object LocalLanguage {
    private val sequence = AtomicLong()
    private val inference = Dispatchers.Default.limitedParallelism(1)

    init {
        System.loadLibrary("voxt_language")
    }

    private external fun generate(filename: String, prompt: ByteArray, limit: Int, request: Long, listener: DraftListener?): ByteArray?
    private external fun cancel(request: Long)

    suspend fun write(app: Voxt, model: LanguageModel, prompt: Prompt, preview: ((String) -> Unit)?): String = withContext(inference) {
        val path = app.models.language_file(model).absolutePath
        val request = sequence.incrementAndGet()
        suspendCancellableCoroutine { continuation ->
            continuation.invokeOnCancellation { cancel(request) }
            val listener = preview?.let { emit -> DraftListener { bytes -> emit(bytes.toString(Charsets.UTF_8)) } }
            val bytes = generate(path, prompt.local().toByteArray(), 1024, request, listener)
            continuation.resume(bytes?.toString(Charsets.UTF_8)?.trim().orEmpty())
        }
    }
}

internal data class Written(val text: String, val warning: Int? = null, val title: String = "")

private val summary_fence = Regex("""```(?:json|markdown|text)?\s*\n""", RegexOption.IGNORE_CASE)
private val summary_object = Regex("""\{\s*"[^"]+"\s*:""")
private val summary_list = Regex("""^\[\s*[\]{]""")
private val summary_heading = Regex("""^#{1,6}\s+""")
private val summary_bullet = Regex("""^[-*+]\s+""")
private val summary_bold = Regex("""\*\*([^*\n]+)\*\*""")

private fun String.plain_notes(): String = lineSequence().joinToString("\n") { line ->
    line.trim().replace(summary_heading, "").replace(summary_bullet, "• ").replace(summary_bold, "$1")
}.trim()

private fun String.checked_summary(): Written {
    val fence = summary_fence.find(this)
    val output = if (fence == null) trim() else substring(fence.range.last + 1).trim().removeSuffix("```").trim()
    if (output.isBlank() || output.contains("<|") || output.contains("<think", true)) throw IOException("No usable summary")
    if (summary_list.containsMatchIn(output)) throw IOException("Unexpected summary list")
    val start = if (output.startsWith('{')) 0 else summary_object.find(output)?.range?.first
    if (start == null) return Written(output.plain_notes().ifBlank { throw IOException("Empty summary") })
    val body = output.substring(start)
    val document = try {
        val parser = JSONTokener(body)
        val result = parser.nextValue() as? JSONObject ?: throw IOException("Expected a summary object")
        if (parser.nextClean() != '\u0000') throw IOException("Unexpected text after summary")
        result
    } catch (failure: JSONException) {
        throw IOException("Incomplete summary", failure)
    }
    if (document.has("properties") || document.has("\$schema")) throw IOException("Schema returned instead of a summary")
    val blocks = listOfNotNull(document.optJSONObject("transcript_summary"), document)
    fun text(vararg fields: String): String = blocks.firstNotNullOfOrNull { block ->
        fields.firstNotNullOfOrNull { (block.opt(it) as? String)?.plain_notes()?.takeIf(String::isNotEmpty) }
    }.orEmpty()
    fun points(sources: List<JSONObject>, prefix: String, vararg fields: String): String {
        for (source in sources) for (field in fields) {
            val rows = source.optJSONArray(field) ?: continue
            val lines = (0 until rows.length()).mapNotNull { index ->
                (rows.opt(index) as? String)?.plain_notes()?.removePrefix("• ")?.takeIf(String::isNotEmpty)
            }.distinct()
            if (lines.isNotEmpty()) return lines.joinToString("\n") { "$prefix $it" }
        }
        return ""
    }
    val title = text("title").lineSequence().first()
    val overview = text("summary", "content", "body")
    val first_line = overview.substringBefore('\n')
    val notes = listOf(if (title.isNotBlank() && first_line == title && '\n' in overview) overview.substringAfter('\n').trim() else overview,
        points(blocks, "•", "takeaways", "key_takeaways"),
        points(blocks.asReversed(), "☐", "todo_list", "todoItems", "todos")).filter(String::isNotEmpty).joinToString("\n\n")
    if (notes.isBlank()) throw IOException("Missing meeting notes")
    return Written(notes, title = title.takeUnless { it == notes }.orEmpty())
}

internal suspend fun write_text(
    request: WritingRequest,
    settings: Preferences,
    generate: suspend (Prompt) -> String,
): Written {
    val transcribe = request.feature == Feature.TRANSCRIBE
    val snippets = if (transcribe) match_snippet(request.source, settings.snippets) else null
    if (snippets != null) return Written(snippets)
    val question = request.feature == Feature.SUMMARY && request.question.isNotBlank()
    // A spoken rewrite dictates the instruction, never the selected text.
    val terms = if (settings.vocabulary) settings.words else emptyList()
    fun dictation(text: String, cleanup: Boolean) = apply_terms(if (cleanup) prepare_speech(text) else text, terms)
    val original = when {
        transcribe -> dictation(request.source, settings.cleanup)
        request.feature == Feature.TRANSLATE && request.spoken_input -> dictation(request.source, settings.translation_cleanup)
        else -> request.source
    }
    val instruction = if (request.feature == Feature.REWRITE && request.spoken_input) dictation(request.instruction, settings.rewrite_cleanup)
        else request.instruction
    val target = if (request.feature == Feature.TRANSLATE) request.copy(source = original).translation_target(settings.main_language) else request.target
    val input = request.copy(source = original, instruction = instruction, target = target)
    var warning: Int? = null
    val result = if (transcribe && !settings.cleanup) original else {
        val parts = if (question) listOf(original)
            else text_parts(original, 620).ifEmpty { listOf("") }
        val outputs = mutableListOf<String>()
        for (part in parts) {
            currentCoroutineContext().ensureActive()
            val prompt = prompt_for(input.copy(source = part), settings)
            val answer = if (input.feature == Feature.TRANSLATE) translate_part(prompt, target, generate) else generate(prompt).trim()
            if (answer.isBlank() || answer.contains("<|") || answer.contains("<think", true)) {
                throw IOException("No usable writing result")
            }
            when {
                input.new_draft -> {
                    val body = answer.removePrefix("```json").removePrefix("```").removeSuffix("```").trim()
                    if (!body.startsWith('{')) return Written(answer)
                    val document = try {
                        JSONObject(body)
                    } catch (failure: JSONException) {
                        throw IOException("Incomplete writing result", failure)
                    }
                    val content = document.opt("content") as? String ?: throw IOException("Missing draft content")
                    if (content.isBlank()) throw IOException("Empty draft content")
                    val title = (document.opt("title") as? String).orEmpty().lineSequence().first().trim()
                    return Written(content.trim(), title = title)
                }
                input.feature == Feature.SUMMARY && !question -> {
                    val summary = answer.checked_summary()
                    if (parts.size == 1) return summary
                    outputs.add(summary.text)
                }
                transcribe && !safe_cleanup(part, answer) -> {
                    warning = R.string.kept_original
                    outputs.add(part)
                }
                else -> outputs.add(answer)
            }
        }
        if (request.feature == Feature.SUMMARY && outputs.size > 1) {
            val combined = outputs.joinToString("\n")
            if (combined.length <= 1200) {
                return generate(prompt_for(input.copy(source = combined), settings)).trim().checked_summary()
            } else combined
        } else if (transcribe && !settings.paragraphs) {
            outputs.fold("") { previous, next -> join_transcript(previous, next) }
        } else outputs.joinToString("\n")
    }
    val formatted = if (transcribe) format_speech(expand_snippets(original, result, settings.snippets), settings.spacing, settings.omit_period) else result
    return Written(formatted.ifBlank { original }, warning)
}

internal suspend fun compose_text(app: Voxt, request: WritingRequest, settings: Preferences,
    preview: ((String) -> Unit)? = null): Written = coroutineScope {
    if ((request.feature != Feature.TRANSCRIBE || settings.cleanup) && !app.models.can_write(settings.language_model)) {
        return@coroutineScope Written(request.source, R.string.writing_required)
    }
    val drafts = if (request.feature == Feature.SUMMARY && preview != null) Channel<String>(Channel.CONFLATED) else null
    if (drafts != null && preview != null) launch {
        for (draft in drafts) preview(draft)
    }
    val publish: ((String) -> Unit)? = drafts?.let { stream ->
        { text ->
            val draft = text.trim()
            // Token boundaries can split a UTF-8 character. Structured output is validated only when complete.
            if (draft.isNotEmpty() && draft.first() !in "[{`<" && '\uFFFD' !in draft && "<|" !in draft && !draft.contains("<think", true) &&
                !summary_object.containsMatchIn(draft) && "```" !in draft) {
                stream.trySend(draft)
            }
        }
    }
    try {
        generate_text(app, request, settings, publish)
    } finally {
        drafts?.close()
    }
}

private suspend fun generate_text(app: Voxt, request: WritingRequest, settings: Preferences, preview: ((String) -> Unit)?): Written =
    withContext(Dispatchers.Default) {
        try {
            var release_speech = settings.reduce_memory && settings.language_model != LanguageModel.SERVICE
            write_text(request, settings) { prompt ->
                if (release_speech) {
                    LocalSpeech.unload()
                    release_speech = false
                }
                when (settings.language_model) {
                    LanguageModel.SERVICE -> Services.write(settings.service(Download.LANGUAGE), prompt, preview)
                    else -> LocalLanguage.write(app, settings.language_model, prompt, preview)
                }
            }
        } catch (cancelled: CancellationException) {
            throw cancelled
        } catch (failure: Untranslated) {
            ensureActive()
            Written(request.source, R.string.untranslated)
        } catch (failure: Exception) {
            ensureActive()
            Log.w("Voxt", "Writing failed (${failure.javaClass.simpleName})")
            val reason = if (settings.language_model == LanguageModel.SERVICE) R.string.service_error else R.string.failed_writing
            val fallback = if (request.feature == Feature.TRANSCRIBE) write_text(request, settings.copy(cleanup = false)) { throw failure }.text else request.source
            Written(fallback, reason)
        } catch (failure: UnsatisfiedLinkError) {
            Log.e("Voxt", "Writing runtime unavailable", failure)
            Written(request.source, R.string.failed_writing)
        }
    }
