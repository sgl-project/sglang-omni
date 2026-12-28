package org.sglang.voxt

import android.os.SystemClock
import android.util.Log
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch

internal enum class Reprocess(val title: Int, val hint: Int) {
    AUDIO(R.string.retranscribe, R.string.reprocess_audio_hint), TEXT(R.string.reprocess, R.string.reprocess_text_hint);

    fun accepts(entry: Entry): Boolean = entry.feature != Feature.SUMMARY && when (this) {
        AUDIO -> entry.audio.isNotBlank()
        TEXT -> !entry.unfinished && (entry.original.isNotBlank() || entry.instruction.isNotBlank() || entry.text.isNotBlank())
    }
}

internal fun Entry.writing_request(speech: String? = null): WritingRequest {
    require(feature != Feature.SUMMARY)
    val source = if (feature == Feature.REWRITE) original else speech ?: original.ifBlank { text }
    val instruction = if (feature == Feature.REWRITE && speech != null) speech else instruction
    return WritingRequest(feature, source, instruction, target, spoken_input = speech != null || spoken_input)
}

internal suspend fun Voxt.reprocess(entry: Entry, mode: Reprocess, options: Preferences): Entry {
    require(mode.accepts(entry))
    val start = SystemClock.elapsedRealtime()
    var meeting = if (mode == Reprocess.AUDIO) Meeting() else entry.meeting
    val speech = if (mode == Reprocess.AUDIO) {
        val recognition = if (entry.feature == Feature.REWRITE) options.copy(other_languages = emptyList()) else options
        val identify = entry.feature == Feature.TRANSCRIBE
        transcribe_audio(this, saved_wave(history.audio(entry.audio)), recognition,
            if (identify) { result -> meeting = result } else null) {}.also { check(it.isNotBlank()) }
    } else null
    val request = entry.writing_request(speech)
    val result = if (mode == Reprocess.AUDIO && meeting.multiple) Written(request.source) else compose_text(this, request, options)
    check(result.warning == null && result.text.isNotBlank())
    currentCoroutineContext().ensureActive()
    val model = listOfNotNull(options.speech_name().takeIf { speech != null },
        options.language_name().takeIf { !(mode == Reprocess.AUDIO && meeting.multiple) &&
            (options.cleanup || entry.feature != Feature.TRANSCRIBE) }).joinToString(" → ")
    val updated = entry.copy(original = request.source, instruction = request.instruction, text = result.text, title = result.title, spoken_input = request.spoken_input,
        elapsed_ms = SystemClock.elapsedRealtime() - start, model = model, status = TakeStatus.COMPLETE, meeting = meeting)
    history.edit(updated, expected = entry)
    return updated
}

@Composable
internal fun ReprocessDialog(workspace: Workspace, entries: List<Entry>, mode: Reprocess, dismiss: () -> Unit) {
    val app = workspace.app
    val scope = rememberCoroutineScope()
    val initial by app.models.initial.progress.collectAsState()
    val speech_pack by app.models[Download.SPEECH].progress.collectAsState()
    val language_pack by app.models[Download.LANGUAGE].progress.collectAsState()
    val selected = remember { entries.filter(mode::accepts) }
    val defaults by app.preferences.collectAsState()
    val settings = remember { defaults.for_session(Feature.TRANSCRIBE) }
    var options by remember { mutableStateOf(settings) }
    var running by remember { mutableStateOf(false) }
    var completed by remember { mutableStateOf(false) }
    var position by remember { mutableIntStateOf(0) }
    var succeeded by remember { mutableIntStateOf(0) }
    var failed by remember { mutableIntStateOf(0) }
    var stopping by remember { mutableStateOf(false) }
    val speech = mode == Reprocess.AUDIO
    val writing = selected.any { it.feature != Feature.TRANSCRIBE } || options.cleanup
    val needs_speech = speech && options.speech_model == SpeechModel.SYSTEM
    val needs_writer = writing && !app.models.can_write(options.language_model)
    fun process() {
        running = true
        scope.launch {
            try {
                for (entry in selected) {
                    if (stopping) break
                    position++
                    try {
                        val updated = app.reprocess(entry, mode, options)
                        workspace.replace_draft(updated)
                        succeeded++
                    } catch (cancelled: CancellationException) {
                        throw cancelled
                    } catch (failure: Exception) {
                        Log.w("Voxt", "History processing failed (${failure.javaClass.simpleName})")
                        failed++
                    }
                }
                completed = true
            } finally {
                running = false
            }
        }
    }
    AlertDialog(onDismissRequest = { if (!running) dismiss() }, modifier = Modifier.expose_test_tags(),
        title = { Text(stringResource(mode.title)) }, text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                when {
                    completed -> Text(stringResource(R.string.reprocess_result, succeeded, entries.size - succeeded - failed, failed),
                        Modifier.testTag("history.batch.result"))
                    running -> Text(stringResource(R.string.reprocess_progress, position, selected.size), Modifier.testTag("history.batch.running"))
                    else -> {
                        Text(stringResource(mode.hint))
                        Caption(stringResource(R.string.reprocess_selection, selected.size, entries.size))
                        if (speech) {
                            Caption(stringResource(R.string.speech_models))
                            if (needs_speech) Caption(stringResource(R.string.recording_model_required))
                            for (model in SpeechModel.entries) {
                                if (!model.local || model == SpeechModel.SMALL && !initial.installed) continue
                                if (model == SpeechModel.LARGE && !speech_pack.installed) continue
                                val choice = options.copy(speech_model = model)
                                Line(choice.speech_name(), Modifier.testTag("reprocess.speech.${model.name.lowercase()}"),
                                    selected = options.speech_model == model) { options = choice }
                            }
                            show_online_models(settings, Download.SPEECH, options.speech_choice.takeIf { options.speech_model == SpeechModel.SERVICE },
                                "reprocess.speech.service") { options = options.copy(speech_model = SpeechModel.SERVICE, speech_choice = it) }
                        }
                        Caption(stringResource(R.string.language_models))
                        if (needs_writer) Caption(stringResource(R.string.writing_required))
                        if (selected.all { it.feature == Feature.TRANSCRIBE }) {
                            Line(stringResource(R.string.raw_mode), Modifier.testTag("reprocess.language.off"), selected = !options.cleanup) {
                                options = options.copy(cleanup = false)
                            }
                        }
                        for (model in LanguageModel.entries) {
                            if (model == LanguageModel.SMALL && !initial.installed) continue
                            if (model == LanguageModel.LARGE && !language_pack.installed) continue
                            if (model == LanguageModel.SERVICE) continue
                            val choice = options.copy(language_model = model, cleanup = true)
                            Line(choice.language_name(), Modifier.testTag("reprocess.language.${model.name.lowercase()}"),
                                selected = writing && model == options.language_model) { options = choice }
                        }
                        show_online_models(settings, Download.LANGUAGE, options.language_choice.takeIf { writing && options.language_model == LanguageModel.SERVICE },
                            "reprocess.language.service") { options = options.copy(language_model = LanguageModel.SERVICE, language_choice = it, cleanup = true) }
                        if (speech && options.speech_model == SpeechModel.SERVICE) Caption(stringResource(R.string.reprocess_service_audio, options.service(Download.SPEECH).endpoint))
                        if (writing && options.language_model == LanguageModel.SERVICE) Caption(stringResource(R.string.reprocess_service_text, options.service(Download.LANGUAGE).endpoint))
                    }
                }
            }
        }, confirmButton = {
            when {
                completed -> TextButton(dismiss, Modifier.testTag("dialog.close")) { Text(stringResource(R.string.done)) }
                running -> TextButton({ stopping = true }, Modifier.testTag("history.batch.cancel"), enabled = !stopping) { Text(stringResource(R.string.reprocess_stop)) }
                else -> TextButton(::process, Modifier.testTag("reprocess.confirm"), enabled = selected.isNotEmpty() && !needs_speech && !needs_writer) { Text(stringResource(R.string.confirm)) }
            }
        }, dismissButton = {
            if (!running && !completed) TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) }
        })
}
