package org.sglang.voxt

import android.content.Context
import android.os.SystemClock
import android.util.Log
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.async
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.onEach
import kotlinx.coroutines.launch
import kotlinx.coroutines.selects.select
import kotlinx.coroutines.withContext
import java.io.File
import java.util.Locale
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs

internal enum class Phase { READY, LISTENING, PAUSED, FINISHING, DEMO, WRITING }
internal enum class RetryStage { SPEECH, CLEANUP, WRITING }
private const val DISCARD_TIMEOUT_MILLISECONDS = 3500L
private const val MINIMUM_TAKE_SAMPLES = SAMPLE_RATE_HZ * 3 / 10
private class CancelledTake : CancellationException()

internal data class VoiceState(
    val phase: Phase = Phase.READY,
    val status: Int = R.string.ready,
    val transcript: String = "",
    val summary_draft: String = "",
    val elapsed_seconds: Long = 0,
    val microphones: Microphones = Microphones(),
    val speaker_preview: Meeting? = null,
    val peak: Int = 0,
    val levels: List<Float> = emptyList(),
    val wait_milliseconds: Long = 0,
    val completed: Entry? = null,
    val retry: Entry? = null,
    val can_use_raw: Boolean = false,
    val retry_stage: RetryStage? = null,
    val notes: String = "",
    val bookmarks: Int = 0,
    val confirming_discard: Boolean = false,
) {
    val recording: Boolean get() = phase == Phase.LISTENING || phase == Phase.PAUSED

    fun recording_label(context: Context): String {
        val format = when (status) {
            R.string.paused_background -> R.string.paused_background
            R.string.paused_microphone -> R.string.paused_microphone
            R.string.paused -> R.string.paused
            else -> R.string.listening
        }
        return context.getString(format, elapsed_seconds / 60, elapsed_seconds % 60)
    }
}

internal fun Preferences.speech_name(): String = speech_choice?.model.orEmpty()
internal fun Preferences.language_name(): String = language_choice?.model.orEmpty()

internal class Dictation(
    context: Context,
    private val render: (VoiceState) -> Unit,
    private val on_recording_saved: (Entry) -> Unit = {},
    private val deliver: (String) -> Boolean,
) {
    private val app = context.voxt
    private val scope = CoroutineScope(SupervisorJob() + Dispatchers.Main.immediate)
    private var recording: Job? = null
    private var routes: MicrophoneRoutes? = null
    private var use_raw: CompletableDeferred<Unit>? = null
    private var recovery: CompletableDeferred<Boolean>? = null
    private var discard_timer: Job? = null
    private var action = AtomicReference(Phase.READY)
    private var stopped_at_milliseconds = 0L
    private var notes = StringBuilder()
    var state = VoiceState()
        private set(value) {
            val changed = field.phase != value.phase || field.confirming_discard != value.confirming_discard
            field = value
            if (changed) {
                val current = app.background_take.value
                if (current?.recording === this) {
                    app.background_take.value = if (value.phase == Phase.READY) null else current.copy(
                        phase = value.phase, confirming_discard = value.confirming_discard)
                }
            }
            render(value)
        }

    fun start(
        demo: Boolean = false,
        request: WritingRequest = WritingRequest(),
        keyboard_mode: (() -> Feature)? = null,
        private_input: Boolean = false,
        typed: Boolean = false,
        replay: File? = null,
        previous: Entry? = null,
    ) {
        check(state.phase == Phase.READY)
        if (recovery != null) cancel()
        discard_timer?.cancel()
        val keyboard = keyboard_mode != null
        val settings = app.preferences.value.for_session(request.feature, keyboard)
        if (!typed && settings.speech_choice == null) {
            state = VoiceState(status = R.string.recording_model_required)
            return
        }
        if (request.feature != Feature.TRANSCRIBE && settings.language_choice == null) {
            state = VoiceState(status = R.string.writing_required)
            return
        }
        val diagnostics = app.diagnostics.takeIf { !keyboard && !private_input && settings.diagnostics }
        val keep_history = !demo && settings.save_history && (!keyboard || settings.keyboard_history && !private_input)
        val keep_audio = keep_history && settings.save_audio && !typed && replay == null
        val capture = AtomicReference(Phase.LISTENING)
        val take_notes = StringBuilder(previous?.notes.orEmpty())
        notes = take_notes
        action = capture
        stopped_at_milliseconds = SystemClock.elapsedRealtime()
        state = when {
            typed -> VoiceState(Phase.WRITING, R.string.processing)
            replay != null -> VoiceState(Phase.FINISHING, R.string.finishing)
            demo -> VoiceState(Phase.DEMO, R.string.trying_demo)
            else -> VoiceState(Phase.LISTENING, R.string.listening)
        }
        if (!keyboard && state.recording && settings.background_recording) app.start_background_recording(this)
        recording = scope.launch {
            var temporary: File? = null
            var samples = 0L
            var meeting = Meeting()
            var unfinished: TakeStatus? = null
            var outcome = ProcessingOutcome.FAILED
            var characters = 0
            var recognized_text = ""
            var saved_take = previous?.takeIf { it.unfinished }

            fun unfinished_entry(status: TakeStatus): Entry? {
                val file = temporary ?: return null
                val current = app.preferences.value
                if (!current.save_history || !current.save_audio || keyboard && !current.keyboard_history ||
                    file.length() < 44 + MINIMUM_TAKE_SAMPLES * 2) return null
                return Entry(feature = keyboard_mode?.invoke() ?: request.feature, original = request.source, text = "", status = status,
                    target = request.target, duration_seconds = samples / SAMPLE_RATE_HZ, notes = take_notes.toString(), spoken_input = true)
            }

            suspend fun preserve_failed_take() {
                val entry = unfinished_entry(TakeStatus.FAILED) ?: return
                val file = temporary
                temporary = null
                save(entry, file, capture).join()
                saved_take = app.history.entries.value.firstOrNull { it.id == entry.id }
            }

            try {
                val speech = if (typed) "" else {
                    val source = when {
                        demo -> demo_audio(app)
                        replay != null -> saved_wave(replay)
                        else -> microphone(app, capture, MicrophoneRoutes(app) { inputs ->
                            if (action === capture && state.recording) state = state.copy(microphones = inputs)
                        }.also { routes = it }) {
                            if (action === capture) interrupt(R.string.paused_microphone)
                        }
                    }.onEach { block ->
                        samples += block.size
                        val peak = block.maxOf { abs(it.toInt()) }
                        if (!demo && replay == null) withContext(Dispatchers.Main.immediate) {
                            if (action === capture && state.phase == Phase.LISTENING) {
                                state = state.copy(elapsed_seconds = samples / SAMPLE_RATE_HZ, peak = peak,
                                    levels = state.levels.takeLast(23) + (peak / 32768f))
                            }
                        }
                    }
                    val file = if (keep_audio) File.createTempFile("voxt-take-", ".wav", app.cacheDir) else null
                    temporary = file
                    val blocks = if (file != null) source.save_wave(file) else source
                    val recognition = when {
                        demo -> settings.copy(main_language = "", other_languages = emptyList(), speech_context = "", vocabulary = false)
                        request.feature == Feature.REWRITE -> settings.copy(other_languages = emptyList())
                        else -> settings
                    }
                    val identify = !keyboard && !demo && request.feature == Feature.TRANSCRIBE
                    val meeting_result: ((Meeting) -> Unit)? = if (!identify) null else { result ->
                        meeting = result
                        if (action === capture && state.recording && settings.live_preview) state = state.copy(speaker_preview = result.takeIf { it.multiple })
                    }
                    val live = !demo && replay == null && settings.live_preview
                    val stop = if (demo || replay != null) null else ({ if (state.recording) finish() })
                    transcribe_audio(blocks, recognition, meeting_result, live, stop_capture = stop, retry = { failure ->
                        preserve_failed_take()
                        val retry = await_retry(RetryStage.SPEECH, failure.service_notice(), recognized_text, settings, request.feature, keyboard, saved_take)
                        state = VoiceState(Phase.FINISHING, R.string.finishing, recognized_text.takeLast(600))
                        requireNotNull(retry).service(ServiceKind.SPEECH)
                    }) { prefix ->
                        recognized_text = prefix
                        if (action === capture && (live || !state.recording)) state = state.copy(transcript = prefix.takeLast(if (keyboard) 600 else 240))
                    }
                }
                ensureActive()
                if (!typed && speech.isBlank()) {
                    outcome = ProcessingOutcome.SILENCE
                    state = VoiceState(status = R.string.no_speech)
                    return@launch
                }
                val input = when {
                    typed -> request
                    keyboard_mode != null -> request.copy(feature = keyboard_mode(), source = speech, spoken_input = true)
                    request.feature == Feature.REWRITE -> request.copy(instruction = speech, spoken_input = true)
                    else -> request.copy(source = speech, spoken_input = true)
                }
                val status = when (input.feature) {
                    Feature.TRANSCRIBE -> R.string.cleaning
                    Feature.TRANSLATE -> R.string.translating
                    Feature.REWRITE -> R.string.rewriting
                    Feature.SUMMARY -> R.string.summarizing
                }
                if (settings.cleanup || input.feature != Feature.TRANSCRIBE) {
                    state = state.copy(phase = Phase.WRITING, status = status, transcript = speech.takeLast(if (keyboard) 600 else 240))
                }
                var result = when {
                    meeting.multiple -> Written(input.source)
                    input.feature == Feature.TRANSCRIBE && settings.cleaning -> interruptible_cleanup(input, settings)
                    else -> compose_text(input, settings) { draft ->
                        if (action === capture && state.phase == Phase.WRITING) state = state.copy(summary_draft = draft)
                    }
                }
                ensureActive()
                while (!typed && result.warning != null && (keyboard || result.warning != R.string.kept_original)) {
                    val stage = if (input.feature == Feature.TRANSCRIBE) RetryStage.CLEANUP else RetryStage.WRITING
                    preserve_failed_take()
                    val next = await_retry(stage, requireNotNull(result.warning), speech, settings, input.feature, keyboard, saved_take)
                    if (next == null) {
                        result = Written(speech)
                        outcome = ProcessingOutcome.FALLBACK
                        break
                    }
                    state = VoiceState(Phase.WRITING, status, speech.takeLast(if (keyboard) 600 else 240))
                    result = if (stage == RetryStage.CLEANUP) interruptible_cleanup(input, next) else compose_text(input, next)
                    ensureActive()
                }
                val warning = result.warning
                if (warning != null && warning != R.string.kept_original && input.feature != Feature.TRANSCRIBE) {
                    unfinished = TakeStatus.FAILED
                    state = VoiceState(status = warning, transcript = speech)
                    return@launch
                }
                val elapsed = SystemClock.elapsedRealtime() - stopped_at_milliseconds
                val used_language = !meeting.multiple && (settings.cleanup || input.feature != Feature.TRANSCRIBE)
                val model = listOfNotNull(settings.speech_name().takeUnless { typed }, settings.language_name().takeIf { used_language }).joinToString(" → ")
                val retry = saved_take
                val recognized = Entry(feature = input.feature, original = input.summary_transcript ?: input.source, text = result.text, notes = take_notes.toString(),
                    instruction = input.instruction, target = input.target, model = model, title = result.title, spoken_input = input.spoken_input,
                    duration_seconds = if (input.feature == Feature.SUMMARY) input.recording_seconds else samples / SAMPLE_RATE_HZ,
                    elapsed_ms = elapsed, meeting = meeting,
                    summary = SummaryDetails(sources = input.sources, template = input.template))
                val entry = if (retry != null && keep_history) recognized.copy(id = retry.id, audio = retry.audio) else recognized
                if (!deliver(entry.text)) {
                    state = VoiceState(status = R.string.editor_changed)
                    return@launch
                }
                val completed = warning ?: if (demo) R.string.demo_done else R.string.finished
                if (outcome != ProcessingOutcome.FALLBACK) outcome = if (warning == null) ProcessingOutcome.COMPLETED else ProcessingOutcome.FALLBACK
                characters = entry.text.codePointCount(0, entry.text.length)
                state = VoiceState(status = completed, completed = if (keyboard) null else entry, wait_milliseconds = elapsed)
                val current = app.preferences.value
                if (keep_history && current.save_history && (!keyboard || current.keyboard_history)) {
                    if (!current.save_audio) {
                        temporary?.delete()
                        temporary = null
                    }
                    save(entry, temporary, capture, if (input.feature == Feature.SUMMARY) settings.connectors else emptyList())
                    temporary = null
                }
            } catch (cancelled: CancellationException) {
                outcome = ProcessingOutcome.CANCELLED
                if (cancelled is CancelledTake) unfinished = TakeStatus.CANCELLED
                throw cancelled
            } catch (failure: Exception) {
                ensureActive()
                unfinished = TakeStatus.FAILED
                Log.e("Voxt", "Dictation failed (${failure.javaClass.simpleName})")
                state = VoiceState(transcript = recognized_text, status = when {
                    failure is SecurityException -> R.string.need_permission
                    failure is IllegalStateException -> R.string.audio_error
                    failure is java.io.FileNotFoundException -> R.string.sample_error
                    else -> failure.service_notice()
                })
            } finally {
                if (action === capture) routes = null
                val current = app.preferences.value
                if (diagnostics != null && current.diagnostics && action === capture) {
                    diagnostics.record(request.feature, outcome, SystemClock.elapsedRealtime() - stopped_at_milliseconds, characters)
                }
                val entry = unfinished?.let(::unfinished_entry)
                if (entry == null) temporary?.delete() else save(entry, temporary, capture)
            }
        }
    }

    private suspend fun interruptible_cleanup(input: WritingRequest, settings: Preferences): Written = coroutineScope {
        val skip = CompletableDeferred<Unit>()
        use_raw = skip
        state = state.copy(can_use_raw = true)
        try {
            val writing = async { compose_text(input, settings) }
            select {
                skip.onAwait {
                    writing.cancel()
                    Written(format_speech(input.source, settings.spacing, settings.omit_period).ifBlank { input.source })
                }
                writing.onAwait { it }
            }
        } finally {
            if (use_raw === skip) use_raw = null
        }
    }

    // Keep the failed request in this session. Retry can pick up a corrected key, never a new destination.
    private suspend fun await_retry(stage: RetryStage, notice: Int, text: String, original: Preferences, feature: Feature,
        keyboard: Boolean, saved_take: Entry?): Preferences? {
        val speech = stage == RetryStage.SPEECH
        val kind = if (speech) ServiceKind.SPEECH else ServiceKind.LANGUAGE
        val choice = if (speech) original.speech_choice else original.language_choice
        var status = notice
        while (true) {
            val decision = CompletableDeferred<Boolean>()
            recovery = decision
            state = VoiceState(status = status, transcript = text, retry_stage = stage, retry = saved_take)
            try {
                if (!decision.await()) return null
            } finally {
                if (recovery === decision) recovery = null
            }
            stopped_at_milliseconds = SystemClock.elapsedRealtime()
            val current = app.preferences.value.for_session(feature, keyboard)
            val selected = if (speech) current.speech_choice else current.language_choice
            if (selected != null && selected == choice && current.service(kind).endpoint == original.service(kind).endpoint &&
                (stage != RetryStage.CLEANUP || current.cleaning)) return current
            status = if (speech) R.string.recording_model_required else R.string.writing_required
        }
    }

    fun retry_request() {
        recovery?.complete(true)
    }

    fun use_raw_now() {
        if (state.retry_stage == RetryStage.CLEANUP) recovery?.complete(false) else use_raw?.complete(Unit)
    }

    private fun save(entry: Entry, file: File?, capture: AtomicReference<Phase>, approved: List<Connector> = emptyList()): Job =
        app.scope.launch {
            try {
                app.history.insert(entry, file)
                if (approved.isNotEmpty()) app.history.auto_save_summary(entry, approved, app.preferences, app.localized().note_subject(entry))
                if (action === capture && state.completed?.id == entry.id && entry.feature == Feature.TRANSCRIBE) {
                    app.history.entries.value.firstOrNull { it.id == entry.id }?.let(on_recording_saved)
                }
                if (entry.unfinished && action === capture && state.phase == Phase.READY) {
                    val saved = app.history.entries.value.firstOrNull { it.id == entry.id }
                    state = state.copy(status = if (entry.status == TakeStatus.CANCELLED) R.string.recovered_take else state.status, retry = saved)
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: Exception) {
                Log.w("Voxt", "Saving failed (${failure.javaClass.simpleName})")
                if (action === capture) state = state.copy(status = R.string.history_error)
            } finally {
                file?.delete()
            }
        }

    fun add_note(text: String, bookmark: Boolean = false) {
        if (!state.recording || text.isBlank()) return
        val seconds = state.elapsed_seconds
        if (notes.isNotEmpty()) notes.append('\n')
        notes.append(String.format(Locale.ROOT, "%02d:%02d  %s", seconds / 60, seconds % 60, text.trim()))
        state = state.copy(notes = notes.toString(), bookmarks = state.bookmarks + if (bookmark) 1 else 0)
    }

    fun choose_microphone(id: Int?) {
        if (state.recording) routes?.select(id)
    }

    fun interrupt(reason: Int) {
        if (state.phase != Phase.LISTENING) return
        action.set(Phase.PAUSED)
        state = state.copy(phase = Phase.PAUSED, status = reason, peak = 0, confirming_discard = false)
    }

    fun pause_or_resume() {
        check(state.recording)
        if (state.phase == Phase.LISTENING) interrupt(R.string.paused)
        else {
            action.set(Phase.LISTENING)
            state = state.copy(phase = Phase.LISTENING, status = R.string.listening, confirming_discard = false)
        }
    }

    fun finish() {
        check(state.recording)
        discard_timer?.cancel()
        stopped_at_milliseconds = SystemClock.elapsedRealtime()
        state = state.copy(phase = Phase.FINISHING, status = R.string.finishing, peak = 0, microphones = Microphones(), speaker_preview = null, confirming_discard = false)
        action.set(Phase.FINISHING)
    }

    fun request_cancel() {
        if (state.recording && !state.confirming_discard) {
            state = state.copy(confirming_discard = true)
            discard_timer = scope.launch {
                delay(DISCARD_TIMEOUT_MILLISECONDS)
                if (state.confirming_discard) state = state.copy(confirming_discard = false)
            }
        } else cancel(keep = true)
    }

    fun cancel(keep: Boolean = false) {
        routes = null
        use_raw = null
        recovery = null
        discard_timer?.cancel()
        action.set(Phase.FINISHING)
        if (!keep) action = AtomicReference(Phase.READY)
        recording?.cancel(if (keep) CancelledTake() else null)
        recording = null
        state = VoiceState()
    }
}
