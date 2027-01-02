package org.sglang.voxt

import android.Manifest
import android.annotation.SuppressLint
import android.app.Application
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.Configuration
import android.os.Bundle
import android.os.SystemClock
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.core.content.edit
import androidx.core.net.toUri
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.launch
import java.util.Locale

// All locale resources ship together because language splitting is disabled.
@SuppressLint("AppBundleLocaleChanges")
internal fun Context.localized(): Context {
    val language = voxt.preferences.value.app_language
    if (language.isBlank()) return this
    return createConfigurationContext(Configuration(resources.configuration).apply { setLocale(Locale.forLanguageTag(language)) })
}

internal const val PROVIDERS_ACTION = "org.sglang.voxt.PROVIDERS"

internal data class RewriteDestination(val choice: OnlineModel, val endpoint: String)

internal data class Draft(val request: WritingRequest = WritingRequest(), val result: Entry? = null, val writer: RewriteDestination? = null) {
    fun for_writer(settings: Preferences): Draft {
        if (request.feature != Feature.REWRITE) return this
        val destination = settings.language_choice?.let { RewriteDestination(it, settings.service(ServiceKind.LANGUAGE).endpoint) }
        return if (writer == destination) this else copy(request = request.copy(conversation = emptyList()), writer = destination)
    }
}

internal class Workspace(application: Application) : AndroidViewModel(application) {
    val app = application as Voxt
    var tab by mutableStateOf(Tab.VOICE)
    var section by mutableStateOf<Section?>(null)
    private var detail_path by mutableStateOf<List<String>>(emptyList())
    var detail: String?
        get() = detail_path.lastOrNull()
        set(value) { detail_path = listOfNotNull(value) }
    var draft by mutableStateOf(Draft())
    var cleared by mutableStateOf<Draft?>(null)
    private val other_drafts = mutableMapOf<Feature, Draft>()

    fun switch_mode(feature: Feature, source: String? = null) {
        if (voice.phase != Phase.READY || draft.request.feature == feature && source == null) return
        val previous = draft
        val saved = other_drafts[feature]
        open(feature, source.orEmpty())
        if (previous.request.feature != feature && previous.request.feature != Feature.SUMMARY) {
            other_drafts[previous.request.feature] = previous
        }
        if (source == null && saved != null) draft = saved.for_writer(app.preferences.value)
    }

    fun forget_entries(ids: Set<String>, mode: Deletion) {
        draft = draft.after_deletion(ids, mode) ?: Draft()
        cleared = cleared?.after_deletion(ids, mode)
        for ((feature, saved) in other_drafts.toMap()) {
            val updated = saved.after_deletion(ids, mode)
            if (updated == null) other_drafts.remove(feature) else other_drafts[feature] = updated
        }
    }
    var voice by mutableStateOf(VoiceState())
    var permitted by mutableStateOf(false)
    var keyboard_status by mutableIntStateOf(R.string.disabled_keyboard)
    var record_on_grant = false
    var replaying_setup by mutableStateOf(false)
    var highlights by mutableStateOf<List<Highlight>>(emptyList())
    private var pending_highlights: Job? = null
    var recording_review by mutableStateOf<RecordingReview?>(null)
    var recording_shortcut by mutableStateOf(false)
    var summarizing by mutableStateOf<String?>(null)
        private set
    var summary_draft by mutableStateOf("")
        private set
    var summary_failed by mutableStateOf<String?>(null)
        private set
    private var automatic_summary: Job? = null
    val dictation = Dictation(app, { state ->
        voice = state
        val result = state.completed
        when {
            result != null -> {
                val request = WritingRequest(result.feature, result.original, result.instruction, result.target)
                draft = if (result.feature == Feature.REWRITE) {
                    val turns = draft.request.conversation + Exchange(result.instruction, result.text)
                    Draft(request.copy(conversation = turns), result, draft.writer)
                } else Draft(request, result)
            }
            state.phase == Phase.READY && state.retry_stage == null && state.transcript.isNotBlank() -> {
                val request = draft.request
                draft = draft.copy(request = if (request.feature == Feature.REWRITE) request.copy(instruction = state.transcript)
                    else request.copy(source = state.transcript), result = null)
            }
            else -> Unit
        }
    }, ::summarize_recording) { true }

    fun open_linked_entry(id: String) {
        // A recording links back to its summaries. Revisiting one closes the loop.
        detail_path = detail_path.takeWhile { it != id } + id
        tab = Tab.HISTORY
    }

    fun back_from_detail() {
        val history = app.history.entries.value
        detail_path = detail_path.dropLast(1).filter { id -> history.any { it.id == id } }
    }

    fun cancel_summary() {
        automatic_summary?.cancel()
        summarizing = null
        summary_draft = ""
    }

    private fun summarize_recording(entry: Entry) {
        val settings = app.preferences.value
        if (!settings.save_history || !entry.should_summarize(settings)) return
        cancel_summary()
        summary_failed = null
        summarizing = entry.id
        automatic_summary = viewModelScope.launch {
            try {
                val options = settings.for_session(Feature.SUMMARY)
                val started = SystemClock.elapsedRealtime()
                val request = WritingRequest(Feature.SUMMARY, entry.summary_source(), sources = listOf(entry.id))
                val answer = compose_text(request, options) { draft ->
                    if (summarizing == entry.id) summary_draft = draft
                }
                ensureActive()
                val current = app.preferences.value
                if (answer.warning != null) summary_failed = entry.id
                else if (current.save_history && current.auto_summary) {
                    val summary = Entry(feature = Feature.SUMMARY, original = request.source, text = answer.text, title = answer.title,
                        model = options.language_name(), elapsed_ms = SystemClock.elapsedRealtime() - started, duration_seconds = entry.duration_seconds,
                        summary = SummaryDetails(sources = request.sources))
                    app.history.insert(summary, expected_source = entry)
                    if (settings.connectors.isNotEmpty()) app.scope.launch {
                        app.history.auto_save_summary(summary, settings.connectors, app.preferences, app.localized().note_subject(summary))
                    }
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (failure: android.database.SQLException) {
                summary_failed = entry.id
            } finally {
                if (summarizing == entry.id) {
                    summarizing = null
                    summary_draft = ""
                }
            }
        }
    }

    fun open(feature: Feature, source: String = "") {
        if (voice.phase != Phase.READY) return
        other_drafts.remove(feature)
        recording_shortcut = false
        recording_review = null
        dictation.cancel()
        tab = Tab.VOICE
        section = null
        detail = null
        cleared = null
        draft = Draft(WritingRequest(feature, source, target = app.preferences.value.target))
    }

    fun refine() {
        val entry = draft.result ?: return
        val request = draft.request
        val turns = request.conversation.dropLast(1) + Exchange(entry.instruction, entry.text)
        draft = draft.copy(request = request.copy(source = entry.text, instruction = "", conversation = turns), result = null)
    }

    fun run(demo: Boolean = false, typed: Boolean = false, replay: Entry? = null) {
        if (voice.phase != Phase.READY) return
        recording_shortcut = false
        cleared = null
        draft = draft.for_writer(app.preferences.value)
        val request = if (replay?.unfinished == true) WritingRequest(replay.feature, replay.original, target = replay.target)
            else draft.request.copy(target = app.preferences.value.target)
        dictation.start(demo = demo, request = request, typed = typed, replay = replay?.let { app.history.audio(it.audio) }, previous = replay)
    }

    fun retry(entry: Entry) {
        if (voice.phase != Phase.READY) return
        open(if (entry.unfinished) entry.feature else Feature.TRANSCRIBE, if (entry.unfinished) entry.original else "")
        run(replay = entry)
    }

    fun summarize(entries: List<Entry>) {
        if (voice.phase != Phase.READY) return
        val request = entries.summary_request(app.history.entries.value)
        open(Feature.SUMMARY)
        draft = Draft(request)
        run(typed = true)
    }

    suspend fun update_entry(entry: Entry) {
        if (app.history.entries.value.any { it.id == entry.id }) app.history.edit(entry)
        replace_draft(entry)
    }

    fun replace_draft(entry: Entry) {
        if (draft.result?.id == entry.id) draft = draft.copy(result = entry)
        if (cleared?.result?.id == entry.id) cleared = cleared?.copy(result = entry)
        other_drafts.replaceAll { _, saved -> if (saved.result?.id == entry.id) saved.copy(result = entry) else saved }
    }

    fun handle(intent: Intent) {
        pending_highlights?.cancel()
        highlights = emptyList()
        if (voice.phase != Phase.READY) return
        when (intent.action) {
            Intent.ACTION_MAIN -> if (app.preferences.value.show_features && app.preferences.value.onboarded) {
                pending_highlights = viewModelScope.launch {
                    app.history_ready.first { it }
                    if (voice.phase == Phase.READY && tab == Tab.VOICE && draft == Draft() && !replaying_setup && recording_review == null) {
                        highlights = pending_features(app.preferences.value, app.history.entries.value)
                    }
                }
            }
            Intent.ACTION_SEND -> intent.getCharSequenceExtra(Intent.EXTRA_TEXT)?.let { open(Feature.REWRITE, it.toString()) }
            RECORD_ACTION -> {
                open(Feature.TRANSCRIBE)
                recording_shortcut = true
            }
            "org.sglang.voxt.TODAY", "org.sglang.voxt.ASK" -> {
                tab = Tab.HISTORY
                detail = null
                recording_review = if (intent.action == "org.sglang.voxt.TODAY") RecordingReview.TODAY else RecordingReview.RECENT
            }
            "org.sglang.voxt.TRANSLATE" -> open(Feature.TRANSLATE)
            "org.sglang.voxt.REWRITE" -> open(Feature.REWRITE)
            "org.sglang.voxt.HISTORY" -> { tab = Tab.HISTORY; detail = null }
            PROVIDERS_ACTION -> { tab = Tab.SETTINGS; section = Section.PROVIDERS }
            "org.sglang.voxt.KEYBOARD" -> { tab = Tab.SETTINGS; section = Section.KEYBOARD }
        }
    }

    override fun onCleared() = dictation.cancel(keep = true)
}

class VoxtActivity : ComponentActivity() {
    private val workspace by viewModels<Workspace>()
    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        workspace.permitted = granted
        if (workspace.record_on_grant && granted && !isFinishing && !isDestroyed) workspace.run()
        workspace.record_on_grant = false
    }

    override fun attachBaseContext(newBase: Context) = super.attachBaseContext(newBase.localized())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge()
        if (savedInstanceState == null) workspace.handle(intent)
        setContent { VoxtTheme { MainPage(workspace, ::request_access) } }
    }

    override fun onNewIntent(intent: Intent) {
        super.onNewIntent(intent)
        workspace.handle(intent)
    }

    private fun request_access(record: Boolean) {
        val asked = getPreferences(MODE_PRIVATE).getBoolean("asked_for_microphone", false)
        when {
            workspace.permitted -> if (record) workspace.run()
            asked && !shouldShowRequestPermissionRationale(Manifest.permission.RECORD_AUDIO) ->
                startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, "package:$packageName".toUri()))
            else -> {
                getPreferences(MODE_PRIVATE).edit { putBoolean("asked_for_microphone", true) }
                workspace.record_on_grant = record
                permission.launch(Manifest.permission.RECORD_AUDIO)
            }
        }
    }

    override fun onResume() {
        super.onResume()
        workspace.permitted = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
        val enabled = getSystemService(InputMethodManager::class.java).enabledInputMethodList.firstOrNull { it.packageName == packageName }
        val active = Settings.Secure.getString(contentResolver, Settings.Secure.DEFAULT_INPUT_METHOD)
        workspace.keyboard_status = when {
            enabled == null -> R.string.disabled_keyboard
            active == enabled.id -> R.string.active_keyboard
            else -> R.string.enabled_keyboard
        }
    }

    override fun onStop() {
        if (!isChangingConfigurations && workspace.app.background_take.value?.recording !== workspace.dictation) {
            workspace.dictation.interrupt(R.string.paused_background)
        }
        super.onStop()
    }
}
