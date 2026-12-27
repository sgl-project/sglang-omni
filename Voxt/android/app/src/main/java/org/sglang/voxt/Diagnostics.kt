package org.sglang.voxt

import android.os.SystemClock
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilterChip
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableLongStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.launch
import org.json.JSONArray
import org.json.JSONObject
import java.io.InputStream
import java.io.OutputStream
import java.time.Instant
import java.time.ZoneId
import java.time.temporal.ChronoUnit
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

private const val VERSION_TAPS = 5
private const val TAP_INTERVAL_MILLISECONDS = 3000L
private const val RECENT_RUNS = 50

internal enum class ProcessingOutcome { COMPLETED, FALLBACK, FAILED, CANCELLED, SILENCE }

internal data class DiagnosticEvent(
    val feature: Feature,
    val outcome: ProcessingOutcome,
    val elapsed_milliseconds: Long,
    val characters: Int,
    val recorded: Instant = Instant.now(),
) {
    val message: String get() = "${feature.name} ${outcome.name} ${elapsed_milliseconds}ms chars=$characters"
}

internal enum class LogRange(val minutes: Long = 0) {
    FIVE_MINUTES(5), HALF_HOUR(30), TWO_HOURS(120), TODAY, ALL;

    fun select(events: List<DiagnosticEvent>, now: Instant, zone: ZoneId): List<DiagnosticEvent> {
        val since = when (this) {
            ALL -> Instant.MIN
            TODAY -> now.atZone(zone).toLocalDate().atStartOfDay(zone).toInstant()
            else -> now.minus(minutes, ChronoUnit.MINUTES)
        }
        return events.filter { it.recorded in since..now }
    }
}

internal class DiagnosticReport(private val events: List<DiagnosticEvent>) {
    val text = "Voxt ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})\n" + events.joinToString("\n") { it.message }

    fun write(output: OutputStream) {
        val records = JSONArray()
        for (event in events) {
            records.put(JSONObject().put("feature", event.feature.name).put("outcome", event.outcome.name)
                .put("elapsed_ms", event.elapsed_milliseconds).put("characters", event.characters))
        }
        ZipOutputStream(output).use { archive ->
            for ((name, contents) in listOf("log.txt" to text, "events.json" to records.toString(2))) {
                archive.putNextEntry(ZipEntry(name))
                archive.write(contents.toByteArray())
                archive.closeEntry()
            }
        }
    }
}

internal class RecordingSample(private val entry: Entry, private val text: Boolean, private val audio: Boolean) {
    init {
        require(entry.feature != Feature.SUMMARY && (entry.spoken_input || entry.audio.isNotBlank()))
        require(!audio || entry.audio.isNotBlank())
        require(!text || !entry.unfinished)
    }

    val report = "Voxt ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})\n" +
        "${entry.feature.name} ${entry.status.name} · ${entry.duration_seconds}s · ${entry.elapsed_ms}ms"

    fun write(output: OutputStream, recording: (String) -> InputStream) {
        val sample = JSONObject().put("source", "history").put("feature", entry.feature.name.lowercase())
            .put("status", entry.status.name).put("durationSeconds", entry.duration_seconds)
            .put("timing", JSONObject().put("totalStopMs", entry.elapsed_ms))
        if (text) {
            // For a rewrite, original is selected text from another app, not what the microphone heard.
            if (entry.feature != Feature.REWRITE) sample.put("rawASR", entry.original)
            sample.put("cleanedOutput", entry.text)
        }
        val track = "audio/raw.wav"
        if (audio) sample.put("audioFile", track)
        val document = JSONObject().put("appVersion", BuildConfig.VERSION_NAME).put("samples", JSONArray().put(sample))
        ZipOutputStream(output).use { archive ->
            archive.putNextEntry(ZipEntry("report.txt"))
            archive.write(report.toByteArray())
            archive.putNextEntry(ZipEntry("eval_samples.json"))
            archive.write(document.toString(2).toByteArray())
            if (audio) {
                archive.putNextEntry(ZipEntry(track))
                recording(entry.audio).use { it.copyTo(archive) }
            }
        }
    }
}

@Composable
internal fun RecordingDiagnostics(entry: Entry) {
    val context = LocalContext.current
    val history = context.voxt.history
    val scope = rememberCoroutineScope()
    var choosing by remember(entry) { mutableStateOf(false) }
    var writing by remember { mutableStateOf(false) }
    val title = stringResource(R.string.recording_sample) + " (.zip)"
    Group {
        Line(title, Modifier.testTag("history.detail.shareDebug")) { if (!writing) choosing = true }
    }
    if (!choosing) return
    var text by remember { mutableStateOf(false) }
    var audio by remember { mutableStateOf(false) }
    val sample = RecordingSample(entry, text, audio)
    AlertDialog(onDismissRequest = { choosing = false }, modifier = Modifier.expose_test_tags(), title = { Text(title) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Caption(sample.report, Modifier.testTag("debugSample.report"))
                if (!entry.unfinished) {
                    Toggle("debugSample.text", if (entry.feature == Feature.REWRITE) R.string.sample_result else R.string.sample_text, text) { text = it }
                }
                if (entry.audio.isNotBlank()) Toggle("debugSample.audio", R.string.recording, audio) { audio = it }
                Caption(stringResource(R.string.sample_hint))
            }
        }, confirmButton = {
            TextButton({
                choosing = false
                writing = true
                scope.launch {
                    try {
                        context.share_file("zip", "application/zip", entry) { output ->
                            sample.write(output) { history.audio(it).inputStream() }
                        }
                    } finally {
                        writing = false
                    }
                }
            }, Modifier.testTag("debugSample.share"), enabled = !writing) { Text(stringResource(R.string.share)) }
        }, dismissButton = {
            TextButton({ choosing = false }, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) }
        })
}

internal class Diagnostics {
    val rows = MutableStateFlow<List<DiagnosticEvent>>(emptyList())

    fun record(feature: Feature, outcome: ProcessingOutcome, elapsed_milliseconds: Long, characters: Int) {
        val row = DiagnosticEvent(feature, outcome, elapsed_milliseconds, characters)
        rows.update { listOf(row) + it.take(RECENT_RUNS - 1) }
    }

    fun clear() {
        rows.value = emptyList()
    }
}

@Composable
internal fun VersionRow(workspace: Workspace, settings: Preferences) {
    val context = LocalContext.current
    var taps by remember { mutableIntStateOf(0) }
    var last_tap_milliseconds by remember { mutableLongStateOf(0L) }
    val version = "Voxt ${BuildConfig.VERSION_NAME} (${BuildConfig.VERSION_CODE})"
    Group {
        Line(stringResource(R.string.version), Modifier.testTag("settings.version"), value = version) {
            val now = SystemClock.elapsedRealtime()
            taps = if (now - last_tap_milliseconds > TAP_INTERVAL_MILLISECONDS) 1 else taps + 1
            last_tap_milliseconds = now
            if (!settings.developer && taps >= VERSION_TAPS) {
                workspace.app.save(settings.copy(developer = true))
                taps = 0
            } else context.copy_text(version)
        }
        if (settings.developer) {
            Divider()
            Line(stringResource(R.string.developer_options), Modifier.testTag(Section.DEVELOPER.tag)) { workspace.section = Section.DEVELOPER }
            Divider()
            Line(stringResource(R.string.diagnostic_log), Modifier.testTag(Section.DIAGNOSTICS.tag),
                value = stringResource(if (settings.diagnostics) R.string.enabled else R.string.disabled)) { workspace.section = Section.DIAGNOSTICS }
        }
    }
}

@Composable
internal fun DeveloperSettings(workspace: Workspace, settings: Preferences) {
    val app = workspace.app
    var editor by rememberSaveable { mutableStateOf<Feature?>(null) }
    Group {
        Toggle("developer.preview", R.string.recording_preview, settings.live_preview, R.string.live_preview) {
            app.save(settings.copy(live_preview = it))
        }
        Divider()
        Toggle("developer.earlyCleanup", R.string.early_cleanup, settings.early_cleanup, R.string.early_cleanup_hint) {
            app.save(settings.copy(early_cleanup = it))
        }
        Divider()
        Toggle("developer.predictions", R.string.predicted_outputs, settings.predicted_outputs, R.string.predicted_outputs_hint) {
            app.save(settings.copy(predicted_outputs = it))
        }
        Divider()
        Toggle("developer.timings", R.string.diagnostics, settings.show_timings) { app.save(settings.copy(show_timings = it)) }
        Divider()
        Line(stringResource(R.string.writing), Modifier.testTag("developer.writing")) { workspace.section = Section.WRITING }
        Divider()
        Line(stringResource(R.string.diagnostic_log), Modifier.testTag(Section.DIAGNOSTICS.tag)) { workspace.section = Section.DIAGNOSTICS }
    }
    Group(R.string.system_prompts) {
        for (feature in listOf(Feature.TRANSCRIBE, Feature.TRANSLATE)) {
            val current = if (feature == Feature.TRANSCRIBE) settings.transcribe_system else settings.translate_system
            if (feature == Feature.TRANSLATE) Divider()
            Line(stringResource(feature.title), Modifier.testTag("developer.system.${feature.name.lowercase()}"),
                value = stringResource(if (current.isBlank()) R.string.default_summary else R.string.custom_template)) { editor = feature }
        }
    }
    Group {
        Line(stringResource(R.string.reset_developer), Modifier.testTag("developer.reset")) {
            app.save(settings.copy(developer = false, diagnostics = false, live_preview = true, show_timings = false,
                early_cleanup = false, predicted_outputs = false, transcribe_system = "", translate_system = ""))
            workspace.section = null
        }
    }
    editor?.let { feature ->
        val translate = feature == Feature.TRANSLATE
        val chinese = LocalConfiguration.current.locales[0].language == "zh"
        val built_in = built_in_system(WritingRequest(feature), chinese, settings.paragraphs)
        var template by rememberSaveable(feature) { mutableStateOf(if (translate) settings.translate_system else settings.transcribe_system) }
        AlertDialog(onDismissRequest = { editor = null }, modifier = Modifier.expose_test_tags(),
            title = { Text(stringResource(R.string.system_prompts) + " · " + stringResource(feature.title)) },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    Caption(stringResource(R.string.system_prompts_hint))
                    if (translate) Caption(stringResource(R.string.target_placeholder))
                    OutlinedTextField(template, { template = it.take(MAX_SYSTEM_CHARACTERS) }, Modifier.fillMaxWidth().testTag("developer.system.editor"),
                        minLines = 4, maxLines = 7, placeholder = { Text(built_in) })
                    TextButton({ template = if (template.isBlank()) built_in else "" }, Modifier.testTag("developer.system.template")) {
                        Text(stringResource(if (template.isBlank()) R.string.edit_template else R.string.restore_template))
                    }
                }
            }, confirmButton = {
                TextButton({
                    val updated = if (translate) settings.copy(translate_system = template.trim()) else settings.copy(transcribe_system = template.trim())
                    app.save(updated)
                    editor = null
                }, Modifier.testTag("developer.system.save")) { Text(stringResource(R.string.save)) }
            }, dismissButton = { TextButton({ editor = null }, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    }
}

@Composable
internal fun DiagnosticSettings(app: Voxt, settings: Preferences) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val rows by app.diagnostics.rows.collectAsState()
    var range by rememberSaveable { mutableStateOf(LogRange.HALF_HOUR) }
    var sharing by remember { mutableStateOf(false) }
    Group {
        Toggle("diagnostics.enabled", R.string.debug_logging, settings.diagnostics, R.string.diagnostic_hint) {
            app.save(settings.copy(diagnostics = it))
        }
    }
    if (settings.diagnostics && rows.isNotEmpty()) {
        val selected = range.select(rows, Instant.now(), ZoneId.systemDefault())
        Row(Modifier.horizontalScroll(rememberScrollState())) {
            for (choice in LogRange.entries) {
                val title = when (choice) {
                    LogRange.ALL -> stringResource(R.string.all)
                    LogRange.TODAY -> stringResource(R.string.today)
                    else -> stringResource(R.string.minutes, choice.minutes)
                }
                FilterChip(range == choice, { range = choice }, { Text(title) }, Modifier.testTag("diagnostics.range.${choice.name.lowercase()}"))
            }
        }
        Group {
            if (selected.isEmpty()) {
                Line(stringResource(R.string.no_results))
            } else {
                val report = DiagnosticReport(selected)
                Line(stringResource(R.string.share) + " (.zip)", Modifier.testTag("diagnostics.exportBundle")) {
                    if (!sharing) {
                        sharing = true
                        scope.launch {
                            try {
                                context.share_file("zip", "application/zip", write = report::write)
                            } finally {
                                sharing = false
                            }
                        }
                    }
                }
                Divider()
                Line(stringResource(R.string.copy), Modifier.testTag("diagnostics.copy")) { context.copy_text(report.text) }
                Divider()
                Line(stringResource(R.string.share_as_text), Modifier.testTag("diagnostics.shareText")) { context.share_text(report.text) }
                Divider()
                SelectionContainer { Text(report.text, Modifier.padding(12.dp).testTag("diagnostics.report")) }
            }
        }
        Group {
            Line(stringResource(R.string.clear), Modifier.testTag("diagnostics.clear")) { app.diagnostics.clear() }
        }
    }
}
