package org.sglang.voxt

import android.os.SystemClock
import android.text.format.DateUtils
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.relocation.BringIntoViewRequester
import androidx.compose.foundation.relocation.bringIntoViewRequester
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.DateRange
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.DatePickerDialog
import androidx.compose.material3.DateRangePicker
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.IconToggleButton
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.SelectableDates
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberDateRangePickerState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringArrayResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import java.text.DateFormat
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.time.ZoneOffset
import java.time.temporal.ChronoUnit
import java.util.Date

internal enum class RecordingReview { TODAY, RECENT }

internal enum class MemoryWindow(val hours: Long) {
    TODAY(0), HOURS24(24), DAYS3(72), DAYS7(168), DAYS30(720);

    fun recordings(history: List<Entry>, now: Instant, zone: ZoneId, dates: ClosedRange<LocalDate>? = null): List<Entry> {
        val start = when {
            dates != null -> dates.start.atStartOfDay(zone).toInstant()
            this == TODAY -> now.atZone(zone).toLocalDate().atStartOfDay(zone).toInstant()
            else -> now.minus(hours, ChronoUnit.HOURS)
        }
        val end = dates?.endInclusive?.plusDays(1)?.atStartOfDay(zone)?.toInstant()?.minusMillis(1) ?: now
        val interval = start.toEpochMilli()..minOf(now, end).toEpochMilli()
        return history.filter { entry ->
            !entry.unfinished && entry.text.isNotBlank() && entry.created in interval &&
                (entry.feature == Feature.SUMMARY || entry.is_recording)
        }.sortedByDescending { it.created }
    }
}

private val Entry.is_recording: Boolean get() = feature != Feature.SUMMARY &&
    (feature == Feature.TRANSCRIBE || spoken_input || duration_seconds > 0 || audio.isNotEmpty())

internal fun List<Entry>.recordings_on(day: LocalDate, zone: ZoneId): List<Entry> = filter { entry ->
    entry.is_recording && !entry.unfinished && entry.text.isNotBlank() &&
        Instant.ofEpochMilli(entry.created).atZone(zone).toLocalDate() == day
}.sortedBy { it.created }

@OptIn(ExperimentalMaterial3Api::class)
@Composable
internal fun ReviewRecordings(review: RecordingReview, workspace: Workspace, history: List<Entry>, settings: Preferences) {
    val writer_available = workspace.app.models.can_write(settings.language_model)
    val recent = review == RecordingReview.RECENT
    val zone = ZoneId.systemDefault()
    val now = remember { Instant.now() }
    var window by remember { mutableStateOf(MemoryWindow.HOURS24) }
    var dates by remember { mutableStateOf<ClosedRange<LocalDate>?>(null) }
    var calendar by remember { mutableStateOf(false) }
    val today = now.atZone(zone).toLocalDate()
    val entries = remember(history, review, zone, window, dates) {
        if (recent) window.recordings(history, now, zone, dates) else history.recordings_on(today, zone)
    }
    var excluded by remember(window, dates) { mutableStateOf(emptySet<String>()) }
    val selected = entries.filterNot { it.id in excluded }
    var asking by remember { mutableStateOf(false) }
    val dismiss = { workspace.recording_review = null }
    if (asking) {
        AskHistory(selected, settings, dismiss)
        return
    }
    val prefix = if (recent) "recent" else "today"
    val locale = LocalConfiguration.current.locales[0]
    val date = remember(locale) { DateFormat.getDateTimeInstance(DateFormat.SHORT, DateFormat.SHORT, locale) }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(),
        title = { Text(stringResource(if (recent) R.string.ask_recent else R.string.recent_recordings)) }, text = {
            Column {
                if (recent) {
                    val ranges = stringArrayResource(R.array.memory_windows)
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            for (choice in MemoryWindow.entries) {
                                FilterChip(dates == null && choice == window, { dates = null; window = choice }, { Text(ranges[choice.ordinal]) },
                                    Modifier.testTag("recent.window.${choice.name.lowercase()}"))
                            }
                        }
                        IconButton({ calendar = true }, Modifier.testTag("recent.window.calendar")) {
                            Icon(Icons.Outlined.DateRange, stringResource(R.string.date_range))
                        }
                    }
                    dates?.let { Caption("${it.start} – ${it.endInclusive}", Modifier.testTag("recent.window.dates")) }
                }
                if (entries.isEmpty()) Caption(stringResource(if (recent) R.string.no_results else R.string.no_recordings_today))
                else {
                    if (writer_available) Caption("${stringResource(R.string.selected_count, selected.size)} · ${settings.language_name()}")
                    else Caption(stringResource(R.string.writing_required))
                    if (settings.language_model == LanguageModel.SERVICE) Caption(stringResource(R.string.summary_service_warning))
                    LazyColumn(Modifier.heightIn(max = 380.dp)) {
                        items(entries, key = { it.id }) { entry ->
                            val label = if (recent) "${date.format(Date(entry.created))} · ${stringResource(entry.feature.title)}\n" else ""
                            Line(label + entry.text.take(72), Modifier.testTag("$prefix.row.${entry.id}"), selected = entry.id !in excluded) {
                                excluded = if (entry.id in excluded) excluded - entry.id else excluded + entry.id
                            }
                        }
                    }
                }
            }
        }, confirmButton = {
            if (recent) TextButton({ asking = true }, Modifier.testTag("recent.ask"), enabled = writer_available && selected.isNotEmpty()) { Text(stringResource(R.string.ask)) }
            else TextButton({ workspace.summarize(selected) }, Modifier.testTag("today.summarize"), enabled = writer_available && selected.isNotEmpty()) {
                Text(stringResource(R.string.summarize))
            }
        }, dismissButton = {
            TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) }
        })
    if (calendar) {
        // Material's calendar encodes a date as UTC midnight even in other time zones.
        fun LocalDate.calendar_milliseconds() = atStartOfDay(ZoneOffset.UTC).toInstant().toEpochMilli()
        fun Long.calendar_day() = Instant.ofEpochMilli(this).atZone(ZoneOffset.UTC).toLocalDate()
        val picker = rememberDateRangePickerState(
            initialSelectedStartDateMillis = (dates?.start ?: today).calendar_milliseconds(),
            initialSelectedEndDateMillis = (dates?.endInclusive ?: today).calendar_milliseconds(),
            selectableDates = remember(today) {
                object : SelectableDates {
                    override fun isSelectableDate(utcTimeMillis: Long) = utcTimeMillis <= today.calendar_milliseconds()
                    override fun isSelectableYear(year: Int) = year <= today.year
                }
            },
        )
        DatePickerDialog(onDismissRequest = { calendar = false }, modifier = Modifier.expose_test_tags(), confirmButton = {
            val start = picker.selectedStartDateMillis?.calendar_day()
            TextButton({
                if (start != null) dates = start..(picker.selectedEndDateMillis?.calendar_day() ?: start)
                calendar = false
            }, Modifier.testTag("recent.calendar.confirm"), enabled = start != null) { Text(stringResource(R.string.confirm)) }
        }, dismissButton = {
            TextButton({ calendar = false }, Modifier.testTag("recent.calendar.cancel")) { Text(stringResource(R.string.cancel)) }
        }) { DateRangePicker(picker, Modifier.heightIn(max = 480.dp), title = null) }
    }
}

@Composable
internal fun AskHistory(entries: List<Entry>, settings: Preferences, dismiss: () -> Unit) {
    // Freeze the reviewed selection so an arriving recording cannot join an online request.
    val reviewed = remember { entries.filter { it.text.isNotBlank() } }
    val source = remember { reviewed.question_context(ZoneId.systemDefault()) }
    var expanded by remember { mutableStateOf(false) }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.ask_history)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                Line(stringResource(R.string.selected_count, reviewed.size), Modifier.testTag("history.ask.sources"),
                    value = stringResource(if (expanded) R.string.collapse_preview else R.string.expand_preview)) { expanded = !expanded }
                if (expanded) SelectionContainer { Text(source, Modifier.testTag("history.ask.context")) }
                if (LocalContext.current.voxt.models.can_write(settings.language_model)) Caption(settings.language_name())
                FollowUp(source, "", settings, visible = true, enabled = source.isNotBlank())
            }
        }, confirmButton = { TextButton(dismiss, Modifier.testTag("history.ask.done")) { Text(stringResource(R.string.done)) } })
}

@Composable
private fun FollowUp(source: String, summary: String, settings: Preferences, visible: Boolean, enabled: Boolean,
    on_running: (Boolean) -> Unit = {}) {
    val context = LocalContext.current
    val focus = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    var question by remember { mutableStateOf("") }
    var conversation by remember { mutableStateOf(emptyList<Exchange>()) }
    var draft by remember { mutableStateOf("") }
    var work by remember { mutableStateOf<Job?>(null) }
    var error by remember { mutableStateOf<Int?>(null) }
    if (!visible) return
    if (!context.voxt.models.can_write(settings.language_model)) {
        Caption(stringResource(R.string.writing_required))
        return
    }
    Caption(stringResource(R.string.followup_hint))
    for ((index, turn) in conversation.withIndex()) {
        Caption(turn.question)
        SelectionContainer { Text(turn.answer, Modifier.testTag("meeting.answer.$index"), lineHeight = 24.sp) }
        TextButton({ context.copy_text(turn.answer) }, Modifier.testTag("meeting.answer.copy.$index")) { Text(stringResource(R.string.copy_answer)) }
    }
    if (settings.language_model == LanguageModel.SERVICE) {
        Caption(stringResource(R.string.reprocess_service_text, settings.service(Download.LANGUAGE).endpoint))
        Caption(stringResource(R.string.summary_service_warning))
    }
    error?.let { Caption(stringResource(it), Modifier.testTag("meeting.error")) }
    if (work != null) Row(verticalAlignment = Alignment.CenterVertically) {
        Caption(stringResource(R.string.answering), Modifier.weight(1f))
        TextButton({ work?.cancel() }, Modifier.testTag("meeting.followup.stop")) { Text(stringResource(R.string.cancel)) }
    }
    if (draft.isNotBlank()) Text(draft, Modifier.testTag("meeting.answer.draft"), lineHeight = 24.sp)
    Row(verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(question, { question = it.take(400) }, Modifier.testTag("meeting.followup.input").weight(1f),
            enabled = enabled && work == null, placeholder = { Text(stringResource(R.string.ask_about_entry)) }, maxLines = 4)
        TextButton({
            focus.clearFocus()
            error = null
            val request = WritingRequest(Feature.SUMMARY, source, question = question.trim(), current_summary = summary,
                conversation = conversation)
            on_running(true)
            work = scope.launch {
                try {
                    val answer = compose_text(context.voxt, request, settings) { draft = it }
                    if (answer.warning != null) error = answer.warning else {
                        conversation = conversation + Exchange(request.question, answer.text)
                        question = ""
                    }
                } finally {
                    draft = ""
                    work = null
                    on_running(false)
                }
            }
        }, Modifier.testTag("meeting.followup.send"), enabled = enabled && question.isNotBlank() && work == null) { Text(stringResource(R.string.ask)) }
    }
}

@Composable
internal fun SummaryPanel(workspace: Workspace, entry: Entry, settings: Preferences, from_history: Boolean) {
    val app = workspace.app
    val context = LocalContext.current
    val focus = LocalFocusManager.current
    val scope = rememberCoroutineScope()
    val history by app.history.entries.collectAsState()
    val deliveries by app.history.auto_saves.collectAsState()
    val delivery = deliveries[entry.id]
    val sources = remember(history, entry.summary.sources) {
        val records = history.associateBy { it.id }
        entry.summary.sources.mapNotNull { records[it] }
    }
    val source_list = remember { BringIntoViewRequester() }
    val last_index = entry.summary.other_versions.size
    val selected = entry.summary.active_index
    val version = entry.version
    var transcript by rememberSaveable(entry.id) { mutableStateOf(false) }
    var regenerate by rememberSaveable { mutableStateOf(false) }
    var sending by remember(entry.id) { mutableStateOf(false) }
    var remove by remember { mutableStateOf(false) }
    var editing by rememberSaveable { mutableStateOf(false) }
    var edited by rememberSaveable(entry.id, entry.text) { mutableStateOf(entry.text) }
    var asking by remember(entry.id) { mutableStateOf(false) }
    var draft by remember(entry.id) { mutableStateOf("") }
    var work by remember { mutableStateOf<Job?>(null) }
    var error by remember { mutableStateOf<Int?>(null) }
    val meeting = sources.singleOrNull()?.takeIf { it.meeting.multiple && it.original == it.text }
    val source = if (sources.isNotEmpty()) sources.joinToString("\n\n") { it.summary_source() } else entry.original
    val value = if (transcript) source else version.text
    val title = if (transcript) "" else version.title
    val displayed = if (transcript) entry.copy(text = source, title = "") else entry
    val panel = if (from_history) "history.detail" else "voice.result"
    val export = remember_export(listOf(displayed))
    fun generate(request: WritingRequest, options: Preferences) {
        error = null
        focus.clearFocus()
        work = scope.launch {
            try {
                val started = SystemClock.elapsedRealtime()
                val answer = compose_text(app, request, options) { draft = it }
                when {
                    answer.warning != null -> error = answer.warning
                    else -> {
                        val updated = entry.copy(original = request.source).regenerated(answer.text, options.language_name(),
                            SystemClock.elapsedRealtime() - started, request, answer.title)
                        // Keep the complete row below the Android SQLite cursor window size.
                        if (updated.summary.encode().toByteArray().size + updated.original.toByteArray().size + updated.text.toByteArray().size > 1_500_000) {
                            error = R.string.summary_history_limit
                        } else context.file_action { workspace.update_entry(updated) }
                    }
                }
            } finally {
                draft = ""
                work = null
            }
        }
    }
    if (sources.isNotEmpty()) Group {
        val seconds = sources.sumOf { it.duration_seconds }
        Line("${stringResource(R.string.source_recordings)} (${sources.size})", Modifier.testTag("summary.detail.sourcesAnchor"),
            value = if (seconds > 0) DateUtils.formatElapsedTime(seconds) else "") {
            focus.clearFocus()
            scope.launch { source_list.bringIntoView() }
        }
    }
    Group {
        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                FilterChip(!transcript, { transcript = false }, { Text(stringResource(R.string.summary)) },
                    Modifier.testTag("meeting.tab.summary"), enabled = !editing)
                FilterChip(transcript, { transcript = true }, { Text(stringResource(R.string.transcript)) },
                    Modifier.testTag("meeting.tab.transcript"), enabled = source.isNotBlank() && !editing && !asking)
            }
            if (!transcript && last_index > 0) {
                Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    for (index in 0..last_index) {
                        val label = "v${index + 1}"
                        FilterChip(index == selected, {
                            if (index != selected) app.scope.launch {
                                context.file_action { workspace.update_entry(entry.select_summary_version(index)) }
                            }
                        }, { Text(label) }, Modifier.testTag("meeting.version.$label"), enabled = !editing && !asking && work == null)
                    }
                }
            }
            if (!transcript) {
                if (title.isNotBlank()) Text(title, Modifier.testTag("$panel.title"), fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
                Caption(listOf(stringResource(version.template.title), version.model, version.instruction).filter { it.isNotBlank() }.joinToString(" · "))
            }
            if (editing) {
                OutlinedTextField(edited, { edited = it }, Modifier.testTag("$panel.editor").fillMaxWidth(), minLines = 3, maxLines = 12)
                Row {
                    Button({
                        scope.launch {
                            context.file_action {
                                workspace.update_entry(entry.copy(text = edited))
                                editing = false
                            }
                        }
                    }, Modifier.testTag("$panel.save"), enabled = edited.isNotBlank()) { Text(stringResource(R.string.save)) }
                    TextButton({ edited = entry.text; editing = false }, Modifier.testTag("$panel.cancel")) { Text(stringResource(R.string.cancel)) }
                }
            } else {
                if (transcript && meeting != null) {
                    SpeakerTranscript(workspace, meeting)
                    if (meeting.notes.isNotBlank()) Text(meeting.notes)
                } else SelectionContainer(Modifier.testTag(if (transcript) "meeting.transcript.body" else "meeting.summary.body")) {
                    Text(value, Modifier.testTag(panel), fontSize = 18.sp, lineHeight = 28.sp)
                }
                if (source.isBlank()) Caption(stringResource(R.string.sources_removed), Modifier.testTag("meeting.sourcesRemoved"))
                else if (!transcript && meeting != null && source != entry.original) Caption(stringResource(R.string.summary_names_changed))
                SentReceipts(entry)
                if (delivery?.sending == true) Caption(stringResource(R.string.processing), Modifier.testTag("meeting.sending"))
                if (delivery?.failed.orEmpty().any { it !in entry.receipts }) Caption(stringResource(R.string.send_error), Modifier.testTag("meeting.sendError"))
                Row(Modifier.horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically) {
                    Button({ context.copy_text(displayed.copy_text) }, Modifier.testTag("$panel.copy")) { Text(stringResource(R.string.copy)) }
                    if (!transcript) TextButton({ regenerate = true }, Modifier.testTag("meeting.regenerate"), enabled = source.isNotBlank() && work == null && !asking) {
                        Text(stringResource(R.string.regenerate))
                    }
                    TextButton({ sending = true }, Modifier.testTag(if (transcript) "meeting.transcript.send" else "meeting.send"),
                        enabled = work == null && delivery?.sending != true) {
                        Text(stringResource(R.string.send))
                    }
                    Options("$panel.more", buildList {
                        add(R.string.share to "$panel.share")
                        if (!transcript && selected == last_index && work == null && !asking) add(R.string.edit to "$panel.edit")
                        add(R.string.translate to "$panel.translate"); add(R.string.rewrite to "$panel.rewrite")
                        add(R.string.export_text to "$panel.export.text"); add(R.string.export_json to "$panel.export.json")
                        if (from_history && work == null) add(R.string.remove to "history.detail.delete")
                    }) { choice ->
                        when (choice) {
                            R.string.share -> context.share_text(displayed.copy_text)
                            R.string.edit -> editing = true
                            R.string.translate -> workspace.open(Feature.TRANSLATE, value)
                            R.string.rewrite -> workspace.open(Feature.REWRITE, value)
                            R.string.export_text -> export(Export.TEXT)
                            R.string.export_json -> export(Export.JSON)
                            R.string.remove -> remove = true
                        }
                    }
                }
            }
            if (work != null) Row(verticalAlignment = Alignment.CenterVertically) {
                Caption(stringResource(R.string.summarizing), Modifier.weight(1f))
                TextButton({ work?.cancel() }, Modifier.testTag("meeting.cancel")) { Text(stringResource(R.string.cancel)) }
            }
            if (!transcript && draft.isNotBlank()) Text(draft, Modifier.testTag("meeting.draft"), lineHeight = 24.sp)
            error?.let { Caption(stringResource(it), Modifier.testTag("meeting.error")) }
            if (!transcript && !editing) Divider()
            androidx.compose.runtime.key(entry.id, selected, version.text, source) {
                FollowUp(source.ifBlank { version.text }, version.text, settings, visible = !transcript && !editing, enabled = work == null) { asking = it }
            }
        }
    }
    if (sources.isNotEmpty()) Column(Modifier.bringIntoViewRequester(source_list)) {
        val playback = remember_playback()
        Group(R.string.source_recordings) {
            for ((index, recording) in sources.withIndex()) {
                if (index > 0) Divider()
                Row(verticalAlignment = Alignment.CenterVertically) {
                    if (recording.audio.isNotEmpty()) {
                        val playing = playback.playing == recording.id
                        IconToggleButton(playing, { scope.launch { playback.toggle(context, recording) } },
                            Modifier.testTag("meeting.play.${recording.id}")) {
                            Icon(if (playing) Icons.Outlined.Stop else Icons.Outlined.PlayArrow,
                                stringResource(if (playing) R.string.stop_playback else R.string.play))
                        }
                    }
                    Line(recording.text.take(68), Modifier.testTag("meeting.source.${recording.id}"),
                        value = if (recording.duration_seconds > 0) DateUtils.formatElapsedTime(recording.duration_seconds) else "") {
                        workspace.open_linked_entry(recording.id)
                    }
                }
            }
        }
    }
    if (regenerate) RegenerateSummary(app, settings, version, { regenerate = false }) { template, instruction, model ->
        regenerate = false
        generate(WritingRequest(Feature.SUMMARY, source, instruction, template = template), model)
    }
    if (remove) DeleteEntries(workspace, listOf(entry), Deletion.SELECTED, { remove = false })
    if (sending) SendNote(workspace, settings, entry.copy(title = title, original = source), if (transcript) ContentScope.TRANSCRIPT else ContentScope.SUMMARY) {
        sending = false
    }
}

@Composable
private fun RegenerateSummary(app: Voxt, settings: Preferences, version: SummaryVersion, dismiss: () -> Unit,
    confirm: (SummaryTemplate, String, Preferences) -> Unit) {
    var template by rememberSaveable { mutableStateOf(version.template) }
    var instruction by rememberSaveable { mutableStateOf(version.instruction) }
    var options by remember { mutableStateOf(settings) }
    var save_default by rememberSaveable { mutableStateOf(false) }
    val initial by app.models.initial.progress.collectAsState()
    val progress by app.models[Download.LANGUAGE].progress.collectAsState()
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.regenerate)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Caption(stringResource(R.string.template))
                for (choice in SummaryTemplate.entries) {
                    Line(stringResource(choice.title), Modifier.testTag("meeting.regenerate.template.${choice.name.lowercase()}"),
                        selected = choice == template) { template = choice }
                }
                Caption(stringResource(R.string.language_models))
                for (choice in LanguageModel.entries) {
                    if (choice == LanguageModel.SMALL && !initial.installed) continue
                    if (choice == LanguageModel.LARGE && !progress.installed) continue
                    if (choice == LanguageModel.SERVICE) continue
                    Line(settings.copy(language_model = choice).language_name(), Modifier.testTag("meeting.regenerate.model.${choice.name.lowercase()}"),
                        selected = options.language_model == choice) { options = options.copy(language_model = choice) }
                }
                show_online_models(settings, Download.LANGUAGE, options.language_choice.takeIf { options.language_model == LanguageModel.SERVICE },
                    "meeting.regenerate.model.service") { options = options.copy(language_model = LanguageModel.SERVICE, language_choice = it) }
                if (options.language_model == LanguageModel.SERVICE) Caption(stringResource(R.string.reprocess_service_text, options.service(Download.LANGUAGE).endpoint))
                Toggle("meeting.regenerate.saveDefault", R.string.save_summary_model, save_default) { save_default = it }
                OutlinedTextField(instruction, { instruction = it.take(500) }, Modifier.testTag("meeting.regenerate.instruction").fillMaxWidth(),
                    label = { Text(stringResource(R.string.extra_instructions)) }, maxLines = 4)
            }
        }, confirmButton = {
            TextButton({
                if (save_default) app.save(app.preferences.value.copy(summary_model = options.language_model,
                    summary_choice = options.language_choice.takeIf { options.language_model == LanguageModel.SERVICE }))
                confirm(template, instruction.trim(), options)
            }, Modifier.testTag("meeting.regenerate.confirm"), enabled = app.models.can_write(options.language_model)) { Text(stringResource(R.string.regenerate)) }
        }, dismissButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
}
