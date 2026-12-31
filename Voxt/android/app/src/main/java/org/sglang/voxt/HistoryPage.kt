package org.sglang.voxt

import android.content.Context
import android.media.MediaPlayer
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.itemsIndexed
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.BarChart
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.Search
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import kotlinx.coroutines.launch
import java.text.DateFormat
import java.time.Instant
import java.time.LocalDate
import java.time.ZoneId
import java.util.Date

@Composable
internal fun Search(tag: String, value: String, label: Int, change: (String) -> Unit) {
    val fill = MaterialTheme.colorScheme.surfaceVariant
    OutlinedTextField(value, change, Modifier.testTag(tag).fillMaxWidth(), leadingIcon = { Icon(Icons.Outlined.Search, null) },
        placeholder = { Text(stringResource(label)) }, singleLine = true, shape = CircleShape,
        colors = OutlinedTextFieldDefaults.colors(unfocusedContainerColor = fill, focusedContainerColor = fill,
            unfocusedBorderColor = Color.Transparent, focusedBorderColor = MaterialTheme.colorScheme.outline))
}

internal fun List<Entry>.summary_counts(): Map<String, Int> = asSequence()
    .flatMap { it.summary.sources.distinct() }.groupingBy { it }.eachCount()

@Composable
internal fun summary_count(count: Int): String? = when (count) {
    0 -> null
    1 -> stringResource(R.string.summary)
    else -> stringResource(R.string.summary_count, count)
}

@Composable
internal fun HistoryPage(workspace: Workspace, entries: List<Entry>, settings: Preferences, selection: MutableState<Set<String>?>) {
    val context = LocalContext.current
    var search by rememberSaveable { mutableStateOf("") }
    var filter by rememberSaveable { mutableStateOf<Feature?>(null) }
    var selected by selection
    var processing by remember { mutableStateOf<Reprocess?>(null) }
    var deleting by remember { mutableStateOf<Deletion?>(null) }
    var insights by rememberSaveable { mutableStateOf(false) }
    val detail = entries.find { it.id == workspace.detail }
    val linked = remember(entries) { entries.summary_counts() }
    val visible = remember(search, filter, entries) {
        val query = search.trim()
        entries.filter { entry ->
            (if (filter == null) entry.feature != Feature.SUMMARY else entry.feature == filter) &&
                (entry.title.contains(query, true) || entry.text.contains(query, true) || entry.original.contains(query, true) ||
                entry.instruction.contains(query, true) || entry.notes.contains(query, true) || entry.meeting.names.values.any { it.contains(query, true) } ||
                context.getString(entry.feature.title).contains(query, true) ||
                entry.unfinished && context.getString(entry.reason).contains(query, true))
        }
    }
    val chosen = visible.filter { selected?.contains(it.id) == true }
    val exportable = if (selected == null) visible else chosen
    val completed = exportable.filterNot { it.unfinished }
    var asking by remember { mutableStateOf(false) }
    if (asking) AskHistory(completed, settings.for_session(Feature.SUMMARY)) { asking = false }
    var exporting by rememberSaveable { mutableStateOf(false) }
    if (exporting) HistoryExport(workspace.app, exportable) { exporting = false }
    if (insights) Insights(entries) { insights = false }
    BackHandler(selected != null) { selected = null }
    Column(Modifier.readable().padding(horizontal = 16.dp)) {
        if (detail != null) {
            Heading(detail.feature.title, workspace::back_from_detail)
            androidx.compose.runtime.key(detail.id) {
                Column(Modifier.verticalScroll(rememberScrollState())) {
                    EntryPanel(workspace, detail, settings, from_history = true)
                }
            }
        } else {
            Heading(R.string.history) {
                if (selected == null) IconButton({ insights = true }, Modifier.testTag("history.insights")) {
                    Icon(Icons.Outlined.BarChart, stringResource(R.string.insights))
                }
                if (selected != null) TextButton({ selected = null }, Modifier.testTag("history.selection.done")) { Text(stringResource(R.string.done)) }
                else if (visible.isNotEmpty()) TextButton({ selected = emptySet() }, Modifier.testTag("history.select")) { Text(stringResource(R.string.select)) }
                if (selected == null && (completed.isNotEmpty() || visible.any { it.audio.isNotEmpty() })) {
                    Options("history.more", buildList {
                        if (completed.isNotEmpty()) add(R.string.ask_history to "history.ask")
                        add(R.string.export_history to "history.export")
                    }) { if (it == R.string.ask_history) asking = true else exporting = true }
                }
            }
            Search("history.search", search, R.string.search_history) { search = it; selected = null }
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(7.dp)) {
                val colors = MaterialTheme.colorScheme
                listOf(null, Feature.SUMMARY, Feature.TRANSCRIBE, Feature.TRANSLATE, Feature.REWRITE).forEach { feature ->
                    val name = if (feature == Feature.SUMMARY) "summaries" else feature?.name?.lowercase() ?: "all"
                    FilterChip(filter == feature, { filter = feature; selected = null }, { Text(stringResource(feature?.title ?: R.string.all)) },
                        modifier = Modifier.testTag("history.filter.$name"), shape = CircleShape, border = null,
                        colors = FilterChipDefaults.filterChipColors(containerColor = colors.surface,
                            selectedContainerColor = colors.primary, selectedLabelColor = colors.onPrimary))
                }
            }
            if (selected != null) {
                Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.horizontalScroll(rememberScrollState())) {
                    Caption(stringResource(R.string.selected_count, chosen.size))
                    val all_selected = chosen.isNotEmpty() && chosen.size == visible.size
                    TextButton({ selected = if (all_selected) emptySet() else visible.map { it.id }.toSet() }, Modifier.testTag("history.selectAll")) {
                        Text(stringResource(if (all_selected) R.string.deselect_all else R.string.select_all))
                    }
                }
            }
            if (visible.isEmpty()) {
                Column(Modifier.fillMaxWidth().weight(1f).verticalScroll(rememberScrollState()).padding(top = 68.dp),
                    horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(stringResource(if (entries.isEmpty()) R.string.empty_history else R.string.no_results),
                        fontSize = 19.sp, fontWeight = FontWeight.SemiBold)
                    if (entries.isEmpty()) Caption(stringResource(if (settings.save_history) R.string.empty_history_hint else R.string.history_disabled),
                        Modifier.padding(top = 8.dp))
                }
            } else {
                val today = LocalDate.now()
                val groups = remember(visible) { visible.groupBy { Instant.ofEpochMilli(it.created).atZone(ZoneId.systemDefault()).toLocalDate() } }
                LazyColumn(Modifier.weight(1f)) {
                    groups.forEach { (day, records) ->
                        item(key = day.toString()) {
                            Caption(when (day) {
                                today -> stringResource(R.string.today)
                                today.minusDays(1) -> stringResource(R.string.yesterday)
                                else -> day.toString()
                            }, Modifier.padding(start = 8.dp, top = 10.dp, bottom = 8.dp))
                        }
                        itemsIndexed(records, key = { _, entry -> entry.id }) { index, entry ->
                            val top = if (index == 0) 18.dp else 0.dp
                            val bottom = if (index == records.lastIndex) 18.dp else 0.dp
                            Column(Modifier.clip(RoundedCornerShape(top, top, bottom, bottom)).background(MaterialTheme.colorScheme.surface)) {
                                if (index > 0) Divider()
                                Row(Modifier.testTag("history.row.${entry.id}").fillMaxWidth().clickable {
                                    val ids = selected
                                    when {
                                        ids == null -> workspace.detail = entry.id
                                        entry.id in ids -> selected = ids - entry.id
                                        else -> selected = ids + entry.id
                                    }
                                }.padding(start = 16.dp, top = 12.dp, bottom = 14.dp, end = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                                    if (selected != null) Checkbox(entry.id in selected.orEmpty(), null, Modifier.padding(end = 10.dp))
                                    Column(Modifier.weight(1f)) {
                                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                            Text(stringResource(entry.feature.title), Modifier.background(MaterialTheme.colorScheme.surfaceVariant,
                                                RoundedCornerShape(6.dp)).padding(horizontal = 8.dp, vertical = 3.dp),
                                                fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                            Spacer(Modifier.weight(1f))
                                            Text(listOfNotNull(summary_count(linked[entry.id] ?: 0), recording_time(entry.created),
                                                if (entry.duration_seconds > 0) stringResource(R.string.seconds, entry.duration_seconds) else null,
                                                if (entry.audio.isNotEmpty()) stringResource(R.string.recording) else null).joinToString(" · "),
                                                fontSize = 12.sp, color = MaterialTheme.colorScheme.onSurfaceVariant)
                                        }
                                        if (entry.title.isNotBlank()) Text(entry.title, fontWeight = FontWeight.SemiBold)
                                        Text(if (entry.unfinished) stringResource(entry.reason) else entry.text, Modifier.padding(top = 5.dp), maxLines = 3, overflow = TextOverflow.Ellipsis, lineHeight = 24.sp)
                                    }
                                    if (selected == null) {
                                        if (entry.unfinished && entry.audio.isNotEmpty()) TextButton({ workspace.retry(entry) }, Modifier.testTag("history.retry.${entry.id}")) { Text(stringResource(R.string.retry)) }
                                        else if (entry.unfinished) Caption(stringResource(R.string.audio_missing), Modifier.padding(end = 10.dp))
                                        else IconButton({ context.copy_text(entry.copy_text) }, Modifier.testTag("history.copy.${entry.id}")) {
                                            Icon(Icons.Outlined.ContentCopy, stringResource(R.string.copy), Modifier.size(19.dp))
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (selected != null) HistoryActions(chosen, completed, filter == Feature.SUMMARY) { choice ->
                when (choice) {
                    R.string.remove -> deleting = Deletion.SELECTED
                    R.string.delete_all -> deleting = Deletion.HISTORY
                    R.string.ask_history -> asking = true
                    R.string.copy -> context.copy_text(completed.reversed().joinToString("\n\n") { it.copy_text })
                    R.string.summarize, R.string.combine -> workspace.summarize(completed.reversed())
                    R.string.retranscribe -> processing = Reprocess.AUDIO
                    R.string.reprocess -> processing = Reprocess.TEXT
                    R.string.export_history -> exporting = true
                }
            }
        }
    }
    deleting?.let { mode ->
        DeleteEntries(workspace, if (mode == Deletion.HISTORY) entries else chosen, mode, { deleting = null }) {
            selected = null
            if (mode == Deletion.HISTORY) {
                search = ""
                filter = null
            }
        }
    }
    processing?.let { mode -> ReprocessDialog(workspace, chosen, mode) { processing = null } }
}

@Composable
private fun ResultAction(tag: String, title: Int, icon: ImageVector, enabled: Boolean = true, action: () -> Unit) {
    val colors = MaterialTheme.colorScheme
    TextButton(action, Modifier.testTag(tag), enabled = enabled,
        colors = ButtonDefaults.textButtonColors(containerColor = colors.surfaceVariant, contentColor = colors.onSurface),
        contentPadding = PaddingValues(horizontal = 11.dp, vertical = 7.dp)) {
        Icon(icon, null, Modifier.size(15.dp))
        Text(stringResource(title), Modifier.padding(start = 5.dp), fontSize = 13.sp)
    }
}

@Composable
internal fun EntryPanel(workspace: Workspace, entry: Entry, settings: Preferences, from_history: Boolean) {
    if (entry.feature == Feature.SUMMARY) {
        SummaryPanel(workspace, entry, settings.for_session(Feature.SUMMARY), from_history)
        return
    }
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val history by workspace.app.history.entries.collectAsState()
    val summaries = remember(history, entry.id) { history.filter { entry.id in it.summary.sources } }
    var editing by rememberSaveable(entry.id) { mutableStateOf(false) }
    var text by rememberSaveable(entry.id, entry.text) { mutableStateOf(entry.text) }
    var original by rememberSaveable(entry.id) { mutableStateOf(false) }
    var remove_audio by remember { mutableStateOf<Boolean?>(null) }
    var processing by remember { mutableStateOf<Reprocess?>(null) }
    var learn by remember(entry.id) { mutableStateOf<Term?>(null) }
    var reviewing_term by remember(entry.id) { mutableStateOf(false) }
    var sending by remember(entry.id) { mutableStateOf(false) }
    val export = remember_export(listOf(entry))
    val panel = if (from_history) "history.detail" else "voice.result"
    Group {
        Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            if (from_history) {
                Caption(DateFormat.getDateTimeInstance(DateFormat.DEFAULT, DateFormat.DEFAULT, LocalConfiguration.current.locales[0]).format(Date(entry.created)))
            }
            if (entry.instruction.isNotBlank()) Caption("${stringResource(R.string.instruction)} · ${entry.instruction}")
            if (entry.title.isNotBlank()) Text(entry.title, Modifier.testTag("$panel.title"), fontSize = 20.sp, fontWeight = FontWeight.SemiBold)
            if (entry.unfinished) {
                Text(stringResource(entry.reason), Modifier.testTag(panel), fontSize = 19.sp)
                if (entry.audio.isEmpty()) Caption(stringResource(R.string.audio_missing))
                TextButton({ remove_audio = false }, Modifier.testTag("history.detail.delete")) { Text(stringResource(R.string.remove)) }
            } else if (editing) {
                OutlinedTextField(text, { text = it }, Modifier.testTag("$panel.editor").fillMaxWidth(), minLines = 3, maxLines = 12, shape = RoundedCornerShape(14.dp))
                Row {
                    Button({
                        val updated = entry.copy(text = text)
                        val suggestion = changed_term(entry.text, text)
                        scope.launch {
                            context.file_action {
                                workspace.update_entry(updated)
                                editing = false
                                learn = suggestion
                            }
                        }
                    }, Modifier.testTag("$panel.save"), enabled = text.isNotBlank()) { Text(stringResource(R.string.save)) }
                    TextButton({ text = entry.text; editing = false }, Modifier.testTag("$panel.cancel")) { Text(stringResource(R.string.cancel)) }
                }
            } else {
                SelectionContainer { Text(entry.text, Modifier.testTag(panel), fontSize = 17.sp, lineHeight = 24.sp) }
                learn?.let { term ->
                    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                        Text("${term.spoken} → ${term.written}", Modifier.weight(1f), fontSize = 13.sp, maxLines = 2, overflow = TextOverflow.Ellipsis)
                        TextButton({ reviewing_term = true }, Modifier.testTag("$panel.learnTerm")) { Text(stringResource(R.string.add_word)) }
                        IconButton({ learn = null }, Modifier.testTag("$panel.dismissTerm")) {
                            Icon(Icons.Outlined.Close, stringResource(R.string.close), Modifier.size(17.dp))
                        }
                    }
                }
                SentReceipts(entry)
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        ResultAction("$panel.copy", R.string.copy, Icons.Outlined.ContentCopy) { context.copy_text(entry.copy_text) }
                        if (from_history || entry.feature == Feature.TRANSCRIBE) {
                            val tag = if (from_history) "history.detail.generateSummary" else "voice.result.summarize"
                            ResultAction(tag, R.string.summarize, Icons.Outlined.Description, workspace.summarizing != entry.id) {
                                workspace.summarize(listOf(entry))
                            }
                        }
                        ResultAction("$panel.edit", R.string.edit, Icons.Outlined.Edit) { editing = true }
                        ResultAction("$panel.send", R.string.send, Icons.AutoMirrored.Outlined.Send) { sending = true }
                    }
                    Options("$panel.more", listOf(
                        R.string.share to "$panel.share", R.string.translate to "$panel.translate", R.string.rewrite to "$panel.rewrite",
                        R.string.export_text to "$panel.export.text", R.string.export_json to "$panel.export.json",
                    ) + if (from_history) listOf(R.string.reprocess to "history.detail.reprocess", R.string.remove to "history.detail.delete") else emptyList()) { choice ->
                        when (choice) {
                            R.string.share -> context.share_text(entry.copy_text)
                            R.string.translate -> workspace.switch_mode(Feature.TRANSLATE, entry.text)
                            R.string.rewrite -> workspace.switch_mode(Feature.REWRITE, entry.text)
                            R.string.export_text -> export(Export.TEXT)
                            R.string.export_json -> export(Export.JSON)
                            R.string.reprocess -> processing = Reprocess.TEXT
                            R.string.remove -> remove_audio = false
                        }
                    }
                }
                if (entry.feature == Feature.REWRITE) TextButton({
                    if (from_history) workspace.open(Feature.REWRITE, entry.text) else workspace.refine()
                }, Modifier.testTag("$panel.refine")) { Text(stringResource(R.string.refine)) }
                if (entry.original.isNotBlank() && entry.original != entry.text) {
                    Divider()
                    TextButton({ original = !original }, Modifier.testTag("$panel.showOriginal")) {
                        Text(stringResource(if (entry.feature == Feature.TRANSCRIBE) R.string.original else R.string.source_text) + if (original) "  −" else "  +")
                    }
                    if (original) SelectionContainer { Text(entry.original, Modifier.testTag("$panel.original"), lineHeight = 24.sp) }
                }
                if (settings.show_timings) Caption("${entry.model} · ${stringResource(R.string.timing, entry.elapsed_ms / 1000.0)}")
            }
        }
    }
    if (from_history && (settings.developer || settings.diagnostics) && (entry.spoken_input || entry.audio.isNotBlank())) {
        RecordingDiagnostics(entry)
    }
    if (workspace.summarizing == entry.id) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Caption(stringResource(R.string.summarizing), Modifier.weight(1f).testTag("meeting.autoSummary"))
            TextButton(workspace::cancel_summary, Modifier.testTag("meeting.autoCancel")) { Text(stringResource(R.string.cancel)) }
        }
        if (workspace.summary_draft.isNotBlank()) Text(workspace.summary_draft, Modifier.testTag("meeting.autoDraft"), lineHeight = 24.sp)
    } else if (workspace.summary_failed == entry.id) Caption(stringResource(R.string.auto_summary_failed))
    if (summaries.isNotEmpty()) Group(R.string.summary) {
        for (summary in summaries) {
            Line(summary.text.take(76), Modifier.testTag("history.summary.${summary.id}")) {
                workspace.open_linked_entry(summary.id)
            }
        }
    }
    if (entry.meeting.multiple) Group(R.string.transcript) { SpeakerTranscript(workspace, entry) }
    if (entry.notes.isNotBlank()) Group(R.string.notes) {
        SelectionContainer { Text(entry.notes, Modifier.testTag("$panel.notes").padding(16.dp), lineHeight = 23.sp) }
    }
    if (entry.audio.isNotEmpty()) {
        Playback(entry, { export(Export.RECORDING) }, { remove_audio = true }) {
            if (entry.unfinished) workspace.retry(entry) else processing = Reprocess.AUDIO
        }
    }
    processing?.let { mode -> ReprocessDialog(workspace, listOf(entry), mode) { processing = null } }
    remove_audio?.let { only ->
        DeleteEntries(workspace, listOf(entry), if (only) Deletion.AUDIO else Deletion.SELECTED, { remove_audio = null })
    }
    if (reviewing_term) learn?.let { term ->
        TermDialog(workspace.app, settings, false, term, null) { reviewing_term = false; learn = null }
    }
    if (sending) SendNote(workspace, settings, entry, ContentScope.TRANSCRIPT) { sending = false }
}

internal class RecordingPlayback {
    private var player: MediaPlayer? = null
    var playing by mutableStateOf<String?>(null)
        private set

    fun stop() {
        val active = player
        player = null
        playing = null
        active?.release()
    }

    suspend fun toggle(context: Context, entry: Entry) {
        val same = playing == entry.id
        stop()
        if (same) return
        context.file_action {
            val audio = MediaPlayer()
            player = audio
            playing = entry.id
            try {
                audio.setDataSource(context.voxt.history.audio(entry.audio).absolutePath)
                audio.setOnPreparedListener { if (it === player) it.start() }
                audio.setOnCompletionListener { if (it === player) stop() }
                audio.setOnErrorListener { current, _, _ -> if (current === player) stop(); true }
                audio.prepareAsync()
            } catch (failure: Exception) {
                stop()
                throw failure
            }
        }
    }
}

@Composable
internal fun remember_playback(): RecordingPlayback {
    val playback = remember { RecordingPlayback() }
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    DisposableEffect(lifecycle, playback) {
        val observer = LifecycleEventObserver { _, event -> if (event == Lifecycle.Event.ON_STOP) playback.stop() }
        lifecycle.addObserver(observer)
        onDispose { lifecycle.removeObserver(observer); playback.stop() }
    }
    return playback
}

@Composable
private fun Playback(entry: Entry, export: () -> Unit, remove: () -> Unit, retry: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val playback = remember_playback()
    val playing = playback.playing == entry.id
    Group(R.string.recording) {
        Line(stringResource(if (playing) R.string.stop_playback else R.string.play), value = stringResource(R.string.seconds, entry.duration_seconds),
            modifier = Modifier.testTag(if (playing) "recording.stop" else "recording.play")) {
            scope.launch { playback.toggle(context, entry) }
        }
        Divider()
        Line(stringResource(if (entry.unfinished) R.string.retry else R.string.retranscribe), modifier = Modifier.testTag("recording.retranscribe")) { playback.stop(); retry() }
        Divider()
        Line(stringResource(R.string.save_audio_file), modifier = Modifier.testTag("recording.export"), action = export)
        if (!entry.unfinished) {
            Divider()
            Line(stringResource(R.string.delete_audio), modifier = Modifier.testTag("recording.delete")) { playback.stop(); remove() }
        }
    }
    Spacer(Modifier.size(12.dp))
}
