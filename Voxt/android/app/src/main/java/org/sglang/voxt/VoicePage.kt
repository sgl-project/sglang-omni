package org.sglang.voxt

import android.content.ClipboardManager
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.selectable
import androidx.compose.foundation.selection.selectableGroup
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.KeyboardArrowRight
import androidx.compose.material.icons.automirrored.outlined.Send
import androidx.compose.material.icons.outlined.BookmarkBorder
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.EditNote
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Stop
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.OutlinedTextFieldDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.FocusRequester
import androidx.compose.ui.focus.focusRequester
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.sqrt

@Composable
internal fun VoicePage(workspace: Workspace, settings: Preferences, history: List<Entry>, record: () -> Unit) {
    val voice = workspace.voice
    val draft = workspace.draft
    val latest = history.firstOrNull { it.feature != Feature.SUMMARY }
    val linked = remember(history) { history.summary_counts() }
    val feature = draft.request.feature
    val active = settings.for_session(feature)
    val needs_writer = feature != Feature.TRANSCRIBE && active.language_choice == null
    val needs_speech = active.speech_choice == null && feature != Feature.SUMMARY
    val ready = voice.phase == Phase.READY
    var picker by remember { mutableStateOf<ServiceKind?>(null) }
    var adding by remember { mutableStateOf<ServiceAccount?>(null) }
    val focus = LocalFocusManager.current
    val view = LocalView.current
    val colors = MaterialTheme.colorScheme
    DisposableEffect(voice.recording) {
        view.keepScreenOn = voice.recording
        onDispose { view.keepScreenOn = false }
    }
    Column(Modifier.readable().fillMaxSize().padding(horizontal = 16.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Row(Modifier.fillMaxWidth().heightIn(min = 58.dp), verticalAlignment = Alignment.CenterVertically) {
            if (ready) {
                Row(Modifier.weight(1f).padding(end = 6.dp).clip(CircleShape).background(colors.surface),
                    verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.Center) {
                    Text(active.speech_choice?.model ?: stringResource(R.string.speech_models),
                        Modifier.testTag("voice.pipeline.speech").weight(1.1f).clickable { picker = ServiceKind.SPEECH }.padding(vertical = 13.dp),
                        textAlign = TextAlign.Center, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    Caption("→")
                    val plain = !active.cleanup && feature == Feature.TRANSCRIBE && active.language_choice != null
                    Text(when {
                        plain -> stringResource(R.string.raw_transcript)
                        active.language_choice == null -> stringResource(R.string.language_models)
                        else -> active.language_name()
                    },
                        Modifier.testTag("voice.pipeline.language").weight(1f).clickable { picker = ServiceKind.LANGUAGE }.padding(vertical = 13.dp),
                        color = colors.onSurfaceVariant, textAlign = TextAlign.Center, fontSize = 12.sp,
                        maxLines = 1, overflow = TextOverflow.Ellipsis)
                }
                val has_draft = draft.result != null || draft.request.source.isNotEmpty() || draft.request.instruction.isNotEmpty()
                if (voice.retry_stage != null || has_draft) {
                    TextButton({
                        focus.clearFocus()
                        workspace.open(if (feature == Feature.SUMMARY) Feature.TRANSCRIBE else feature)
                        if (has_draft) workspace.cleared = draft
                    }, Modifier.testTag("voice.clear")) { Text(stringResource(R.string.clear)) }
                } else Options("voice.more", buildList {
                    add(R.string.summarize_today to "voice.feature.today")
                    add(R.string.ask_recent to "voice.feature.ask")
                    if (!needs_speech && feature == Feature.TRANSCRIBE) add(R.string.demo to "voice.feature.demo")
                    add(R.string.keyboard to "voice.feature.keyboard")
                }) { choice ->
                    when (choice) {
                        R.string.summarize_today -> workspace.recording_review = RecordingReview.TODAY
                        R.string.ask_recent -> workspace.recording_review = RecordingReview.RECENT
                        R.string.demo -> workspace.run(demo = true)
                        R.string.keyboard -> { workspace.tab = Tab.SETTINGS; workspace.section = Section.KEYBOARD }
                    }
                }
            } else {
                Text("Voxt", fontWeight = FontWeight.SemiBold, fontSize = 19.sp, modifier = Modifier.weight(1f))
                TextButton(workspace.dictation::request_cancel, Modifier.testTag("voice.cancel")) {
                    Text(stringResource(if (voice.confirming_discard) R.string.discard_question else R.string.cancel))
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(top = 4.dp, bottom = 10.dp).selectableGroup()
            .background(colors.surfaceVariant, CircleShape).padding(3.dp)) {
            for (mode in listOf(Feature.TRANSCRIBE, Feature.TRANSLATE, Feature.REWRITE)) {
                val selected = mode == feature || mode == Feature.TRANSCRIBE && feature == Feature.SUMMARY
                Box(Modifier.weight(1f).heightIn(min = 40.dp).clip(CircleShape)
                    .then(if (selected) Modifier.background(colors.surface) else Modifier)
                    .testTag("voice.feature.${mode.name.lowercase()}")
                    .selectable(selected, enabled = ready, role = Role.Tab) {
                        focus.clearFocus()
                        workspace.switch_mode(mode)
                    }, contentAlignment = Alignment.Center) {
                    Text(stringResource(mode.title), fontSize = 14.sp, maxLines = 1, overflow = TextOverflow.Ellipsis,
                        fontWeight = if (selected) FontWeight.SemiBold else FontWeight.Medium,
                        color = if (selected) colors.onSurface else colors.onSurfaceVariant)
                }
            }
        }
        BoxWithConstraints(Modifier.weight(1f).fillMaxWidth()) {
            val inset = minOf(136.dp, maxHeight / 4)
            key(draft.result?.id, feature, ready) {
                Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(vertical = 10.dp),
                    horizontalAlignment = Alignment.CenterHorizontally) {
                    if (ready && voice.status !in listOf(R.string.ready, R.string.finished)) {
                        Caption(stringResource(voice.status), Modifier.testTag("voice.notice").padding(vertical = 8.dp))
                    }
                    if (ready && workspace.recording_shortcut) {
                        Caption(stringResource(R.string.review_recording), Modifier.testTag("voice.shortcut.hint").padding(vertical = 8.dp))
                    }
                    if (ready) workspace.cleared?.let { saved ->
                        TextButton({ workspace.draft = saved; workspace.cleared = null }, Modifier.testTag("voice.undo")) {
                            Text("${stringResource(R.string.cleared)} · ${stringResource(R.string.undo)}")
                        }
                    }
                    if (ready && feature == Feature.REWRITE && draft.request.conversation.isNotEmpty()) {
                        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                            Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                                for ((index, turn) in draft.request.conversation.withIndex()) {
                                    Caption("${index + 1}. ${turn.question}", Modifier.testTag("voice.rewrite.turn.$index"))
                                }
                            }
                            TextButton({ workspace.open(Feature.REWRITE) }, Modifier.testTag("voice.rewrite.new")) {
                                Text(stringResource(R.string.new_conversation))
                            }
                        }
                    }
                    when {
                        voice.recording -> {
                            Group {
                                Column(Modifier.fillMaxWidth().padding(16.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                                    Row(verticalAlignment = Alignment.CenterVertically) {
                                        Text(stringResource(if (voice.phase == Phase.PAUSED) R.string.pause else R.string.recording_now),
                                            Modifier.weight(1f), fontWeight = FontWeight.SemiBold)
                                        Caption(active.speech_label())
                                    }
                                    val preview = voice.speaker_preview
                                    if (preview != null) {
                                        LiveSpeakers(preview)
                                    } else {
                                        val hint = if (settings.live_preview) R.string.preview_pending else R.string.transcribe_after_stop
                                        Text(voice.transcript.ifBlank { stringResource(hint) }, Modifier.testTag("voice.partial").fillMaxWidth(),
                                            lineHeight = 24.sp, textAlign = TextAlign.Center)
                                    }
                                }
                            }
                            if (feature == Feature.TRANSCRIBE) LiveNotes(voice, workspace.dictation)
                        }
                        !ready && voice.summary_draft.isNotBlank() -> {
                            Caption(stringResource(R.string.summarizing))
                            Text(voice.summary_draft, Modifier.testTag("meeting.draft").fillMaxWidth().padding(16.dp), lineHeight = 27.sp, fontSize = 18.sp)
                        }
                        !ready -> {
                            Spacer(Modifier.height(inset))
                            Text(voice.transcript.ifBlank { stringResource(feature.title) }, Modifier.testTag("voice.partial"), fontSize = 21.sp,
                                lineHeight = 31.sp, textAlign = TextAlign.Center)
                        }
                        voice.retry_stage != null || feature == Feature.TRANSCRIBE && voice.transcript.isNotBlank() -> {
                            val context = LocalContext.current
                            val cleanup = voice.retry_stage == RetryStage.CLEANUP
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                if (voice.retry_stage != null) Button(workspace.dictation::retry_request, Modifier.testTag("voice.retry")) {
                                    Text(stringResource(if (cleanup) R.string.keyboard_repolish else R.string.retry))
                                }
                                if (cleanup) TextButton(workspace.dictation::use_raw_now, Modifier.testTag("voice.useRaw")) {
                                    Text(stringResource(R.string.use_raw_now))
                                }
                            }
                            if (voice.transcript.isNotBlank()) {
                                val label = if (voice.retry_stage == RetryStage.SPEECH) R.string.partial_transcript else R.string.raw_transcript
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Caption(stringResource(label), Modifier.weight(1f))
                                    TextButton({ context.copy_text(voice.transcript) }, Modifier.testTag("voice.copyPartial")) { Text(stringResource(R.string.copy)) }
                                }
                                Text(voice.transcript, Modifier.testTag("voice.partial").fillMaxWidth(), lineHeight = 24.sp)
                            }
                        }
                        draft.result != null -> EntryPanel(workspace, history.firstOrNull { it.id == draft.result.id } ?: draft.result,
                            settings, from_history = false)
                        feature == Feature.SUMMARY -> {
                            Group(R.string.transcript) { Text(draft.request.source, Modifier.padding(16.dp), lineHeight = 23.sp) }
                            Button({ workspace.run(typed = true) }, Modifier.testTag("meeting.retry")) { Text(stringResource(R.string.retry)) }
                        }
                        feature != Feature.TRANSCRIBE -> Composer(workspace, settings, needs_writer)
                        else -> {
                            if (latest != null && settings.save_history) Latest(workspace, settings, latest, linked[latest.id] ?: 0)
                            else if (!needs_speech) {
                                Spacer(Modifier.height(inset))
                                Text(stringResource(R.string.ready_title), fontSize = 19.sp, fontWeight = FontWeight.SemiBold)
                                Caption(stringResource(R.string.ready_hint), Modifier.padding(top = 8.dp))
                            } else {
                                Spacer(Modifier.height(inset))
                                Icon(Icons.Outlined.Mic, null, Modifier.size(42.dp))
                                Text(stringResource(R.string.connect_title), Modifier.padding(top = 16.dp), fontSize = 21.sp, fontWeight = FontWeight.SemiBold)
                                Text(stringResource(R.string.intro), Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                                    color = colors.onSurfaceVariant, fontSize = 15.sp, lineHeight = 22.sp, textAlign = TextAlign.Center)
                            }
                        }
                    }
                }
            }
        }
        if (ready && (needs_writer || needs_speech)) {
            val missing = if (needs_writer) ServiceKind.LANGUAGE else ServiceKind.SPEECH
            if (settings.accounts.any { it.models(missing).isNotEmpty() }) {
                Caption(stringResource(if (needs_writer) R.string.writing_required else R.string.recording_model_required), Modifier.testTag("voice.serviceRequired"))
                Button({ picker = missing }, Modifier.testTag("voice.chooseService").padding(vertical = 12.dp)) {
                    Text(stringResource(if (needs_writer) R.string.language_models else R.string.speech_models))
                }
            } else {
                if (feature != Feature.TRANSCRIBE || latest != null) {
                    Caption(stringResource(if (needs_writer) R.string.writing_required else R.string.recording_model_required), Modifier.testTag("voice.serviceRequired"))
                }
                Button({ adding = google_account() }, Modifier.testTag("voice.google").padding(top = 10.dp).heightIn(min = 50.dp).widthIn(min = 238.dp)) {
                    Text(stringResource(R.string.connect_google), fontWeight = FontWeight.SemiBold)
                }
                TextButton({ adding = ServiceAccount() }, Modifier.testTag("voice.custom")) { Text(stringResource(R.string.connect_custom)) }
            }
        } else if (feature != Feature.SUMMARY || !ready) {
            VoiceStage(voice, feature, workspace.dictation) {
                focus.clearFocus()
                if (draft.result != null && feature == Feature.REWRITE) workspace.refine()
                record()
            }
        } else TextButton({ workspace.open(Feature.TRANSCRIBE) }, Modifier.testTag("voice.new")) { Text(stringResource(R.string.new_conversation)) }
    }
    picker?.let { model -> ModelPicker(workspace, settings, model, in_app = true) { picker = null } }
    adding?.let { account -> ProviderDialog(workspace.app, account) { adding = null } }
}

@Composable
private fun LiveNotes(state: VoiceState, dictation: Dictation) {
    val focus = remember { FocusRequester() }
    val bookmark = stringResource(R.string.bookmark_saved)
    var editing by remember { mutableStateOf(false) }
    var note by remember { mutableStateOf("") }
    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        TextButton({ dictation.add_note(bookmark, bookmark = true) }, Modifier.testTag("voice.live.bookmark")) {
            Icon(Icons.Outlined.BookmarkBorder, null, Modifier.size(17.dp))
            Text(stringResource(R.string.bookmark) + if (state.bookmarks == 0) "" else " (${state.bookmarks})")
        }
        TextButton({ editing = !editing }, Modifier.testTag("voice.live.addNote")) {
            Icon(Icons.Outlined.EditNote, null, Modifier.size(19.dp))
            Text(stringResource(R.string.add_note))
        }
    }
    if (editing) {
        LaunchedEffect(Unit) { focus.requestFocus() }
        Row(Modifier.padding(bottom = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(note, { note = it.take(500) }, Modifier.testTag("voice.live.noteInput").weight(1f).focusRequester(focus),
                placeholder = { Text(stringResource(R.string.note_placeholder)) }, singleLine = true, shape = RoundedCornerShape(14.dp))
            TextButton({ dictation.add_note(note); editing = false; note = "" }, Modifier.testTag("voice.live.saveNote"), enabled = note.isNotBlank()) {
                Text(stringResource(R.string.save))
            }
        }
    }
    if (state.notes.isNotEmpty()) Group { Text(state.notes, Modifier.testTag("voice.live.notes").padding(14.dp), lineHeight = 22.sp) }
}

@Composable
private fun Latest(workspace: Workspace, settings: Preferences, latest: Entry, summaries: Int) {
    val context = LocalContext.current
    var sending by remember(latest.id) { mutableStateOf(false) }
    if (sending) SendNote(workspace, settings, latest, ContentScope.TRANSCRIPT) { sending = false }
    Group {
        Column(Modifier.testTag("voice.latestRow").fillMaxWidth().clickable { workspace.detail = latest.id; workspace.tab = Tab.HISTORY }
            .padding(start = 16.dp, end = 12.dp, bottom = 16.dp, top = 4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(stringResource(R.string.latest), fontSize = 14.sp, fontWeight = FontWeight.SemiBold)
                Caption(listOfNotNull(summary_count(summaries), recording_time(latest.created),
                    latest.duration_seconds.takeIf { it > 0 }?.let { stringResource(R.string.seconds, it) }).joinToString(" · "),
                    Modifier.weight(1f).padding(start = 10.dp))
                if (latest.unfinished) {
                    if (latest.audio.isNotEmpty()) TextButton({ workspace.retry(latest) }, Modifier.testTag("voice.latestRetry")) { Text(stringResource(R.string.retry)) }
                    else Caption(stringResource(R.string.audio_missing))
                } else {
                    if (settings.connectors.isNotEmpty()) {
                        IconButton({ sending = true }, Modifier.testTag("voice.latestSend")) {
                            Icon(Icons.AutoMirrored.Outlined.Send, stringResource(R.string.send), Modifier.size(18.dp))
                        }
                    }
                    TextButton({ context.copy_text(latest.copy_text) }, Modifier.testTag("voice.latestCopy")) {
                        Icon(Icons.Outlined.ContentCopy, null, Modifier.size(15.dp))
                        Text(stringResource(R.string.copy), Modifier.padding(start = 4.dp))
                    }
                }
            }
            Text(if (latest.unfinished) stringResource(latest.reason) else latest.text, lineHeight = 24.sp, maxLines = 9,
                overflow = TextOverflow.Ellipsis, fontSize = 16.sp, modifier = Modifier.padding(bottom = 16.dp))
            androidx.compose.material3.HorizontalDivider(color = MaterialTheme.colorScheme.outlineVariant)
            Row(Modifier.fillMaxWidth().padding(top = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Caption(stringResource(R.string.view_details), Modifier.weight(1f))
                Icon(Icons.AutoMirrored.Outlined.KeyboardArrowRight, null, Modifier.size(17.dp), tint = MaterialTheme.colorScheme.onSurfaceVariant)
            }
        }
    }
}

@Composable
private fun Composer(workspace: Workspace, settings: Preferences, needs_writer: Boolean) {
    val draft = workspace.draft
    val request = draft.request
    val translate = request.feature == Feature.TRANSLATE
    val context = LocalContext.current
    val focus = LocalFocusManager.current
    val fieldColors = OutlinedTextFieldDefaults.colors(unfocusedBorderColor = MaterialTheme.colorScheme.outlineVariant,
        focusedBorderColor = MaterialTheme.colorScheme.onSurfaceVariant)
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(12.dp)) {
        if (translate) {
            LanguagePicker(workspace.app, settings, compact = true)
            if (settings.main_language.isNotBlank() && settings.main_language != settings.target) Caption(stringResource(R.string.reverse_translation))
        }
        Caption(stringResource(when {
            translate -> R.string.translate_hint
            request.conversation.isNotEmpty() -> R.string.refine
            else -> R.string.rewrite_hint
        }))
        OutlinedTextField(request.source, { workspace.draft = Draft(request.copy(source = it, conversation = emptyList())) },
            Modifier.testTag("voice.source").fillMaxWidth(), minLines = 4, maxLines = 9, shape = RoundedCornerShape(16.dp), colors = fieldColors,
            placeholder = { Text(stringResource(if (translate) R.string.translate_source else R.string.rewrite_source)) })
        if (!translate) {
            OutlinedTextField(request.instruction, { workspace.draft = draft.copy(request = request.copy(instruction = it.take(500))) },
                Modifier.testTag("voice.instruction").fillMaxWidth(), maxLines = 4, shape = RoundedCornerShape(16.dp), colors = fieldColors,
                label = { Text(stringResource(R.string.instruction)) }, placeholder = { Text(stringResource(R.string.rewrite_prompt)) })
        }
        Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
            TextButton({
                val clipboard = context.getSystemService(ClipboardManager::class.java)
                clipboard.primaryClip?.getItemAt(0)?.text?.let { workspace.draft = Draft(request.copy(source = it.toString(), conversation = emptyList())) }
            }, Modifier.testTag("voice.paste")) { Text(stringResource(R.string.paste)) }
            if (request.source.isNotEmpty()) TextButton({
                workspace.draft = Draft(request.copy(source = "", conversation = emptyList()))
            }, Modifier.testTag("voice.source.clear")) { Text(stringResource(R.string.clear)) }
            Spacer(Modifier.weight(1f))
            Button({ focus.clearFocus(); workspace.run(typed = true) },
                modifier = Modifier.testTag(if (translate) "voice.translate" else "voice.rewrite"),
                enabled = !needs_writer && (if (translate) request.source.isNotBlank() else request.instruction.isNotBlank())) {
                Text(stringResource(if (translate) R.string.translate_text else R.string.rewrite))
            }
        }
    }
}

@Composable
private fun VoiceStage(state: VoiceState, feature: Feature, dictation: Dictation, record: () -> Unit) {
    val colors = MaterialTheme.colorScheme
    val paused = state.phase == Phase.PAUSED
    val ready = state.phase == Phase.READY
    val compact = keyboard_visible()
    if (!ready) {
        val label = if (state.recording) state.recording_label(LocalContext.current)
            else stringResource(state.status)
        Caption(label, Modifier.testTag("voice.stage.${state.phase.name.lowercase()}").clip(CircleShape).background(colors.surface).padding(horizontal = 15.dp, vertical = 6.dp))
        val microphones = state.microphones
        if (state.recording && (microphones.active != null || microphones.inputs.isNotEmpty())) {
            val context = LocalContext.current
            var expanded by remember { mutableStateOf(false) }
            val multiple = microphones.inputs.size > 1
            Box {
                Row(Modifier.testTag("voice.micBadge").padding(top = 4.dp).clip(CircleShape).background(colors.surface)
                    .then(if (multiple) Modifier.clickable { expanded = true } else Modifier).padding(horizontal = 12.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically) {
                    Icon(Icons.Outlined.Mic, stringResource(R.string.microphone), Modifier.size(15.dp), tint = colors.onSurfaceVariant)
                    Text(microphones.active?.label(context) ?: stringResource(R.string.mic_auto), Modifier.padding(start = 4.dp).widthIn(max = 220.dp),
                        color = colors.onSurfaceVariant, fontSize = 12.sp, maxLines = 1, overflow = TextOverflow.Ellipsis)
                    if (multiple) Icon(Icons.Outlined.ExpandMore, null, Modifier.size(16.dp))
                }
                DropdownMenu(expanded && multiple, { expanded = false }) {
                    for (input in listOf(null) + microphones.inputs) {
                        val name = input?.label(context) ?: stringResource(R.string.mic_auto)
                        DropdownMenuItem(text = { Text(if (microphones.preferred == input?.id) "✓  $name" else name) },
                            onClick = { expanded = false; dictation.choose_microphone(input?.id) })
                    }
                }
            }
            if (microphones.unavailable) Caption(stringResource(R.string.mic_unavailable))
        }
    }
    Row(Modifier.padding(top = if (compact) 0.dp else 12.dp, bottom = if (compact) 4.dp else 20.dp),
        verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(12.dp)) {
        when {
            ready -> {
                val label = when (feature) {
                    Feature.TRANSLATE -> R.string.speak_translate
                    Feature.REWRITE -> R.string.speak_instruction
                    else -> R.string.start
                }
                Button(record, Modifier.testTag("voice.record").widthIn(min = 208.dp).heightIn(min = if (compact) 44.dp else 54.dp)) {
                    Icon(Icons.Outlined.Mic, null, Modifier.size(21.dp))
                    Text(stringResource(label), Modifier.padding(start = 8.dp), fontWeight = FontWeight.SemiBold, fontSize = 16.sp)
                }
            }
            state.recording -> {
                if (state.confirming_discard) {
                    TextButton(dictation::request_cancel, Modifier.testTag("voice.stage.discard").background(colors.surface, CircleShape)) {
                        Text(stringResource(R.string.discard_question))
                    }
                } else IconButton(dictation::request_cancel, Modifier.testTag("voice.stage.cancel").background(colors.surface, CircleShape)) {
                    Icon(Icons.Outlined.Close, stringResource(R.string.cancel))
                }
                Button(dictation::finish, Modifier.testTag("voice.record").widthIn(max = 196.dp).weight(1f, false).height(54.dp)) {
                    Canvas(Modifier.weight(1f).height(28.dp)) {
                        val width = size.width / 24f
                        repeat(24) { index ->
                            val level = state.levels.getOrNull(index + state.levels.size - 24) ?: 0f
                            val height = (0.13f + 0.87f * sqrt(level)) * size.height
                            drawRoundRect(colors.onPrimary.copy(alpha = 0.52f + 0.48f * sqrt(level)),
                                Offset(index * width, (size.height - height) / 2), Size(width * 0.58f, height), CornerRadius(width / 2))
                        }
                    }
                    Icon(Icons.Outlined.Stop, stringResource(R.string.stop), Modifier.padding(start = 10.dp))
                }
                IconButton(dictation::pause_or_resume, Modifier.testTag(if (paused) "voice.stage.resume" else "voice.stage.pause")
                    .background(colors.surface, CircleShape)) {
                    Icon(if (paused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                        stringResource(if (paused) R.string.resume else R.string.pause))
                }
            }
            state.can_use_raw -> {
                Button(dictation::use_raw_now, Modifier.testTag("voice.useRaw").heightIn(min = 52.dp)) {
                    Text(stringResource(R.string.use_raw_now))
                }
            }
            else -> {
                Box(Modifier.size(172.dp, 52.dp).clip(CircleShape).background(colors.primary), contentAlignment = Alignment.Center) {
                    CircularProgressIndicator(Modifier.size(24.dp), color = colors.onPrimary, strokeWidth = 2.dp)
                }
            }
        }
    }
}
