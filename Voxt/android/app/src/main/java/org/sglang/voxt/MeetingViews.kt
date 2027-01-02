package org.sglang.voxt

import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ArrowDownward
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.derivedStateOf
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.SpanStyle
import androidx.compose.ui.text.buildAnnotatedString
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.withStyle
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.launch

@Composable
internal fun LiveSpeakers(meeting: Meeting) {
    val colors = MaterialTheme.colorScheme
    val scroll = rememberScrollState()
    val scope = rememberCoroutineScope()
    val reviewing by remember(scroll) { derivedStateOf { scroll.value > 0 } }
    val text = remember(meeting, colors) {
        buildAnnotatedString {
            for ((index, turn) in meeting.turns.withIndex()) {
                if (index > 0) append('\n')
                val first = turn.speaker == meeting.speakers.first()
                withStyle(SpanStyle(color = if (first) colors.onPrimary else colors.onSurface,
                    background = if (first) colors.primary else colors.surfaceVariant, fontSize = 13.sp, fontWeight = FontWeight.SemiBold)) {
                    append(" ${turn.speaker} ")
                }
                withStyle(SpanStyle(color = colors.onSurfaceVariant, fontSize = 13.sp)) { append("  ${turn.timestamp}\n") }
                append(turn.text)
            }
        }
    }
    Caption(stringResource(R.string.preview_speakers, meeting.speakers.size), Modifier.testTag("voice.live.speakerCount"))
    Box(Modifier.fillMaxWidth()) {
        Text(text, Modifier.fillMaxWidth().heightIn(max = 280.dp).testTag("voice.partial")
            .verticalScroll(scroll, reverseScrolling = true), lineHeight = 24.sp)
        if (reviewing) {
            FilledTonalIconButton({ scope.launch { scroll.animateScrollTo(0) } },
                Modifier.align(Alignment.BottomEnd).testTag("voice.live.jump")) {
                Icon(Icons.Outlined.ArrowDownward, stringResource(R.string.jump_to_live))
            }
        }
    }
}

@Composable
internal fun SpeakerTranscript(workspace: Workspace, entry: Entry) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val meeting = entry.meeting
    var speaker by rememberSaveable(entry.id) { mutableStateOf<String?>(null) }
    Column(Modifier.fillMaxWidth().testTag("meeting.transcript.body")) {
        Caption(stringResource(R.string.speaker_count, meeting.speakers.size), Modifier.padding(horizontal = 8.dp))
        if (meeting.speakers.any { '·' in it }) Caption(stringResource(R.string.speaker_window_hint))
        for ((index, turn) in meeting.turns.withIndex()) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton({ speaker = turn.speaker }, Modifier.testTag("meeting.speaker.$index")) {
                    Text(meeting.label(turn.speaker))
                }
                Caption(turn.timestamp)
            }
            SelectionContainer { Text(turn.text, Modifier.padding(horizontal = 8.dp).testTag("meeting.turn.$index"), lineHeight = 23.sp) }
        }
    }
    speaker?.let { chosen ->
        var name by rememberSaveable(chosen) { mutableStateOf(meeting.label(chosen)) }
        AlertDialog(onDismissRequest = { speaker = null }, modifier = Modifier.expose_test_tags(),
            title = { Text(stringResource(R.string.rename_speaker)) }, text = {
                Column {
                    OutlinedTextField(name, { name = it.take(MAX_SPEAKER_LENGTH) }, Modifier.testTag("meeting.speaker.nameInput"),
                        singleLine = true, label = { Text(stringResource(R.string.speaker_name)) })
                    Caption(stringResource(R.string.rename_speaker_hint), Modifier.padding(top = 10.dp))
                }
            }, confirmButton = {
                TextButton({
                    scope.launch {
                        context.file_action {
                            val updated = entry.copy(meeting = meeting.renamed(chosen, name))
                            workspace.update_entry(updated)
                            speaker = null
                        }
                    }
                }, Modifier.testTag("meeting.speaker.save"), enabled = name.isNotBlank() && name.none(Char::isISOControl)) {
                    Text(stringResource(R.string.save))
                }
            }, dismissButton = { TextButton({ speaker = null }, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    }
}
