package org.sglang.voxt

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ContentCopy
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.Description
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.launch

@Composable
internal fun HistoryActions(chosen: List<Entry>, completed: List<Entry>, summaries: Boolean, select: (Int) -> Unit) {
    val summarize = if (summaries || completed.size > 1) R.string.combine else R.string.summarize
    val options = buildList {
        if (completed.isNotEmpty()) add(R.string.ask_history to "history.batch.ask")
        if (completed.isNotEmpty() || chosen.any { it.audio.isNotEmpty() }) add(R.string.export_history to "history.batch.export")
        if (chosen.any(Reprocess.AUDIO::accepts)) add(R.string.retranscribe to "history.batch.retranscribe")
        if (chosen.any(Reprocess.TEXT::accepts)) add(R.string.reprocess to "history.batch.reprocess")
        if (!summaries) add(R.string.delete_all to "history.batch.clearAll")
    }
    Row(Modifier.fillMaxWidth().padding(vertical = 6.dp).background(MaterialTheme.colorScheme.surface, RoundedCornerShape(24.dp)),
        verticalAlignment = Alignment.CenterVertically) {
        NavigationBarItem(false, { select(R.string.copy) }, { Icon(Icons.Outlined.ContentCopy, null) },
            Modifier.testTag("history.batch.copy"), enabled = completed.isNotEmpty(),
            label = { Text(stringResource(R.string.copy), maxLines = 1, overflow = TextOverflow.Ellipsis) })
        NavigationBarItem(false, { select(summarize) }, { Icon(Icons.Outlined.Description, null) },
            Modifier.testTag("history.batch.combine"), enabled = completed.size >= if (summaries) 2 else 1,
            label = { Text(stringResource(summarize), maxLines = 1, overflow = TextOverflow.Ellipsis) })
        if (options.isNotEmpty()) Options("history.batch.more", options, select)
        NavigationBarItem(false, { select(R.string.remove) }, { Icon(Icons.Outlined.DeleteOutline, null) },
            Modifier.testTag("history.batch.delete"), enabled = chosen.isNotEmpty(),
            label = { Text(stringResource(R.string.remove), maxLines = 1, overflow = TextOverflow.Ellipsis) })
    }
}

internal enum class Deletion { SELECTED, AUDIO, HISTORY, RESET }

@Composable
internal fun DeleteEntries(workspace: Workspace, entries: List<Entry>, mode: Deletion, dismiss: () -> Unit, done: () -> Unit = {}) {
    val context = LocalContext.current
    // A new recording may arrive while the confirmation is open. Only remove reviewed entries.
    val reviewed = remember(mode) { entries }
    val ids = reviewed.map { it.id }.toSet()
    var confirmed by remember(mode) { mutableStateOf(false) }
    val reset = mode == Deletion.RESET
    val clear = mode == Deletion.HISTORY
    val audio_only = mode == Deletion.AUDIO
    if (!confirmed && (reset || clear)) {
        val warning = if (reset) stringResource(R.string.reset_counts_confirm) else stringResource(R.string.clear_history_review, ids.size)
        Confirm(warning, R.string.continue_action, dismiss, close_on_accept = false) { confirmed = true }
        return
    }
    val message = when {
        reset -> stringResource(R.string.reset_final)
        clear -> stringResource(R.string.clear_history_final, ids.size)
        audio_only -> stringResource(R.string.delete_audio_confirm)
        reviewed.all { it.feature == Feature.SUMMARY } -> stringResource(R.string.delete_summaries, ids.size)
        else -> stringResource(R.string.delete_confirm, ids.size)
    }
    Confirm(message, if (clear) R.string.delete_all else R.string.remove, dismiss) {
        workspace.app.scope.launch {
            context.file_action(if (reset) R.string.reset_complete else null) {
                workspace.app.history.remove(ids, audio_only, reset)
                if (reset) workspace.app.diagnostics.clear()
                if (reset || clear || workspace.summarizing in ids) workspace.cancel_summary()
                if (reset || clear || workspace.voice.completed?.id in ids || workspace.voice.retry?.id in ids) {
                    if (workspace.voice.phase == Phase.READY) workspace.dictation.cancel()
                }
                workspace.draft = workspace.draft.after_deletion(ids, mode) ?: Draft()
                workspace.cleared = workspace.cleared?.after_deletion(ids, mode)
                if (reset || clear) workspace.detail = null
                else if (!audio_only && workspace.detail in ids) workspace.back_from_detail()
                done()
            }
        }
    }
}

private fun Draft.after_deletion(ids: Set<String>, mode: Deletion): Draft? = when {
    mode == Deletion.RESET -> null
    mode == Deletion.AUDIO -> if (result != null && result.id in ids) copy(result = result.copy(audio = "")) else this
    mode == Deletion.HISTORY && (result != null || request.feature == Feature.SUMMARY) -> null
    result?.id in ids || request.sources.any { it in ids } || result?.summary?.sources?.any { it in ids } == true -> null
    else -> this
}
