package org.sglang.voxt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp

@Composable
internal fun Vocabulary(app: Voxt, settings: Preferences, snippet: Boolean) {
    var selected by remember { mutableStateOf<Term?>(null) }
    var search by rememberSaveable { mutableStateOf("") }
    Search("dictionary.search", search, R.string.search) { search = it }
    val terms = if (snippet) settings.snippets else settings.words
    val groups = if (snippet) terms.map { listOf(it) } else terms.groupBy { it.written }.values.toList()
    Group {
        if (!snippet) {
            Toggle("dictionary.enabled", R.string.use_dictionary, settings.vocabulary) { app.save(settings.copy(vocabulary = it)) }
            Divider()
        }
        for ((index, group) in groups.withIndex()) {
            if (group.none { it.spoken.contains(search, true) || it.written.contains(search, true) }) continue
            val term = group.first()
            val tag = if (snippet) "dictionary.snippet.$index" else "dictionary.term.$index"
            val aliases = group.filter { it.spoken != it.written }.joinToString(", ") { it.spoken }
            Line(if (snippet) term.spoken else term.written, Modifier.testTag(tag), value = if (snippet) term.written else aliases) {
                selected = term
            }
            Divider()
        }
        if (terms.size < 1000) Line(stringResource(if (snippet) R.string.add_snippet else R.string.add_word),
            modifier = Modifier.testTag(if (snippet) "dictionary.addSnippet" else "dictionary.addTerm")) {
            selected = Term("", "")
        }
    }
    Caption(stringResource(if (snippet) R.string.snippets_hint else R.string.dictionary_hint))
    if (!snippet) Group {
        Toggle("dictionary.advancedToggle", R.string.advanced_dictionary, settings.advanced_dictionary, R.string.advanced_hint) {
            app.save(settings.copy(advanced_dictionary = it))
        }
    }
    if (!snippet && settings.advanced_dictionary) {
        OutlinedTextField(settings.speech_context, { app.save(settings.copy(speech_context = it.take(MAX_SPEECH_CONTEXT_CHARACTERS))) },
            Modifier.testTag("dictionary.speechContext").fillMaxWidth(), label = { Text(stringResource(R.string.speech_context)) }, minLines = 2, maxLines = 5)
        Caption(stringResource(R.string.speech_context_hint))
        OutlinedTextField(settings.cleanup_rules, { app.save(settings.copy(cleanup_rules = it.take(MAX_CLEANUP_RULE_CHARACTERS))) },
            Modifier.testTag("dictionary.cleanupRules").fillMaxWidth(), label = { Text(stringResource(R.string.cleanup_rules)) }, minLines = 2, maxLines = 5)
        Caption(stringResource(R.string.cleanup_rules_hint))
    }
    selected?.let { term -> TermDialog(app, settings, snippet, term, term.takeIf { it.spoken.isNotEmpty() }) { selected = null } }
}

@Composable
internal fun TermDialog(app: Voxt, settings: Preferences, snippet: Boolean, term: Term, existing: Term?, dismiss: () -> Unit) {
    val terms = if (snippet) settings.snippets else settings.words
    val group = terms.filter { if (snippet) it == existing else it.written == existing?.written }
    var spoken by rememberSaveable { mutableStateOf(if (snippet || existing == null) term.spoken else
        group.filter { it.spoken != it.written }.joinToString(", ") { it.spoken }) }
    var written by rememberSaveable { mutableStateOf(term.written) }
    var remove by remember { mutableStateOf(false) }
    val remaining = terms - group.toSet()
    val aliases = if (snippet) listOf(spoken.trim()) else spoken.split(',', '，', '\n').map(String::trim)
        .filter(String::isNotEmpty).distinctBy { it.lowercase() }.ifEmpty { listOf(written.trim()) }
    val triggers = aliases.map { it.lowercase() }.toSet()
    val trigger = spoken.trigger_key()
    val duplicate = remaining.any { if (snippet) it.spoken.trigger_key() == trigger else it.spoken.lowercase() in triggers }
    val valid_trigger = !snippet || trigger.valid_trigger() || existing != null && existing.spoken == spoken
    val valid = valid_trigger && !duplicate && written.isNotBlank() && aliases.all { it.length in 1..100 } && remaining.size + aliases.size <= 1000
    fun save(updated: List<Term>) {
        app.save(if (snippet) settings.copy(snippets = updated) else settings.copy(words = updated))
        dismiss()
    }
    val title = when {
        existing != null -> R.string.edit
        term.spoken.isNotBlank() -> R.string.new_term
        snippet -> R.string.add_snippet
        else -> R.string.add_word
    }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(title)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                if (snippet) OutlinedTextField(spoken, { spoken = it.take(MAX_TRIGGER_LENGTH) }, Modifier.testTag("dictionary.sheet.aliases").fillMaxWidth(), singleLine = true,
                    label = { Text(stringResource(R.string.trigger)) })
                OutlinedTextField(written, { written = it.take(if (snippet) MAX_SNIPPET_LENGTH else 100) }, Modifier.testTag("dictionary.sheet.term").fillMaxWidth(),
                    maxLines = if (snippet) 6 else 2, label = { Text(stringResource(if (snippet) R.string.expansion else R.string.written)) })
                if (!snippet) OutlinedTextField(spoken, { spoken = it }, Modifier.testTag("dictionary.sheet.aliases").fillMaxWidth(), maxLines = 4,
                    label = { Text(stringResource(R.string.spoken)) })
                if (duplicate) Caption(stringResource(R.string.duplicate))
                else if (!valid_trigger && spoken.isNotEmpty()) Caption(stringResource(R.string.short_trigger))
                else if (!valid && written.isNotBlank() && !snippet) Caption(stringResource(R.string.alias_limit))
                if (existing != null) TextButton({ remove = true }, Modifier.testTag("dictionary.sheet.delete")) { Text(stringResource(R.string.remove)) }
            }
        }, confirmButton = {
            TextButton({
                save(remaining + aliases.map { Term(it, written.trim()) })
            }, Modifier.testTag("dictionary.sheet.save"), enabled = valid) {
                Text(stringResource(R.string.save))
            }
        }, dismissButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    if (remove && existing != null) Confirm(stringResource(R.string.remove_term), R.string.remove, { remove = false }) { save(remaining) }
}
