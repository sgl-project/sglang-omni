package org.sglang.voxt

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Icon
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

private const val VISIBLE_RECENT_MODELS = 4
private const val EXPANDED_ACCOUNT_LIMIT = 3

@Composable
internal fun Preferences.speech_label(): String = speech_choice?.model ?: stringResource(R.string.configure)

@Composable
internal fun show_online_models(settings: Preferences, kind: ServiceKind, selected: OnlineModel?, tag: String, query: String = "", choose: (OnlineModel) -> Unit): Boolean {
    val accounts = settings.accounts.filter { it.models(kind).isNotEmpty() }
    var collapsed by remember(accounts, kind) {
        mutableStateOf(if (accounts.size <= EXPANDED_ACCOUNT_LIMIT) emptySet() else accounts.map { it.id }.filterNot { it == selected?.account }.toSet())
    }
    var found = false
    for (account in accounts) {
        val models = account.models(kind)
        val grouped = query.isEmpty() && (accounts.size > 1 || models.size > 1)
        if (grouped) {
            val hidden = account.id in collapsed
            Row(Modifier.fillMaxWidth().testTag("$tag.group.${account.id}").clickable {
                collapsed = if (hidden) collapsed - account.id else collapsed + account.id
            }.padding(vertical = 12.dp), verticalAlignment = Alignment.CenterVertically) {
                Text("${account.name} (${models.size})", Modifier.weight(1f), fontWeight = FontWeight.Medium)
                Icon(if (hidden) Icons.Outlined.ExpandMore else Icons.Outlined.ExpandLess,
                    stringResource(if (hidden) R.string.expand_preview else R.string.collapse_preview))
            }
            if (hidden) continue
        }
        for (name in models) {
            if (!account.name.contains(query, true) && !name.contains(query, true)) continue
            found = true
            val choice = OnlineModel(account.id, name)
            Line(name, Modifier.testTag("$tag.${account.id}.$name"), value = if (grouped) "" else account.name,
                selected = choice == selected) { choose(choice) }
        }
    }
    return found
}

@Composable
internal fun ModelPicker(workspace: Workspace, settings: Preferences, model: ServiceKind, in_app: Boolean = false, close: () -> Unit) {
    val app = workspace.app
    val speech = model == ServiceKind.SPEECH
    if (in_app && speech && !settings.inherit_recording) {
        ScenarioPicker(app, settings, model, close)
        return
    }
    val picker = "picker.${model.name.lowercase()}"
    var confirm_service by remember { mutableStateOf<OnlineModel?>(null) }
    var choosing_role by remember { mutableStateOf(false) }
    var search by remember { mutableStateOf("") }
    val query = search.trim()
    val selected = if (speech) settings.speech_choice else settings.language_choice.takeIf { settings.cleanup }
    val warning = stringResource(if (speech) R.string.service_speech_warning else R.string.service_language_warning)
    AlertDialog(onDismissRequest = close, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(if (speech) R.string.speech_models else R.string.language_models)) },
        text = {
            Column(Modifier.testTag("$picker.list").verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(7.dp)) {
                Search("$picker.search", search, R.string.search_accounts) { search = it }
                val recent = if (speech) settings.recent_speech else settings.recent_language
                if (query.isEmpty() && recent.isNotEmpty()) {
                    Caption(stringResource(R.string.recent_models))
                    for (choice in recent.take(VISIBLE_RECENT_MODELS)) {
                        val account = settings.accounts.firstOrNull { it.id == choice.account && choice.model in it.models(model) } ?: continue
                        Line(choice.model, Modifier.testTag("$picker.recent.${account.id}.${choice.model}"), value = account.name,
                            selected = choice == selected) { confirm_service = choice }
                    }
                    Divider()
                }
                val show_raw = !speech && stringResource(R.string.raw_mode).contains(query, true)
                if (show_raw) {
                    Line(stringResource(R.string.raw_mode), Modifier.testTag("picker.language.off"), selected = !settings.cleaning) {
                        app.save(settings.copy(cleanup = false))
                        close()
                    }
                    Caption(stringResource(if (settings.language_choice != null) R.string.raw_mode_hint else R.string.writing_required), Modifier.padding(start = 16.dp))
                    Divider()
                }
                val online = show_online_models(settings, model, selected, "$picker.service", query) { confirm_service = it }
                if (query.isNotEmpty()) {
                    var disabled = false
                    for (account in settings.accounts) {
                        for (name in account.catalog(model)) {
                            if (name !in account.disabled_models || !name.contains(query, true) && !account.name.contains(query, true)) continue
                            if (!disabled) Caption(stringResource(R.string.disabled))
                            disabled = true
                            Line(name, Modifier.testTag("$picker.disabled.${account.id}.$name"), value = account.name) {
                                confirm_service = OnlineModel(account.id, name)
                            }
                        }
                    }
                    if (!show_raw && !online && !disabled) {
                        Caption(stringResource(R.string.no_results), Modifier.testTag("$picker.empty"))
                    }
                    return@Column
                }
                Line(stringResource(R.string.online), Modifier.testTag("$picker.configure"), value = stringResource(R.string.configure)) {
                    close()
                    workspace.section = Section.PROVIDERS
                    workspace.tab = Tab.SETTINGS
                }
                Divider()
                Caption(stringResource(R.string.by_scenario))
                val active = settings.for_session(Feature.SUMMARY)
                val inherited = if (speech) settings.inherit_recording else settings.inherit_summary
                val role = if (speech) R.string.in_app_recordings else R.string.summary_followup
                Line(stringResource(role), Modifier.testTag(if (speech) "picker.speech.longRole" else "picker.language.summaryRole"),
                    value = if (inherited) stringResource(R.string.use_default) else if (speech) active.speech_label() else active.language_choice?.model ?: stringResource(R.string.disabled)) {
                    choosing_role = true
                }
            }
        }, confirmButton = { TextButton(close, Modifier.testTag("picker.done")) { Text(stringResource(R.string.done)) } })
    confirm_service?.let { choice ->
        val account = settings.accounts.single { it.id == choice.account }
        val enable = choice.model in account.disabled_models
        val action = if (enable) R.string.enable_and_choose else R.string.choose
        Confirm("${account.name} · ${choice.model}\n${account.endpoint}\n\n$warning", action, { confirm_service = null }) {
            app.save(settings.select_service(model, choice, enable))
            close()
        }
    }
    if (choosing_role) ScenarioPicker(app, settings, model) { choosing_role = false }
}

@Composable
private fun ScenarioPicker(app: Voxt, settings: Preferences, kind: ServiceKind, dismiss: () -> Unit) {
    val speech = kind == ServiceKind.SPEECH
    val role = if (speech) R.string.in_app_recordings else R.string.summary_followup
    val selected = if (speech) settings.recording_choice else settings.summary_choice
    val default = if (speech) settings.speech_choice else settings.language_choice
    var confirming by remember { mutableStateOf<Preferences?>(null) }
    fun choose(choice: OnlineModel?) {
        val options = if (speech) settings.copy(inherit_recording = choice == null, recording_choice = choice)
            else settings.copy(inherit_summary = choice == null, summary_choice = choice, auto_summary = false)
        if (choice != null || default != null) confirming = options else {
            app.save(options)
            dismiss()
        }
    }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(role)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Caption(stringResource(if (speech) R.string.recording_role_hint else R.string.summary_role_hint))
                Line(stringResource(R.string.use_default), Modifier.testTag("picker.role.default"),
                    value = default?.model.orEmpty(), selected = if (speech) settings.inherit_recording else settings.inherit_summary) { choose(null) }
                show_online_models(settings, kind, selected, "picker.role.service") { choose(it) }
            }
        }, confirmButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    confirming?.let { options ->
        val message = stringResource(if (speech) R.string.recording_service_warning else R.string.summary_service_warning)
        val address = options.for_session(Feature.SUMMARY).service(kind).endpoint
        Confirm("$address\n\n$message", R.string.choose, { confirming = null }) { app.save(options); dismiss() }
    }
}
