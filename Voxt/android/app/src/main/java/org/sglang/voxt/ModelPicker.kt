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
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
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
internal fun Preferences.speech_label(): String = if (speech_model == SpeechModel.SYSTEM) stringResource(R.string.system_speech) else speech_name()

@Composable
internal fun show_online_models(settings: Preferences, kind: Download, selected: OnlineModel?, tag: String, query: String = "", choose: (OnlineModel) -> Unit): Boolean {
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
internal fun ModelPicker(workspace: Workspace, settings: Preferences, model: Download, close: () -> Unit) {
    val app = workspace.app
    val speech = model == Download.SPEECH
    val picker = "picker.${model.name.lowercase()}"
    val pack = app.models[model]
    val state by pack.progress.collectAsState()
    val initial by app.models.initial.progress.collectAsState()
    var setup by remember { mutableStateOf(false) }
    if (setup) {
        ModelSetup(app, close)
        return
    }
    var remove by remember { mutableStateOf(false) }
    var confirm_service by remember { mutableStateOf<OnlineModel?>(null) }
    var choosing_role by remember { mutableStateOf(false) }
    var search by remember { mutableStateOf("") }
    val query = search.trim()
    val small = if (speech) settings.copy(speech_model = SpeechModel.SMALL) else settings.copy(language_model = LanguageModel.SMALL, cleanup = true)
    val large = if (speech) settings.copy(speech_model = SpeechModel.LARGE) else settings.copy(language_model = LanguageModel.LARGE, cleanup = true)
    val small_name = if (speech) small.speech_name() else small.language_name()
    val large_name = if (speech) large.speech_name() else large.language_name()
    val selected = if (speech) settings.speech_choice.takeIf { settings.speech_model == SpeechModel.SERVICE }
        else settings.language_choice.takeIf { settings.language_model == LanguageModel.SERVICE && settings.cleanup }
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
                val show_system = speech && stringResource(R.string.system_speech).contains(query, true)
                if (show_system) {
                    Line(stringResource(R.string.system_speech), Modifier.testTag("picker.speech.system"), selected = settings.speech_model == SpeechModel.SYSTEM) {
                        app.save(settings.copy(speech_model = SpeechModel.SYSTEM))
                        close()
                    }
                    Caption(stringResource(R.string.system_notice), Modifier.padding(start = 16.dp))
                    Divider()
                }
                val show_raw = !speech && stringResource(R.string.raw_mode).contains(query, true)
                if (show_raw) {
                    Line(stringResource(R.string.raw_mode), Modifier.testTag("picker.language.off"), selected = !settings.cleanup) {
                        app.save(settings.copy(cleanup = false))
                        close()
                    }
                    Caption(stringResource(if (app.models.can_write(settings.language_model)) R.string.raw_mode_hint else R.string.writing_required), Modifier.padding(start = 16.dp))
                    Divider()
                }
                if (small_name.contains(query, true)) {
                    if (initial.installed) {
                        Line(small_name, selected = small == settings, modifier = Modifier.testTag("$picker.small")) { app.save(small); close() }
                        Caption(stringResource(if (BuildConfig.LITE) R.string.downloaded else R.string.built_in), Modifier.padding(start = 16.dp))
                    } else {
                        Line(small_name, Modifier.testTag("$picker.setup"), value = initial.percent?.let { stringResource(R.string.download_progress, it) }
                            ?: stringResource(R.string.download)) { setup = true }
                        Caption(stringResource(R.string.initial_note), Modifier.padding(start = 16.dp))
                    }
                    Divider()
                }
                if (large_name.contains(query, true)) {
                    if (state.installed) {
                        Line(large_name, selected = large == settings, modifier = Modifier.testTag("$picker.large")) { app.save(large); close() }
                        Caption(stringResource(R.string.downloaded), Modifier.padding(start = 16.dp))
                    } else {
                        Text(large_name, fontWeight = FontWeight.Medium, modifier = Modifier.padding(start = 16.dp, top = 10.dp))
                        Caption(stringResource(if (speech) R.string.speech_size else R.string.language_size), Modifier.padding(start = 16.dp))
                    }
                    val percent = state.percent
                    if (percent != null) {
                        LinearProgressIndicator(progress = { percent / 100f }, Modifier.testTag("$picker.progress").fillMaxWidth())
                        Caption(state.waiting?.let { stringResource(it) } ?: stringResource(R.string.download_progress, percent),
                            Modifier.testTag("$picker.downloadStatus"))
                        TextButton({ pack.pause() }, Modifier.testTag("$picker.pause")) { Text(stringResource(R.string.pause)) }
                    } else {
                        state.error?.let { Caption(stringResource(it)) }
                        Row {
                            if (!state.installed) TextButton({ pack.start() }, Modifier.testTag("$picker.download")) {
                                Text(stringResource(if (state.partial) R.string.resume_download else R.string.download))
                            }
                            if (state.partial || state.installed) TextButton({ remove = true }, Modifier.testTag("$picker.remove")) { Text(stringResource(R.string.remove_model)) }
                        }
                    }
                    if (!state.installed) {
                        Toggle("$picker.mirror", R.string.use_model_mirror, settings.use_model_mirror, R.string.mirror_hint, enabled = percent == null) {
                            app.save(settings.copy(use_model_mirror = it))
                        }
                        if (state.waiting == R.string.waiting_wifi || settings.allow_metered_downloads) {
                            Toggle("$picker.metered", R.string.use_metered, settings.allow_metered_downloads) {
                                app.save(settings.copy(allow_metered_downloads = it))
                            }
                        }
                        Caption(stringResource(R.string.download_note))
                    }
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
                    if (!show_system && !show_raw && !small_name.contains(query, true) && !large_name.contains(query, true) && !online && !disabled) {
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
                val inherited = if (speech) settings.recording_model == null else settings.summary_model == null
                val role = if (speech) R.string.in_app_recordings else R.string.summary_followup
                Line(stringResource(role), Modifier.testTag(if (speech) "picker.speech.longRole" else "picker.language.summaryRole"),
                    value = if (inherited) stringResource(R.string.use_default) else if (speech) active.speech_label() else active.language_name()) {
                    choosing_role = true
                }
            }
        }, confirmButton = { TextButton(close, Modifier.testTag("picker.done")) { Text(stringResource(R.string.done)) } })
    if (remove) Confirm(stringResource(R.string.remove_model_confirm), R.string.remove, { remove = false }) { app.models.remove(model) }
    confirm_service?.let { choice ->
        val account = settings.accounts.single { it.id == choice.account }
        val enable = choice.model in account.disabled_models
        val action = if (enable) R.string.enable_and_choose else R.string.choose
        Confirm("${account.name} · ${choice.model}\n${account.endpoint}\n\n$warning", action, { confirm_service = null }) {
            app.save(settings.select_service(model, choice, enable))
            close()
        }
    }
    if (choosing_role) ScenarioPicker(app, settings, model, state.installed) { choosing_role = false }
}

@Composable
private fun ScenarioPicker(app: Voxt, settings: Preferences, kind: Download, installed: Boolean, dismiss: () -> Unit) {
    val speech = kind == Download.SPEECH
    val initial by app.models.initial.progress.collectAsState()
    val role = if (speech) R.string.in_app_recordings else R.string.summary_followup
    val choices = buildList {
        add("default" to settings.copy(recording_model = if (speech) null else settings.recording_model,
            summary_model = if (speech) settings.summary_model else null))
        if (speech) {
            for (model in SpeechModel.entries) {
                if (model == SpeechModel.SMALL && !initial.installed) continue
                if (model == SpeechModel.LARGE && !installed || model == SpeechModel.SERVICE) continue
                add(model.name.lowercase() to settings.copy(recording_model = model))
            }
        } else {
            for (model in LanguageModel.entries) {
                if (model == LanguageModel.SMALL && !initial.installed) continue
                if (model == LanguageModel.LARGE && !installed || model == LanguageModel.SERVICE) continue
                add(model.name.lowercase() to settings.copy(summary_model = model))
            }
        }
    }
    var remote by remember { mutableStateOf<Preferences?>(null) }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(role)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                Caption(stringResource(if (speech) R.string.recording_role_hint else R.string.summary_role_hint))
                for ((name, options) in choices) {
                    val session = options.for_session(Feature.SUMMARY)
                    val service = if (speech) session.speech_model == SpeechModel.SERVICE else session.language_model == LanguageModel.SERVICE
                    val title = if (speech) session.speech_label() else if (app.models.can_write(session.language_model)) session.language_name() else stringResource(R.string.disabled)
                    Line(if (name == "default") stringResource(R.string.use_default) else title, Modifier.testTag("picker.role.$name"),
                        value = if (name == "default") title else "", selected = settings == options) {
                        if (service) remote = options else { app.save(options); dismiss() }
                    }
                    if (speech && session.speech_model == SpeechModel.SYSTEM) Caption(stringResource(R.string.system_notice))
                }
                val selected = if (speech) settings.recording_choice.takeIf { settings.recording_model == SpeechModel.SERVICE }
                    else settings.summary_choice.takeIf { settings.summary_model == LanguageModel.SERVICE }
                show_online_models(settings, kind, selected, "picker.role.service") { choice ->
                    remote = if (speech) settings.copy(recording_model = SpeechModel.SERVICE, recording_choice = choice)
                        else settings.copy(summary_model = LanguageModel.SERVICE, summary_choice = choice)
                }
            }
        }, confirmButton = { TextButton(dismiss, Modifier.testTag("dialog.cancel")) { Text(stringResource(R.string.cancel)) } })
    remote?.let { options ->
        val message = stringResource(if (speech) R.string.recording_service_warning else R.string.summary_service_warning)
        val address = options.for_session(Feature.SUMMARY).service(kind).endpoint
        Confirm("$address\n\n$message", R.string.choose,
            { remote = null }) { app.save(options); dismiss() }
    }
}
