package org.sglang.voxt

import android.Manifest
import android.content.Intent
import android.os.Build
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.LocalActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import java.util.Locale

internal enum class Section(val tag: String, val title: Int, val group: Int, vararg val related: Int, val parent: Section? = null) {
    KEYBOARD("settings.keyboard", R.string.keyboard, R.string.general, R.string.microphone, R.string.permission),
    SHORTCUTS("settings.systemShortcuts", R.string.shortcuts, R.string.general, R.string.summarize_today, R.string.ask_recent, R.string.add_tile, R.string.feature_guide),
    WRITING("settings.writingStyle", R.string.writing, R.string.general, R.string.cleanup, R.string.paragraphs, R.string.omit_period, R.string.spacing,
        R.string.transcribe, R.string.translate, R.string.rewrite, R.string.auto_summary),
    TRANSCRIBE("writing.transcribe", R.string.transcribe, R.string.writing, parent = WRITING),
    TRANSLATE("writing.translate", R.string.translate, R.string.writing, parent = WRITING),
    REWRITE("writing.rewrite", R.string.rewrite, R.string.writing, parent = WRITING),
    LANGUAGES("settings.languages", R.string.languages, R.string.general, R.string.app_language, R.string.translate_to, R.string.speech_language, R.string.other_languages),
    VOCABULARY("settings.dictionary", R.string.vocabulary, R.string.general, R.string.dictionary, R.string.snippets, R.string.speech_context, R.string.cleanup_rules),
    DICTIONARY("settings.dictionary", R.string.dictionary, R.string.vocabulary, parent = VOCABULARY),
    SNIPPETS("settings.snippets", R.string.snippets, R.string.vocabulary, parent = VOCABULARY),
    PROVIDERS("settings.providers", R.string.providers, R.string.models, R.string.api_key, R.string.online, R.string.local_speakers, R.string.reduce_memory, R.string.use_metered),
    SPEECH("settings.speechModels", R.string.speech_models, R.string.models),
    LANGUAGE("settings.languageModels", R.string.language_models, R.string.models),
    CONNECTORS("settings.connectedApps", R.string.connected_apps, R.string.data, R.string.add_connector, R.string.feishu, R.string.send, R.string.auto_save_summary),
    PRIVACY("settings.privacy", R.string.privacy_title, R.string.data, R.string.save_audio, R.string.background_recording, R.string.delete_all, R.string.diagnostics),
    SYNC("settings.syncBackup", R.string.sync, R.string.data, R.string.export_settings, R.string.import_settings, R.string.reset_counts),
    ABOUT("settings.about", R.string.about, R.string.about, R.string.version, R.string.licenses),
    DEVELOPER("settings.developer", R.string.developer_options, R.string.about, R.string.recording_preview, R.string.system_prompts, R.string.predicted_outputs),
    DIAGNOSTICS("settings.diagnostics", R.string.diagnostic_log, R.string.about, R.string.debug_logging),
}

@Composable
internal fun SettingsPage(workspace: Workspace, settings: Preferences, entries: List<Entry>, access: (Boolean) -> Unit) {
    val context = LocalContext.current
    val app = workspace.app
    val section = workspace.section
    var search by rememberSaveable { mutableStateOf("") }
    var picker by remember { mutableStateOf<Download?>(null) }
    val transcription = stringResource(when {
        !settings.cleanup -> R.string.raw_transcript
        settings.paragraphs -> R.string.paragraphs
        else -> R.string.cleanup
    })
    val term_count = settings.words.distinctBy { it.written }.size
    val values = mapOf(
        Section.KEYBOARD to stringResource(workspace.keyboard_status),
        Section.WRITING to transcription,
        Section.TRANSCRIBE to transcription,
        Section.TRANSLATE to Locale.forLanguageTag(settings.target).getDisplayName(LocalConfiguration.current.locales[0]),
        Section.REWRITE to stringResource(if (settings.rewrite_cleanup) R.string.cleanup else R.string.raw_transcript),
        Section.LANGUAGES to if (settings.app_language.isEmpty()) stringResource(R.string.system) else Locale.forLanguageTag(settings.app_language).getDisplayName(LocalConfiguration.current.locales[0]),
        Section.VOCABULARY to stringResource(R.string.terms_count, term_count, settings.snippets.size),
        Section.DICTIONARY to when {
            !settings.vocabulary -> stringResource(R.string.disabled)
            term_count == 0 -> stringResource(R.string.enabled)
            else -> term_count.toString()
        },
        Section.SNIPPETS to settings.snippets.size.takeIf { it > 0 }?.toString().orEmpty(),
        Section.PROVIDERS to when {
            settings.accounts.isNotEmpty() -> stringResource(R.string.account_count, settings.accounts.size)
            settings.speech_model == SpeechModel.SYSTEM -> stringResource(R.string.system_speech)
            else -> stringResource(R.string.on_device)
        },
        Section.SPEECH to settings.speech_label(), Section.LANGUAGE to if (settings.cleanup) settings.language_name() else stringResource(R.string.disabled),
        Section.CONNECTORS to if (settings.connectors.isEmpty()) "" else stringResource(R.string.connected_count, settings.connectors.size),
        Section.PRIVACY to stringResource(if (settings.save_history) R.string.enabled else R.string.disabled),
        Section.ABOUT to BuildConfig.VERSION_NAME,
        Section.DIAGNOSTICS to stringResource(if (settings.diagnostics) R.string.enabled else R.string.disabled),
    )
    val scroll = rememberScrollState()
    Column(Modifier.readable().padding(horizontal = 16.dp)) {
        Heading(section?.title ?: R.string.settings, if (section == null) null else ({ workspace.section = section.parent }))
        key(section) {
            Column(Modifier.verticalScroll(if (section == null) scroll else rememberScrollState())) {
                when (section) {
                    null -> {
                        Search("settings.search", search, R.string.search_settings) { search = it }
                        val groups = Section.entries.filter { page ->
                            if (page.parent != null) return@filter false
                            if (!settings.developer && (page == Section.DEVELOPER || page == Section.DIAGNOSTICS)) return@filter false
                            val query = search.trim()
                            (page.related.toList() + page.title + page.group).any { context.getString(it).contains(query, true) } ||
                                values[page]?.contains(query, true) == true || page == Section.CONNECTORS &&
                                (context.resources.getStringArray(R.array.connector_presets).any { it.contains(query, true) } ||
                                    settings.connectors.any { it.name.contains(query, true) })
                        }.groupBy { it.group }
                        if (groups.isEmpty()) Caption(stringResource(R.string.no_results), Modifier.padding(24.dp))
                        for ((title, pages) in groups) {
                            Group(title) {
                                pages.forEachIndexed { index, page ->
                                    if (index > 0) Divider()
                                    Line(stringResource(page.title), Modifier.testTag(page.tag), value = values[page].orEmpty()) {
                                        when (page) {
                                            Section.SPEECH -> picker = Download.SPEECH
                                            Section.LANGUAGE -> picker = Download.LANGUAGE
                                            else -> workspace.section = page
                                        }
                                    }
                                }
                            }
                        }
                    }
                    Section.KEYBOARD -> KeyboardSettings(workspace, settings, access)
                    Section.SHORTCUTS -> {
                        Text(stringResource(R.string.shortcuts_help))
                        RecordingTileSetup()
                        Group(R.string.quick_actions) {
                            for (feature in listOf(Feature.TRANSCRIBE, Feature.TRANSLATE, Feature.REWRITE)) {
                                val title = if (feature == Feature.TRANSCRIBE) R.string.start_shortcut else feature.title
                                Line(stringResource(title), Modifier.testTag("shortcuts.${feature.name.lowercase()}")) { workspace.open(feature) }
                                Divider()
                            }
                            Line(stringResource(R.string.summarize_today), Modifier.testTag("shortcuts.today")) { workspace.recording_review = RecordingReview.TODAY }
                            Divider()
                            Line(stringResource(R.string.ask_recent), Modifier.testTag("shortcuts.ask")) { workspace.recording_review = RecordingReview.RECENT }
                            Divider()
                            Line(stringResource(R.string.history), Modifier.testTag("shortcuts.history")) {
                                workspace.detail = null
                                workspace.tab = Tab.HISTORY
                            }
                        }
                        Group {
                            Line(stringResource(R.string.replay_setup), Modifier.testTag("settings.systemShortcuts.replayOnboarding")) {
                                workspace.replaying_setup = true
                            }
                            Divider()
                            Line(stringResource(R.string.feature_guide), Modifier.testTag("settings.systemShortcuts.featureHighlights")) {
                                workspace.highlights = Highlight.entries
                            }
                        }
                    }
                    Section.WRITING, Section.VOCABULARY -> {
                        Group {
                            Section.entries.filter { it.parent == section }.forEachIndexed { index, page ->
                                if (index > 0) Divider()
                                Line(stringResource(page.title), Modifier.testTag(page.tag), value = values[page].orEmpty()) {
                                    workspace.section = page
                                }
                            }
                        }
                        if (section == Section.WRITING) Group {
                            Toggle("writing.autoSummary", R.string.auto_summary, settings.auto_summary, R.string.auto_summary_hint) {
                                app.save(settings.copy(auto_summary = it))
                            }
                        }
                    }
                    Section.TRANSCRIBE, Section.TRANSLATE, Section.REWRITE -> WritingSettings(app, settings, section)
                    Section.LANGUAGES -> LanguageSettings(app, settings)
                    Section.DICTIONARY, Section.SNIPPETS -> Vocabulary(app, settings, section == Section.SNIPPETS)
                    Section.PROVIDERS -> Providers(app, settings) { picker = it }
                    Section.CONNECTORS -> ConnectedApps(app, settings)
                    Section.PRIVACY -> PrivacySettings(workspace, settings, entries)
                    Section.SYNC -> {
                        val export = remember_export()
                        Group {
                            Line(stringResource(R.string.export_library), modifier = Modifier.testTag("settings.library.export")) { export(Export.LIBRARY) }
                            Divider()
                            Line(stringResource(R.string.export_settings), modifier = Modifier.testTag("settings.export")) { export(Export.SETTINGS) }
                            Divider()
                            ImportSettings(app)
                        }
                        Caption(stringResource(R.string.backup_hint))
                        ResetVoiceData(workspace, entries, "settings.resetAllData")
                    }
                    Section.ABOUT -> About(workspace, settings)
                    Section.DEVELOPER -> DeveloperSettings(workspace, settings)
                    Section.DIAGNOSTICS -> DiagnosticSettings(app, settings)
                    Section.LANGUAGE, Section.SPEECH -> Unit
                }
                Spacer(Modifier.size(24.dp))
            }
        }
    }
    picker?.let { model -> ModelPicker(workspace, settings, model) { picker = null } }
}

@Composable
private fun KeyboardSettings(workspace: Workspace, settings: Preferences, access: (Boolean) -> Unit) {
    val context = LocalContext.current
    val disabled = workspace.keyboard_status == R.string.disabled_keyboard
    Group {
        if (workspace.permitted) Line(stringResource(R.string.permission_given))
        else Line(stringResource(R.string.permission), modifier = Modifier.testTag("keyboard.allowMic")) { access(false) }
        Divider()
        Line(stringResource(R.string.enable_keyboard), Modifier.testTag("keyboard.enable"), value = stringResource(workspace.keyboard_status)) {
            context.startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
        }
        if (!disabled) {
            Divider()
            Line(stringResource(R.string.select_keyboard), modifier = Modifier.testTag("keyboard.choose")) { context.getSystemService(InputMethodManager::class.java).showInputMethodPicker() }
        }
        Divider()
        Line(stringResource(R.string.replay_setup), Modifier.testTag("keyboard.replayOnboarding")) { workspace.replaying_setup = true }
    }
    Caption(stringResource(when (workspace.keyboard_status) {
        R.string.active_keyboard -> R.string.keyboard_active
        R.string.enabled_keyboard -> R.string.keyboard_available
        else -> R.string.keyboard_help
    }))
    var trial by remember { mutableStateOf("") }
    OutlinedTextField(trial, { trial = it }, Modifier.testTag("keyboard.trial").fillMaxWidth().padding(vertical = 14.dp), minLines = 2,
        label = { Text(stringResource(R.string.test_keyboard)) }, shape = RoundedCornerShape(14.dp))
    Group { LanguagePicker(workspace.app, settings) }
    Caption(stringResource(R.string.keyboard_privacy))
}

@Composable
private fun WritingSettings(app: Voxt, settings: Preferences, section: Section) {
    val (prompt, label) = when (section) {
        Section.TRANSCRIBE -> settings.cleanup_prompt to R.string.cleanup_prompt
        Section.TRANSLATE -> settings.translation_prompt to R.string.translation_prompt
        Section.REWRITE -> settings.rewrite_prompt to R.string.rewrite_preferences
        else -> error("Expected a writing feature")
    }
    Group {
        when (section) {
            Section.TRANSCRIBE -> {
                val available = app.models.can_write(settings.language_model)
                Toggle("writing.cleanup", R.string.cleanup, settings.cleanup, if (available) R.string.cleanup_hint else R.string.writing_required,
                    enabled = available) { app.save(settings.copy(cleanup = it)) }
                Divider()
                Toggle("writing.paragraphs", R.string.paragraphs, settings.paragraphs, enabled = settings.cleanup) { app.save(settings.copy(paragraphs = it)) }
            }
            Section.TRANSLATE -> {
                LanguagePicker(app, settings)
                Divider()
                Toggle("writing.translate.cleanup", R.string.cleanup, settings.translation_cleanup, R.string.cleanup_hint) {
                    app.save(settings.copy(translation_cleanup = it))
                }
            }
            Section.REWRITE -> Toggle("writing.rewrite.cleanup", R.string.cleanup, settings.rewrite_cleanup, R.string.cleanup_hint) {
                app.save(settings.copy(rewrite_cleanup = it))
            }
            else -> Unit
        }
    }
    OutlinedTextField(prompt, { value ->
        val rules = value.take(MAX_CLEANUP_RULE_CHARACTERS)
        app.save(when (section) {
            Section.TRANSCRIBE -> settings.copy(cleanup_prompt = rules)
            Section.TRANSLATE -> settings.copy(translation_prompt = rules)
            Section.REWRITE -> settings.copy(rewrite_prompt = rules)
            else -> error("Expected a writing feature")
        })
    }, Modifier.testTag("${section.tag}.prompt").fillMaxWidth(), minLines = 3, maxLines = 6,
        label = { Text(stringResource(label)) }, shape = RoundedCornerShape(14.dp))
    if (section == Section.TRANSCRIBE) {
        Spacer(Modifier.size(14.dp))
        Group { Toggle("writing.omitPeriod", R.string.omit_period, settings.omit_period) { app.save(settings.copy(omit_period = it)) } }
        Group(R.string.spacing) {
            Spacing.entries.forEach { mode ->
                Line(stringResource(mode.title), selected = mode == settings.spacing, modifier = Modifier.testTag("writing.spacing.${mode.name.lowercase()}")) {
                    app.save(settings.copy(spacing = mode))
                }
            }
        }
    }
}

@Composable
private fun LanguageSettings(app: Voxt, settings: Preferences) {
    val activity = LocalActivity.current
    Group {
        LanguagePicker(app, settings, LanguageUse.MAIN)
        Divider()
        LanguagePicker(app, settings, LanguageUse.OTHER)
        Divider()
        LanguagePicker(app, settings)
    }
    Caption(stringResource(R.string.multilingual_hint))
    if (settings.main_language.isNotBlank() && settings.main_language != settings.target) Caption(stringResource(R.string.reverse_translation)) else Unit
    Group(R.string.app_language) {
        for (language in listOf("", "zh-Hans", "zh-Hant", "en", "ja", "ko", "fr", "de", "es", "ru", "hi")) {
            val locale = Locale.forLanguageTag(language)
            Line(if (language.isEmpty()) stringResource(R.string.system) else locale.getDisplayName(locale),
                selected = settings.app_language == language, modifier = Modifier.testTag("language.app.${language.ifEmpty { "system" }}")) {
                if (settings.app_language != language) {
                    app.save(settings.copy(app_language = language))
                    activity?.recreate()
                }
            }
        }
    }
}

@Composable
private fun PrivacySettings(workspace: Workspace, settings: Preferences, entries: List<Entry>) {
    val app = workspace.app
    val context = LocalContext.current
    var notify_blocked by remember { mutableStateOf(false) }
    val notifications = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        notify_blocked = !granted || !app.recording_notifications_enabled()
        app.save(app.preferences.value.copy(background_recording = !notify_blocked))
    }
    val archived by app.history.archived.collectAsState()
    var remove by remember { mutableStateOf<Deletion?>(null) }
    val system = (settings.recording_model ?: settings.speech_model) == SpeechModel.SYSTEM
    if (system || settings.speech_model == SpeechModel.SYSTEM) Caption(stringResource(R.string.system_limits))
    Group {
        Toggle("privacy.background", R.string.background_recording, settings.background_recording, R.string.background_recording_hint, enabled = !system) { enabled ->
            when {
                !enabled || app.recording_notifications_enabled() -> {
                    notify_blocked = false
                    app.save(settings.copy(background_recording = enabled))
                }
                Build.VERSION.SDK_INT >= 33 -> notifications.launch(Manifest.permission.POST_NOTIFICATIONS)
                else -> notify_blocked = true
            }
        }
        if (notify_blocked || settings.background_recording && !app.recording_notifications_enabled()) {
            Line(stringResource(R.string.recording_notifications_needed), Modifier.testTag("privacy.notifications")) {
                context.startActivity(Intent(Settings.ACTION_APP_NOTIFICATION_SETTINGS).putExtra(Settings.EXTRA_APP_PACKAGE, app.packageName))
            }
        }
        Divider()
        Toggle("privacy.saveHistory", R.string.save_history, settings.save_history) {
            app.save(settings.copy(save_history = it, save_audio = settings.save_audio && it, keyboard_history = settings.keyboard_history && it))
        }
        Divider()
        Toggle("privacy.saveAudio", R.string.save_audio, settings.save_audio, R.string.save_audio_hint,
            settings.save_history && (!system || settings.speech_model != SpeechModel.SYSTEM)) { app.save(settings.copy(save_audio = it)) }
        Divider()
        Toggle("privacy.keyboardHistory", R.string.keyboard_history, settings.keyboard_history, R.string.keyboard_history_hint, settings.save_history) { app.save(settings.copy(keyboard_history = it)) }
        Divider()
        Toggle("privacy.timings", R.string.diagnostics, settings.show_timings) { app.save(settings.copy(show_timings = it)) }
    }
    Caption(stringResource(R.string.privacy), Modifier.padding(bottom = 16.dp))
    val recordings = entries.filter { it.audio.isNotEmpty() }
    if (entries.isNotEmpty()) Group {
        if (recordings.isNotEmpty()) {
            Line(stringResource(R.string.delete_all_audio), Modifier.testTag("privacy.deleteAudio"), value = recordings.size.toString()) { remove = Deletion.AUDIO }
            Divider()
        }
        Line(stringResource(R.string.delete_all), Modifier.testTag("privacy.deleteAll"), value = entries.size.toString()) { remove = Deletion.HISTORY }
    }
    remove?.let { mode -> DeleteEntries(workspace, if (mode == Deletion.AUDIO) recordings else entries, mode, { remove = null }) }
    if (archived.sessions > 0 || entries.isNotEmpty()) {
        Caption(stringResource(R.string.counts_retained))
        ResetVoiceData(workspace, entries, "privacy.resetCounts")
    }
}

@Composable
private fun ResetVoiceData(workspace: Workspace, entries: List<Entry>, tag: String) {
    var review by remember { mutableStateOf(false) }
    Group {
        Line(stringResource(R.string.reset_counts), Modifier.testTag(tag)) { review = true }
    }
    if (review) DeleteEntries(workspace, entries, Deletion.RESET, { review = false })
}

@Composable
private fun About(workspace: Workspace, settings: Preferences) {
    val context = LocalContext.current
    var license by remember { mutableStateOf<String?>(null) }
    val credits = remember { context.assets.open("CREDITS").bufferedReader().use { it.readText() } }
    VersionRow(workspace, settings)
    Caption(stringResource(R.string.system_notice))
    Text(stringResource(R.string.about_detail))
    Group(R.string.licenses) {
        val names = remember { context.assets.list("licenses").orEmpty().toList() }
        for (name in names) Line(name, modifier = Modifier.testTag("license.$name")) { license = name }
    }
    SelectionContainer { Caption(credits) }
    license?.let { name ->
        val text = remember(name) { context.assets.open("licenses/$name").bufferedReader().use { it.readText() } }
        AlertDialog(onDismissRequest = { license = null }, modifier = Modifier.expose_test_tags(), title = { Text(name) },
            text = { Text(text, Modifier.verticalScroll(rememberScrollState())) },
            confirmButton = { TextButton({ license = null }, Modifier.testTag("dialog.close")) { Text(stringResource(R.string.close)) } })
    }
}
