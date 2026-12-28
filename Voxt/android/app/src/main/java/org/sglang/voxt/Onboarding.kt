package org.sglang.voxt

import android.content.Intent
import android.provider.Settings
import android.view.inputmethod.InputMethodManager
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Mic
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

internal enum class SetupStep(val title: Int) {
    WELCOME(R.string.welcome), KEYBOARD(R.string.add_keyboard), MICROPHONE(R.string.permission),
    MODELS(R.string.setup_models), TRIAL(R.string.try_keyboard), SHORTCUTS(R.string.shortcuts),
}

internal enum class Highlight(val tag: String, val title: Int, val hint: Int, val section: Section?) {
    RECORD("systemVoiceAccess", R.string.tile_name, R.string.guide_record, Section.SHORTCUTS),
    SAVE("connectorsAutoSave", R.string.auto_save_summary, R.string.guide_save, Section.CONNECTORS),
    COMBINE("multiRecordingSummaries", R.string.combine, R.string.guide_combine, null),
}

internal fun pending_features(settings: Preferences, history: List<Entry>): List<Highlight> = Highlight.entries.filter { feature ->
    when (feature) {
        Highlight.RECORD -> !settings.background_recording
        Highlight.SAVE -> settings.connectors.isEmpty()
        Highlight.COMBINE -> history.none { it.feature == Feature.SUMMARY && it.summary.sources.size > 1 }
    }
}

@Composable
internal fun FeatureGuide(workspace: Workspace) {
    fun dismiss() {
        val current = workspace.app.preferences.value
        if (current.show_features) workspace.app.save(current.copy(show_features = false))
        workspace.highlights = emptyList()
    }
    AlertDialog(onDismissRequest = ::dismiss, modifier = Modifier.expose_test_tags(),
        title = { Text(stringResource(R.string.feature_guide), Modifier.testTag("featureOnboarding.title")) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                workspace.highlights.forEachIndexed { index, feature ->
                    if (index > 0) Divider()
                    Line(stringResource(feature.title), Modifier.testTag("featureOnboarding.row.${feature.tag}")) {
                        dismiss()
                        workspace.detail = null
                        workspace.section = feature.section
                        workspace.tab = if (feature.section == null) Tab.HISTORY else Tab.SETTINGS
                    }
                    Caption(stringResource(feature.hint), Modifier.padding(start = 16.dp, end = 16.dp, bottom = 12.dp))
                }
            }
        }, confirmButton = {
            TextButton(::dismiss, Modifier.testTag("featureOnboarding.done")) { Text(stringResource(R.string.done)) }
        }, dismissButton = {
            TextButton(::dismiss, Modifier.testTag("featureOnboarding.skipTop")) { Text(stringResource(R.string.skip)) }
        })
}

@Composable
internal fun Welcome(workspace: Workspace, settings: Preferences, access: (Boolean) -> Unit) {
    val app = workspace.app
    val initial by app.models.initial.progress.collectAsState()
    val context = LocalContext.current
    val colors = MaterialTheme.colorScheme
    var step by rememberSaveable {
        mutableStateOf(when {
            !workspace.replaying_setup -> app.setup_step
            workspace.section == Section.KEYBOARD -> SetupStep.KEYBOARD
            else -> SetupStep.WELCOME
        })
    }
    var trial by rememberSaveable { mutableStateOf("") }
    val disabled = workspace.keyboard_status == R.string.disabled_keyboard
    fun finish() {
        if (workspace.replaying_setup) workspace.replaying_setup = false
        else {
            app.save(app.preferences.value.copy(onboarded = true, show_features = false))
            app.setup_step = SetupStep.WELCOME
        }
    }
    fun move_to(next: SetupStep) {
        step = next
        if (!workspace.replaying_setup) app.setup_step = next
    }
    fun advance() {
        if (step == SetupStep.SHORTCUTS) finish() else move_to(SetupStep.entries[step.ordinal + 1])
    }
    fun keyboard() {
        if (disabled) context.startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS))
        else context.getSystemService(InputMethodManager::class.java).showInputMethodPicker()
    }
    BackHandler(step != SetupStep.WELCOME || workspace.replaying_setup) {
        if (step == SetupStep.WELCOME) finish() else move_to(SetupStep.entries[step.ordinal - 1])
    }
    Column(Modifier.readable().padding(horizontal = 22.dp, vertical = 12.dp)) {
        if (step != SetupStep.WELCOME) {
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                SetupStep.entries.forEach { part ->
                    Box(Modifier.weight(1f).height(4.dp).background(if (part <= step) colors.primary else colors.outlineVariant, CircleShape))
                }
            }
            Caption(stringResource(R.string.progress_step, step.ordinal + 1, SetupStep.entries.size), Modifier.padding(top = 10.dp))
        }
        key(step) {
            Column(Modifier.weight(1f).verticalScroll(rememberScrollState()).padding(vertical = 16.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp)) {
                Text(stringResource(step.title), Modifier.testTag("onboarding.title"), fontSize = 29.sp, lineHeight = 35.sp, fontWeight = FontWeight.Bold)
                when (step) {
                    SetupStep.WELCOME -> {
                        Group {
                            Column(Modifier.padding(18.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                                Caption(stringResource(R.string.you_say))
                                Text(stringResource(R.string.example_raw), color = colors.onSurfaceVariant, lineHeight = 24.sp)
                                Row(verticalAlignment = Alignment.CenterVertically) {
                                    Icon(Icons.Outlined.Mic, null, Modifier.background(colors.primary, CircleShape).padding(horizontal = 12.dp, vertical = 5.dp).size(17.dp), tint = colors.onPrimary)
                                    Divider()
                                }
                                Caption(stringResource(R.string.voxt_writes))
                                Text(stringResource(R.string.example_clean), lineHeight = 25.sp)
                            }
                        }
                        Caption(stringResource(R.string.intro_privacy))
                    }
                    SetupStep.KEYBOARD -> {
                        Text(stringResource(R.string.keyboard_help), lineHeight = 25.sp)
                        Group {
                            Line(stringResource(R.string.enable_keyboard), Modifier.testTag("onboarding.keyboard"),
                                value = stringResource(workspace.keyboard_status)) { context.startActivity(Intent(Settings.ACTION_INPUT_METHOD_SETTINGS)) }
                            Divider()
                            Line(stringResource(R.string.select_keyboard), Modifier.testTag("onboarding.chooseKeyboard"),
                                selected = workspace.keyboard_status == R.string.active_keyboard, action = if (disabled) null else ::keyboard)
                        }
                        Caption(stringResource(R.string.keyboard_privacy))
                    }
                    SetupStep.MICROPHONE -> {
                        Text(stringResource(R.string.microphone_help), Modifier.testTag("onboarding.microphone"), lineHeight = 25.sp)
                        Group {
                            if (workspace.permitted) Line(stringResource(R.string.permission_given), selected = true)
                            else Line(stringResource(R.string.permission), Modifier.testTag("onboarding.allowMic")) { access(false) }
                        }
                        Caption(stringResource(R.string.intro_privacy))
                    }
                    SetupStep.MODELS -> {
                        var picker by remember { mutableStateOf<Download?>(null) }
                        Text(stringResource(when {
                            !initial.installed -> R.string.system_notice
                            BuildConfig.LITE -> R.string.initial_ready
                            else -> R.string.intro
                        }), Modifier.testTag("onboarding.models"), lineHeight = 25.sp)
                        Group {
                            val available = app.models.can_write(settings.language_model)
                            Toggle("onboarding.cleanup", R.string.cleanup, settings.cleanup, if (available) R.string.cleanup_hint else R.string.writing_required,
                                enabled = available) { app.save(settings.copy(cleanup = it)) }
                        }
                        Group { ImportSettings(app) }
                        Providers(app, settings) { picker = it }
                        picker?.let { model -> ModelPicker(workspace, settings, model) { picker = null } }
                    }
                    SetupStep.TRIAL -> {
                        Caption(stringResource(when (workspace.keyboard_status) {
                            R.string.active_keyboard -> R.string.keyboard_active
                            R.string.enabled_keyboard -> R.string.keyboard_available
                            else -> R.string.keyboard_help
                        }))
                        OutlinedTextField(trial, { trial = it }, Modifier.testTag("onboarding.tryItField").fillMaxWidth(), minLines = 3, maxLines = 6,
                            placeholder = { Text(stringResource(R.string.test_keyboard)) }, shape = RoundedCornerShape(16.dp))
                        TextButton(::keyboard, Modifier.testTag("onboarding.chooseKeyboard")) {
                            Text(stringResource(if (disabled) R.string.enable_keyboard else R.string.select_keyboard))
                        }
                    }
                    SetupStep.SHORTCUTS -> {
                        Text(stringResource(R.string.shortcuts_help), Modifier.testTag("onboarding.shortcuts"), lineHeight = 26.sp)
                        RecordingTileSetup()
                        Group {
                            for (title in listOf(R.string.start_shortcut, R.string.translate, R.string.rewrite, R.string.history,
                                R.string.summarize_today, R.string.ask_recent)) Line(stringResource(title))
                        }
                    }
                }
            }
        }
        if ((step == SetupStep.WELCOME || step == SetupStep.TRIAL) && initial.installed) {
            TextButton({ finish(); workspace.open(Feature.TRANSCRIBE); workspace.run(demo = true) }, Modifier.testTag("onboarding.demo").fillMaxWidth()) {
                Text(stringResource(R.string.try_without_mic))
            }
        }
        val setup = step == SetupStep.KEYBOARD && disabled
        Button({ if (setup) keyboard() else advance() }, Modifier.testTag("onboarding.next").fillMaxWidth()) {
            val label = when {
                setup -> R.string.open_settings
                step == SetupStep.WELCOME -> R.string.get_started
                step == SetupStep.SHORTCUTS -> R.string.done
                else -> R.string.continue_action
            }
            Text(stringResource(label), Modifier.padding(vertical = 6.dp))
        }
        if (step != SetupStep.SHORTCUTS) {
            TextButton({ if (step == SetupStep.WELCOME) finish() else advance() }, Modifier.testTag("onboarding.skip").fillMaxWidth()) {
                Text(stringResource(R.string.skip))
            }
        } else Spacer(Modifier.height(8.dp))
    }
}
