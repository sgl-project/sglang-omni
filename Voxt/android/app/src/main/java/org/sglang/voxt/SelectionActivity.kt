package org.sglang.voxt

import android.content.Context
import android.content.Intent
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.FilterChip
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch

class SelectionActivity : ComponentActivity() {
    override fun attachBaseContext(newBase: Context) = super.attachBaseContext(newBase.localized())

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val selected = intent.getCharSequenceExtra(Intent.EXTRA_PROCESS_TEXT)?.toString()
        if (intent.action != Intent.ACTION_PROCESS_TEXT || selected.isNullOrBlank()) {
            finish()
            return
        }
        val editable = !intent.getBooleanExtra(Intent.EXTRA_PROCESS_TEXT_READONLY, true) && callingActivity != null
        enableEdgeToEdge()
        setContent { VoxtTheme { Selection(selected, editable) } }
    }

    @Composable
    private fun Selection(selected: String, editable: Boolean) {
        val preferences by voxt.preferences.collectAsState()
        var feature by remember { mutableStateOf(Feature.REWRITE) }
        var instruction by remember { mutableStateOf("") }
        val settings = preferences.for_session(feature)
        var result by remember(feature, instruction, settings.target) { mutableStateOf<Written?>(null) }
        val scope = rememberCoroutineScope()
        val focus = LocalFocusManager.current
        var work by remember { mutableStateOf<Job?>(null) }
        Column(Modifier.fillMaxSize().expose_test_tags().background(MaterialTheme.colorScheme.background)
            .windowInsetsPadding(WindowInsets.safeDrawing).padding(horizontal = 16.dp).verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Heading(R.string.process_selection, { finish() })
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                for (choice in listOf(Feature.REWRITE, Feature.TRANSLATE, Feature.TRANSCRIBE, Feature.SUMMARY)) {
                    val label = if (choice == Feature.TRANSCRIBE) R.string.cleanup else choice.title
                    FilterChip(feature == choice, { feature = choice }, { Text(stringResource(label)) },
                        Modifier.testTag("selection.${choice.name.lowercase()}"), enabled = work == null)
                }
            }
            OutlinedTextField(selected, {}, Modifier.fillMaxWidth().testTag("selection.source"), readOnly = true, maxLines = 7,
                label = { Text(stringResource(R.string.source_text)) })
            if (feature == Feature.TRANSLATE && work == null) Group { LanguagePicker(voxt, preferences) }
            if (feature == Feature.REWRITE) OutlinedTextField(instruction, { instruction = it.take(500) },
                Modifier.fillMaxWidth().testTag("selection.instruction"), maxLines = 4, enabled = work == null,
                label = { Text(stringResource(R.string.instruction)) })
            if (settings.language_choice == null) {
                Caption(stringResource(R.string.writing_required))
                TextButton({ startActivity(Intent(this@SelectionActivity, VoxtActivity::class.java).setAction(PROVIDERS_ACTION)) },
                    Modifier.testTag("selection.providers")) { Text(stringResource(R.string.providers)) }
                return@Column
            }
            Caption(settings.language_name())
            Caption(stringResource(R.string.reprocess_service_text, settings.service(ServiceKind.LANGUAGE).endpoint))
            if (work == null) {
                Button({
                    focus.clearFocus()
                    val request = WritingRequest(feature, selected, if (feature == Feature.REWRITE) instruction else "", settings.target)
                    result = null
                    work = scope.launch {
                        try {
                            result = compose_text(request, settings.copy(cleanup = true, snippets = emptyList()))
                        } finally {
                            work = null
                        }
                    }
                }, Modifier.testTag("selection.run"), enabled = feature != Feature.REWRITE || instruction.isNotBlank()) {
                    Text(stringResource(if (feature == Feature.TRANSCRIBE) R.string.cleanup else feature.title))
                }
            } else TextButton({ work?.cancel() }, Modifier.testTag("selection.cancel")) { Text(stringResource(R.string.cancel)) }
            result?.let { answer ->
                if (answer.warning != null) Caption(stringResource(answer.warning))
                else {
                    SelectionContainer { Text(answer.text, Modifier.testTag("selection.result")) }
                    Row(Modifier.horizontalScroll(rememberScrollState())) {
                        if (editable) Button({
                            setResult(RESULT_OK, Intent().putExtra(Intent.EXTRA_PROCESS_TEXT, answer.text))
                            finish()
                        }, Modifier.testTag("selection.replace")) { Text(stringResource(R.string.replace_selection)) }
                        TextButton({ copy_text(answer.text) }, Modifier.testTag("selection.copy")) { Text(stringResource(R.string.copy)) }
                    }
                }
            }
        }
    }
}
