package org.sglang.voxt

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp

@Composable
internal fun ModelSetup(app: Voxt, close: () -> Unit) {
    val models = app.models.initial
    val status by models.progress.collectAsState()
    val settings by app.preferences.collectAsState()
    val percent = status.percent
    val view = LocalView.current
    DisposableEffect(view, percent != null) {
        val previous = view.keepScreenOn
        view.keepScreenOn = previous || percent != null
        onDispose { view.keepScreenOn = previous }
    }
    AlertDialog(onDismissRequest = close, modifier = Modifier.expose_test_tags(),
        title = { Text(stringResource(R.string.initial_title)) }, text = {
        Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            if (status.installed) {
                Text(stringResource(R.string.initial_ready))
                return@Column
            }
            Text(stringResource(R.string.initial_note))
            Caption(stringResource(R.string.initial_keep_open))
            Toggle("setup.mirror", R.string.use_model_mirror, settings.use_model_mirror, R.string.mirror_hint, enabled = percent == null) {
                app.save(settings.copy(use_model_mirror = it))
            }
            Toggle("setup.metered", R.string.use_metered, settings.allow_metered_downloads) {
                app.save(settings.copy(allow_metered_downloads = it))
            }
            if (percent != null) {
                LinearProgressIndicator(progress = { percent / 100f }, modifier = Modifier.fillMaxWidth())
                Text(if (percent == 100) stringResource(R.string.initial_verify) else stringResource(R.string.download_progress, percent))
                status.waiting?.let { Text(stringResource(it), Modifier.testTag("setup.waiting")) }
            }
            status.error?.let { Text(stringResource(it)) }
        }
    }, confirmButton = {
        if (status.installed) {
            TextButton({
                app.save(settings.copy(speech_model = SpeechModel.SMALL, language_model = LanguageModel.SMALL, cleanup = true,
                    recording_model = null, summary_model = null))
                close()
            }, Modifier.testTag("setup.use")) { Text(stringResource(R.string.use_offline)) }
        } else {
            val label = when {
                percent != null -> R.string.pause
                status.error != null -> R.string.retry
                status.partial -> R.string.resume_download
                else -> R.string.download
            }
            TextButton(onClick = {
                if (percent == null) {
                    // Keep the current provider if the pack finishes after this dialog closes.
                    app.save(settings)
                    models.start()
                } else models.pause()
            }, modifier = Modifier.testTag("setup.download")) {
                Text(stringResource(label))
            }
        }
    }, dismissButton = { TextButton(close, Modifier.testTag("setup.close")) { Text(stringResource(R.string.close)) } })
}
