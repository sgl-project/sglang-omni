package org.sglang.voxt

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.Button
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp

@Composable
internal fun ModelSetup(app: Voxt, ready: @Composable () -> Unit) {
    val models = app.models.initial
    val status by models.progress.collectAsState()
    if (status.installed) {
        ready()
        return
    }
    val settings by app.preferences.collectAsState()
    val percent = status.percent
    val view = LocalView.current
    DisposableEffect(view, percent != null) {
        val previous = view.keepScreenOn
        view.keepScreenOn = previous || percent != null
        onDispose { view.keepScreenOn = previous }
    }
    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).windowInsetsPadding(WindowInsets.safeDrawing)
        .verticalScroll(rememberScrollState()).padding(24.dp).expose_test_tags(), horizontalAlignment = Alignment.CenterHorizontally) {
        Column(Modifier.readable(), verticalArrangement = Arrangement.spacedBy(16.dp)) {
            Caption(stringResource(R.string.app_name))
            Text(stringResource(R.string.initial_title), style = MaterialTheme.typography.headlineMedium)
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
            val label = when {
                percent != null -> R.string.pause
                status.error != null -> R.string.retry
                status.partial -> R.string.resume_download
                else -> R.string.download
            }
            Button(onClick = { if (percent == null) models.start() else models.pause() }, modifier = Modifier.fillMaxWidth().testTag("setup.download")) {
                Text(stringResource(label))
            }
        }
    }
}
