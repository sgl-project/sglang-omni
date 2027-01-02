package org.sglang.voxt

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.WindowInsets
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.ime
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.safeDrawing
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.layout.windowInsetsPadding
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.AutoAwesome
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.colorResource
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

internal enum class Tab(val label: Int, val icon: ImageVector) {
    VOICE(R.string.voice, Icons.Outlined.AutoAwesome), HISTORY(R.string.history, Icons.Outlined.History),
    SETTINGS(R.string.settings, Icons.Outlined.Settings),
}

@Composable
internal fun VoxtTheme(content: @Composable () -> Unit) {
    val dark = isSystemInDarkTheme()
    val ink = colorResource(R.color.ink)
    val canvas = colorResource(R.color.surface)
    val card = if (dark) Color(0xff1c1c1c) else Color.White
    val quiet = colorResource(R.color.quiet)
    val muted = colorResource(R.color.muted)
    val base = if (dark) darkColorScheme() else lightColorScheme()
    val colors = base.copy(primary = ink, onPrimary = canvas, primaryContainer = quiet, onPrimaryContainer = ink,
        secondary = ink, onSecondary = canvas, secondaryContainer = quiet, onSecondaryContainer = ink,
        background = canvas, onBackground = ink, surface = card, onSurface = ink, surfaceVariant = quiet,
        onSurfaceVariant = muted, outline = muted, outlineVariant = colorResource(R.color.rule), surfaceTint = card,
        surfaceContainer = card, surfaceContainerLow = card, surfaceContainerHigh = card, surfaceContainerHighest = quiet,
        inverseSurface = ink, inverseOnSurface = canvas, inversePrimary = canvas, error = ink, onError = canvas)
    MaterialTheme(colorScheme = colors) { CompositionLocalProvider(LocalContentColor provides ink, content = content) }
}

internal fun Modifier.readable(): Modifier = widthIn(max = 680.dp).fillMaxWidth()

@Composable
internal fun keyboard_visible() = WindowInsets.ime.getBottom(LocalDensity.current) > 0

@Composable
internal fun MainPage(workspace: Workspace, access: (Boolean) -> Unit) {
    val settings by workspace.app.preferences.collectAsState()
    val history by workspace.app.history.entries.collectAsState()
    val selection = remember(workspace.tab, workspace.detail) { mutableStateOf<Set<String>?>(null) }
    val colors = MaterialTheme.colorScheme
    val busy = workspace.voice.phase != Phase.READY
    BackHandler(settings.onboarded && (busy || workspace.tab != Tab.VOICE || workspace.draft.request.feature != Feature.TRANSCRIBE)) {
        when {
            busy -> workspace.dictation.request_cancel()
            workspace.tab == Tab.SETTINGS && workspace.section != null -> workspace.section = workspace.section?.parent
            workspace.tab == Tab.HISTORY && workspace.detail != null -> workspace.back_from_detail()
            workspace.tab != Tab.VOICE -> workspace.tab = Tab.VOICE
            else -> workspace.switch_mode(Feature.TRANSCRIBE)
        }
    }
    Column(Modifier.expose_test_tags().fillMaxSize().background(colors.background).windowInsetsPadding(WindowInsets.safeDrawing),
        horizontalAlignment = Alignment.CenterHorizontally) {
        if (!settings.onboarded || workspace.replaying_setup) {
            Welcome(workspace, settings, access)
        } else {
            if (!busy && workspace.highlights.isNotEmpty()) FeatureGuide(workspace)
            workspace.recording_review?.let { review ->
                androidx.compose.runtime.key(review) { ReviewRecordings(review, workspace, history, settings.for_session(Feature.SUMMARY)) }
            }
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.TopCenter) {
                when (workspace.tab) {
                    Tab.VOICE -> VoicePage(workspace, settings, history) { access(true) }
                    Tab.HISTORY -> HistoryPage(workspace, history, settings, selection)
                    Tab.SETTINGS -> SettingsPage(workspace, settings, history, access)
                }
            }
            if (!keyboard_visible() && selection.value == null) {
                Row(Modifier.padding(bottom = 6.dp).widthIn(max = 286.dp).fillMaxWidth().background(colors.surface, CircleShape).padding(horizontal = 6.dp)) {
                    Tab.entries.forEach { tab ->
                        NavigationBarItem(selected = tab == workspace.tab, enabled = !busy,
                            modifier = Modifier.testTag("tab.${tab.name.lowercase()}"),
                            onClick = {
                                workspace.tab = tab
                                workspace.section = null
                                workspace.detail = null
                            },
                            icon = { Icon(tab.icon, null, Modifier.size(23.dp)) },
                            label = { Text(stringResource(tab.label), fontSize = 12.sp) },
                            colors = NavigationBarItemDefaults.colors(indicatorColor = colors.surfaceVariant,
                                selectedIconColor = colors.primary, selectedTextColor = colors.primary,
                                unselectedIconColor = colors.onSurfaceVariant, unselectedTextColor = colors.onSurfaceVariant))
                    }
                }
            }
        }
    }
}
