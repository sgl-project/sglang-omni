package org.sglang.voxt

import android.annotation.SuppressLint
import android.app.PendingIntent
import android.app.StatusBarManager
import android.content.ComponentName
import android.content.Intent
import android.graphics.drawable.Icon
import android.os.Build
import android.service.quicksettings.TileService
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource

internal const val TILE_ACTIVITY = "org.sglang.voxt.RecordFromTile"
internal const val RECORD_ACTION = "org.sglang.voxt.RECORD"

class RecordingTile : TileService() {
    override fun onClick() {
        super.onClick()
        if (isLocked) unlockAndRun(::open_recording) else open_recording()
    }

    private fun open_recording() {
        val open = Intent(RECORD_ACTION).setClassName(this, TILE_ACTIVITY)
            .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP)
        if (Build.VERSION.SDK_INT >= 34) {
            val pending = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_ONE_SHOT)
            startActivityAndCollapse(pending)
        } else {
            // Android 9–13 have only the Intent overload.
            @SuppressLint("StartActivityAndCollapseDeprecated")
            @Suppress("DEPRECATION")
            startActivityAndCollapse(open)
        }
    }
}

@Composable
internal fun RecordingTileSetup() {
    val context = LocalContext.current
    var added by remember { mutableStateOf(false) }
    if (Build.VERSION.SDK_INT >= 33) {
        Group {
            Line(stringResource(R.string.add_tile), Modifier.testTag("shortcuts.addTile"), selected = added) {
                context.getSystemService(StatusBarManager::class.java).requestAddTileService(
                    ComponentName(context, RecordingTile::class.java), context.getString(R.string.tile_name),
                    Icon.createWithResource(context, R.drawable.launcher_mic), context.mainExecutor,
                ) { result ->
                    added = result == StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_ADDED ||
                        result == StatusBarManager.TILE_ADD_REQUEST_RESULT_TILE_ALREADY_ADDED
                }
            }
        }
    }
    Caption(stringResource(R.string.tile_help), Modifier.testTag("shortcuts.tileHelp"))
}
