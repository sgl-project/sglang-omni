package org.sglang.voxt

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.cancel
import kotlinx.coroutines.launch
import java.util.UUID

private const val CHANNEL = "voice_recording"
private const val NOTIFICATION_ID = 1
private const val TAKE_ID = "recording_id"
private const val STOP = "stop"
private const val PAUSE = "pause"
private const val RESUME = "resume"
private const val CANCEL = "cancel"
private const val CONFIRM_CANCEL = "confirm_cancel"

internal data class BackgroundTake(val recording: Dictation, val phase: Phase, val id: String = UUID.randomUUID().toString(),
    val confirming_discard: Boolean = false)

internal fun Context.recording_notifications_enabled(): Boolean {
    val notifications = getSystemService(NotificationManager::class.java)
    return notifications.areNotificationsEnabled() && notifications.getNotificationChannel(CHANNEL)?.importance != NotificationManager.IMPORTANCE_NONE
}

internal fun Voxt.start_background_recording(recording: Dictation) {
    if (!recording_notifications_enabled() || background_take.value != null) return
    background_take.value = BackgroundTake(recording, Phase.LISTENING)
    try {
        startForegroundService(Intent(this, RecordingService::class.java))
    } catch (failure: IllegalStateException) {
        Log.w("Voxt", "Background recording unavailable (${failure.javaClass.simpleName})")
        background_take.value = null
    } catch (failure: SecurityException) {
        Log.w("Voxt", "Background recording permission unavailable")
        background_take.value = null
    }
}

class RecordingService : Service() {
    private val scope = CoroutineScope(Dispatchers.Main.immediate + Job())
    private var observer: Job? = null
    private var active_id: String? = null

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        val active = voxt.background_take.value
        if (active == null) {
            stopSelf(startId)
            return START_NOT_STICKY
        }
        if (intent?.getStringExtra(TAKE_ID) == active.id) {
            when (intent.action) {
                PAUSE -> if (active.phase == Phase.LISTENING) active.recording.pause_or_resume()
                RESUME -> if (active.phase == Phase.PAUSED) active.recording.pause_or_resume()
                STOP -> if (active.recording.state.recording) active.recording.finish()
                CANCEL, CONFIRM_CANCEL -> if (active.recording.state.recording && active.confirming_discard == (intent.action == CONFIRM_CANCEL)) {
                    active.recording.request_cancel()
                }
            }
        }
        if (observer == null) {
            val channel = NotificationChannel(CHANNEL, localized().getString(R.string.recording), NotificationManager.IMPORTANCE_LOW)
            getSystemService(NotificationManager::class.java).createNotificationChannel(channel)
            observer = scope.launch {
                voxt.background_take.collect { take ->
                    if (take == null) {
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        stopSelf()
                    } else {
                        active_id = take.id
                        val type = if (Build.VERSION.SDK_INT >= 30) ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE else 0
                        try {
                            ServiceCompat.startForeground(this@RecordingService, NOTIFICATION_ID, notification(take), type)
                        } catch (failure: SecurityException) {
                            Log.w("Voxt", "Unable to start microphone service")
                            stopSelf()
                        } catch (failure: IllegalStateException) {
                            Log.w("Voxt", "Microphone service restricted (${failure.javaClass.simpleName})")
                            stopSelf()
                        }
                    }
                }
            }
        }
        return START_NOT_STICKY
    }

    private fun notification(take: BackgroundTake): Notification {
        val context = localized()
        val open = Intent(this, VoxtActivity::class.java).addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP)
        val flags = PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        fun control(action: String): PendingIntent {
            val command = Intent(this, RecordingService::class.java).setAction(action).putExtra(TAKE_ID, take.id)
            return PendingIntent.getService(this, take.id.hashCode(), command, flags)
        }
        val paused = take.phase == Phase.PAUSED
        val title = when (take.phase) {
            Phase.LISTENING -> R.string.recording_now
            Phase.PAUSED -> R.string.recording_paused
            else -> take.recording.state.status
        }
        val builder = NotificationCompat.Builder(context, CHANNEL)
            .setSmallIcon(R.drawable.launcher_mic).setContentTitle(context.getString(title))
            .setContentText(context.getString(R.string.open_app)).setOnlyAlertOnce(true)
            .setForegroundServiceBehavior(NotificationCompat.FOREGROUND_SERVICE_IMMEDIATE)
            .setOngoing(true).setContentIntent(PendingIntent.getActivity(this, 0, open, flags))
        if (take.recording.state.recording) {
            builder.addAction(0, context.getString(if (paused) R.string.resume else R.string.pause), control(if (paused) RESUME else PAUSE))
            builder.addAction(0, context.getString(R.string.stop), control(STOP))
            val cancel_label = if (take.confirming_discard) R.string.discard_question else R.string.cancel
            builder.addAction(0, context.getString(cancel_label), control(if (take.confirming_discard) CONFIRM_CANCEL else CANCEL))
        }
        return builder.build()
    }

    override fun onDestroy() {
        scope.cancel()
        val take = voxt.background_take.value
        if (take != null && take.id == active_id) {
            voxt.background_take.value = null
            take.recording.interrupt(R.string.paused_background)
        }
        super.onDestroy()
    }
}
