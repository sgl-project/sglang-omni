package org.sglang.voxt

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.graphics.Rect
import android.graphics.Typeface
import androidx.compose.foundation.Image
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.produceState
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.testTag
import androidx.compose.ui.res.stringResource
import androidx.compose.ui.unit.dp
import androidx.core.graphics.createBitmap
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.text.NumberFormat
import kotlin.math.roundToInt

internal fun Entry.summary_source(): String {
    val transcript = if (meeting.multiple && text == original) meeting.transcript() else text
    return if (notes.isBlank()) transcript else "$transcript\n\n$notes"
}

private const val TYPING_UNITS_PER_MINUTE = 38.0
private const val POSTER_WIDTH_PIXELS = 1080
private const val POSTER_HEIGHT_PIXELS = 1260

internal data class VoiceInsights(val sessions: Int = 0, val words: Int = 0, val seconds: Long = 0, val longest_seconds: Long = 0) {
    val saved_minutes: Int get() = (words / TYPING_UNITS_PER_MINUTE - seconds / 60.0).roundToInt().coerceAtLeast(0)
    val speed_multiplier: Double? get() {
        if (seconds < 10 || words < 15) return null
        val speed = words * 60.0 / seconds / TYPING_UNITS_PER_MINUTE
        return speed.takeIf { it >= 1.2 }?.coerceAtMost(6.0)
    }
}

internal fun count_units(text: String): Int {
    var words = 0
    var inside_word = false
    for (character in text) {
        val ideograph = character in '\u3400'..'\u4dbf' || character in '\u4e00'..'\u9fff'
        val letter = !ideograph && character.isLetterOrDigit()
        if (ideograph || letter && !inside_word) words++
        inside_word = letter
    }
    return words
}

internal fun insights_for(history: List<Entry>, archived: VoiceInsights = VoiceInsights()): VoiceInsights {
    val sessions = history.filter { !it.unfinished && it.feature != Feature.SUMMARY }
    val words = sessions.sumOf { count_units(it.text) }
    val seconds = sessions.sumOf { it.duration_seconds.coerceAtLeast(0) }
    return VoiceInsights(archived.sessions + sessions.size, archived.words + words, archived.seconds + seconds,
        maxOf(archived.longest_seconds, sessions.maxOfOrNull { it.duration_seconds } ?: 0))
}

@Composable
internal fun Insights(history: List<Entry>, dismiss: () -> Unit) {
    val context = LocalContext.current
    var sharing by rememberSaveable { mutableStateOf(false) }
    val archived by context.voxt.history.archived.collectAsState()
    val totals = remember(history, archived) { insights_for(history, archived) }
    val values = listOfNotNull(
        R.string.words_count to NumberFormat.getIntegerInstance(LocalConfiguration.current.locales[0]).format(totals.words),
        R.string.speaking_time to stringResource(R.string.seconds, totals.seconds),
        R.string.sessions_count to totals.sessions.toString(),
        totals.saved_minutes.takeIf { it > 0 }?.let { R.string.time_saved to stringResource(R.string.minutes, it) },
        totals.longest_seconds.takeIf { it >= 15 }?.let { R.string.longest_recording to stringResource(R.string.seconds, it) },
        totals.speed_multiplier?.let { R.string.typing_speed to stringResource(R.string.multiplier, it) },
    )
    if (sharing) {
        ShareInsights(values) { sharing = false }
        return
    }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.insights)) },
        text = {
            Column(Modifier.testTag("history.insights.metrics").verticalScroll(rememberScrollState())) {
                values.forEach { (title, value) -> Line(stringResource(title), value = value) }
                Caption(stringResource(R.string.insights_hint))
            }
        }, confirmButton = { TextButton(dismiss, Modifier.testTag("dialog.close")) { Text(stringResource(R.string.done)) } },
        dismissButton = {
            TextButton({ sharing = true }, Modifier.testTag("history.insights.share")) { Text(stringResource(R.string.share)) }
        })
}

@Composable
private fun ShareInsights(values: List<Pair<Int, String>>, dismiss: () -> Unit) {
    val context = LocalContext.current
    val scope = rememberCoroutineScope()
    val poster by produceState<Bitmap?>(null, context, values) {
        value = withContext(Dispatchers.Default) { context.insights_poster(values) }
    }
    var writing by remember { mutableStateOf(false) }
    val description = values.joinToString("\n") { (title, value) -> "${context.getString(title)} · $value" }
    AlertDialog(onDismissRequest = dismiss, modifier = Modifier.expose_test_tags(), title = { Text(stringResource(R.string.share_insights)) },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState())) {
                poster?.let { preview ->
                    Image(preview.asImageBitmap(), description, Modifier.fillMaxWidth().clip(RoundedCornerShape(16.dp)).testTag("history.insights.preview"))
                    Button({
                        writing = true
                        scope.launch {
                            try {
                                context.share_file("png", "image/png") { check(preview.compress(Bitmap.CompressFormat.PNG, 100, it)) }
                            } finally {
                                writing = false
                            }
                        }
                    }, Modifier.fillMaxWidth().testTag("history.insights.poster"), enabled = !writing) { Text(stringResource(R.string.share_poster)) }
                }
                TextButton({ context.share_text("Voxt\n$description\nhttps://${context.getString(R.string.voxt_website)}") },
                    Modifier.fillMaxWidth().testTag("history.insights.text")) { Text(stringResource(R.string.share_as_text)) }
            }
        }, confirmButton = { TextButton(dismiss, Modifier.testTag("dialog.close")) { Text(stringResource(R.string.done)) } })
}

private fun Context.insights_poster(values: List<Pair<Int, String>>): Bitmap {
    val bitmap = createBitmap(POSTER_WIDTH_PIXELS, POSTER_HEIGHT_PIXELS)
    val canvas = Canvas(bitmap)
    canvas.drawColor(Color.rgb(24, 24, 24))
    val paint = Paint(Paint.ANTI_ALIAS_FLAG)
    fun label(text: String, baseline: Float, size: Float, end: Boolean = false, muted: Boolean = false, width: Float = 900f) {
        paint.color = if (muted) Color.LTGRAY else Color.WHITE
        paint.typeface = if (muted) Typeface.DEFAULT else Typeface.DEFAULT_BOLD
        paint.textAlign = if (end) Paint.Align.RIGHT else Paint.Align.LEFT
        paint.textSize = size
        if (paint.measureText(text) > width) paint.textSize = size * width / paint.measureText(text)
        canvas.drawText(text, if (end) 1008f else 72f, baseline, paint)
    }
    label("V O X T", 104f, 40f)
    label(getString(R.string.insights), 104f, 36f, end = true, muted = true)
    label(values.first().second, 322f, 164f)
    label(getString(R.string.words_count), 392f, 44f, muted = true)
    for ((index, metric) in values.drop(1).withIndex()) {
        val baseline = 530f + index * 93f
        label(getString(metric.first), baseline, 39f, muted = true, width = 556f)
        label(metric.second, baseline, 45f, end = true, width = 342f)
    }
    paint.color = Color.DKGRAY
    canvas.drawLine(72f, 974f, 1008f, 974f, paint)
    label(getString(R.string.poster_tagline), 1094f, 43f, width = 682f)
    label(getString(R.string.voxt_website), 1162f, 37f, muted = true)
    val code = BitmapFactory.decodeResource(resources, R.drawable.voxt_web)
    paint.color = Color.WHITE
    canvas.drawRoundRect(788f, 1012f, 1010f, 1234f, 18f, 18f, paint)
    paint.isFilterBitmap = false
    canvas.drawBitmap(code, null, Rect(806, 1030, 992, 1216), paint)
    return bitmap
}
