package org.sglang.voxt

import android.animation.ValueAnimator
import android.content.Context
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Path
import android.os.SystemClock
import android.util.AttributeSet
import android.view.View
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin
import kotlin.math.sqrt

class KeyboardWave(context: Context, attributes: AttributeSet) : View(context, attributes) {
    private val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply { color = context.getColor(R.color.ink) }
    private val path = Path()
    private val density = resources.displayMetrics.density
    private var energy = 0f
    internal var peak = 0
        set(value) {
            field = value
            invalidate()
        }
    internal var paused = false
        set(value) {
            field = value
            invalidate()
        }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val animate = !paused && ValueAnimator.areAnimatorsEnabled()
        val seconds = if (animate) SystemClock.uptimeMillis() / 1000.0 else 0.9
        val middle = height / 2f
        val scale = minOf(middle * .86f, 52 * density)
        val target = if (paused) 0.04f else max(0.32f, sqrt(peak.coerceIn(0, 32768) / 32768f))
        energy += (target - energy) * if (animate) .32f else 1f
        for (layer in 0..2) {
            path.reset()
            path.moveTo(0f, middle)
            for (i in 1..120) {
                val fraction = i / 120f
                val amplitude = scale * energy * sin(PI * fraction)
                val wave = sin(PI * (fraction * (4.1 + layer * .45) - seconds * .95 + layer * .53)) *
                    (.78 + .22 * cos(PI * (fraction * 3 + seconds + layer)))
                path.lineTo(fraction * width, middle + (amplitude * wave).toFloat())
            }
            paint.style = Paint.Style.FILL
            paint.alpha = 12 + 5 * layer
            canvas.drawPath(path, paint)
            paint.style = Paint.Style.STROKE
            paint.strokeWidth = density * (1.15f + .39f * layer)
            paint.alpha = 72 + 71 * layer
            canvas.drawPath(path, paint)
        }
        if (animate && isShown) postInvalidateDelayed(32)
    }
}
