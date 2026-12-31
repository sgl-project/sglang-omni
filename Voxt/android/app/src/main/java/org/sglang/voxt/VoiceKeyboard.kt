package org.sglang.voxt

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.content.res.ColorStateList
import android.inputmethodservice.InputMethodService
import android.os.SystemClock
import android.text.InputType
import android.view.HapticFeedbackConstants
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import android.widget.FrameLayout
import android.widget.LinearLayout
import android.widget.PopupMenu
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.isVisible
import androidx.core.view.updateLayoutParams
import androidx.core.view.updatePadding
import org.sglang.voxt.databinding.KeyboardBinding
import java.util.Locale

private const val HOLD_TO_TALK_MILLISECONDS = 550L
private const val DELETE_DELAY_MILLISECONDS = 360L
private const val DELETE_REPEAT_MILLISECONDS = 75L

internal fun keyboard_action(options: Int): Int {
    if (options and EditorInfo.IME_FLAG_NO_ENTER_ACTION != 0) return EditorInfo.IME_ACTION_NONE
    return when (val action = options and EditorInfo.IME_MASK_ACTION) {
        EditorInfo.IME_ACTION_GO, EditorInfo.IME_ACTION_SEARCH, EditorInfo.IME_ACTION_SEND,
        EditorInfo.IME_ACTION_NEXT, EditorInfo.IME_ACTION_DONE, EditorInfo.IME_ACTION_PREVIOUS -> action
        else -> EditorInfo.IME_ACTION_NONE
    }
}

internal fun keyboard_text(answer: String, previous: Char?): String {
    fun latin(character: Char?) = character != null && character.code < 128 && character.isLetterOrDigit()
    val separator = latin(previous) || previous != null && previous in ".,!?;:"
    return if (separator && latin(answer.firstOrNull())) " $answer" else answer
}

private data class Insertion(val editor: InputConnection, val start: Int, val text: String, val replaced: String) {
    val end get() = start + text.length
}

internal fun allows_dictation(input_type: Int): Boolean = when (input_type and InputType.TYPE_MASK_CLASS) {
    InputType.TYPE_CLASS_TEXT -> when (input_type and InputType.TYPE_MASK_VARIATION) {
        InputType.TYPE_TEXT_VARIATION_PASSWORD,
        InputType.TYPE_TEXT_VARIATION_VISIBLE_PASSWORD,
        InputType.TYPE_TEXT_VARIATION_WEB_PASSWORD -> false
        else -> true
    }
    InputType.TYPE_CLASS_NUMBER -> input_type and InputType.TYPE_MASK_VARIATION != InputType.TYPE_NUMBER_VARIATION_PASSWORD
    InputType.TYPE_NULL -> false
    else -> true
}

class VoiceKeyboard : InputMethodService() {
    private var keyboard: KeyboardBinding? = null
    private var destination: InputConnection? = null
    private var insertion: Insertion? = null
    private var recovery: String? = null
    private var pending_replacement: Insertion? = null
    private var input_menu: PopupMenu? = null
    private var selection_start = -1
    private var selection_end = -1
    private var translate = false
    private val feature: Feature get() = if (translate) Feature.TRANSLATE else Feature.TRANSCRIBE
    private var pressed_at_milliseconds: Long? = null
    private var scrolled_back = false
    private val repeat_delete = object : Runnable {
        override fun run() {
            val key = keyboard?.delete ?: return
            if (!key.isPressed || !isInputViewShown || !key.isShown || !available) return
            key.performClick()
            key.postDelayed(this, DELETE_REPEAT_MILLISECONDS)
        }
    }
    private var display_language = ""
    private val permitted: Boolean
        get() = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    private val available: Boolean
        get() = currentInputEditorInfo?.let { allows_dictation(it.inputType) } == true
    private val configured: Boolean
        get() = voxt.preferences.value.let { it.speech_choice != null && (!translate || it.language_choice != null) }
    private val dictation by lazy {
        Dictation(this, ::render) { text ->
            val original = destination
            destination = null
            if (original == null || original !== currentInputConnection || !available || !isInputViewShown) false
            else insert(original, text).also { if (!it) recovery = text }
        }
    }

    private fun insert(editor: InputConnection, answer: String): Boolean {
        val start = minOf(selection_start, selection_end)
        val selected = if (selection_start == selection_end) "" else editor.getSelectedText(0)?.toString()
        val text = keyboard_text(answer, editor.getTextBeforeCursor(1, 0)?.lastOrNull())
        if (!editor.commitText(text, 1)) return false
        if (start >= 0 && selected != null && selected.length == maxOf(selection_start, selection_end) - start &&
            editor.getTextBeforeCursor(text.length, 0)?.toString() == text) {
            insertion = Insertion(editor, start, text, selected)
        }
        return true
    }

    private fun at_insertion(change: Insertion): Boolean =
        available && isInputViewShown && currentInputConnection === change.editor && selection_start == change.end &&
            selection_end == change.end && change.editor.getSelectedText(0).isNullOrEmpty() &&
            change.editor.getTextBeforeCursor(change.text.length, 0)?.toString() == change.text

    // A confirmed re-polish can replace the raw insertion only while it is still intact at the caret.
    private fun restore(editor: InputConnection, answer: String): Boolean {
        val change = pending_replacement ?: return insert(editor, answer)
        if (change !== insertion || !at_insertion(change)) return false
        val text = if (change.text.startsWith(' ')) " $answer" else answer
        editor.beginBatchEdit()
        try {
            if (!editor.setSelection(change.start, change.end)) return false
            if (!editor.commitText(text, 1)) {
                editor.setSelection(change.end, change.end)
                return false
            }
            insertion = change.copy(text = text)
            return true
        } finally {
            editor.endBatchEdit()
        }
    }

    private fun undo() {
        val change = insertion ?: return
        forget_insertion()
        val editor = change.editor
        if (!at_insertion(change)) return
        editor.beginBatchEdit()
        try {
            if (editor.setSelection(change.start, change.end) && editor.commitText(change.replaced, 1)) {
                recovery = change.text.trimStart()
                render(dictation.state)
            }
        } finally {
            editor.endBatchEdit()
        }
    }

    private fun forget_insertion() {
        if (insertion == null) return
        insertion = null
        if (pending_replacement != null) {
            pending_replacement = null
            recovery = null
        }
        if (dictation.state.phase == Phase.READY) render(dictation.state)
    }

    override fun onUpdateSelection(oldSelStart: Int, oldSelEnd: Int, newSelStart: Int, newSelEnd: Int, candidatesStart: Int, candidatesEnd: Int) {
        super.onUpdateSelection(oldSelStart, oldSelEnd, newSelStart, newSelEnd, candidatesStart, candidatesEnd)
        selection_start = newSelStart
        selection_end = newSelEnd
        if (newSelStart != insertion?.end || newSelEnd != newSelStart) forget_insertion()
    }

    override fun onEvaluateFullscreenMode(): Boolean = false

    // Touch delegates to performClick so accessibility actions and taps use the same start and stop logic.
    @SuppressLint("ClickableViewAccessibility")
    override fun onCreateInputView(): View {
        display_language = voxt.preferences.value.app_language
        val screen = KeyboardBinding.inflate(layoutInflater.cloneInContext(localized()))
        keyboard = screen
        val bottom = screen.root.paddingBottom
        val side = screen.root.paddingLeft
        ViewCompat.setOnApplyWindowInsetsListener(screen.root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout())
            view.updatePadding(left = side + bars.left, right = side + bars.right, bottom = bottom + bars.bottom)
            insets
        }
        screen.microphone.setOnClickListener {
            when {
                !isInputViewShown || !available -> Unit
                dictation.state.recording -> dictation.finish()
                !configured || !permitted -> open_voxt()
                dictation.state.phase == Phase.READY -> {
                    forget_insertion()
                    recovery = null
                    destination = currentInputConnection
                    val settings = voxt.preferences.value
                    val private_input = (currentInputEditorInfo?.imeOptions ?: 0) and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING != 0
                    dictation.start(request = WritingRequest(feature, target = settings.target), keyboard_mode = { feature }, private_input = private_input)
                }
                else -> Unit
            }
        }
        fun choose(translation: Boolean) {
            if (translation == translate) return
            if (dictation.state.recording && translation && voxt.preferences.value.language_choice == null) return
            translate = translation
            screen.pad.performHapticFeedback(HapticFeedbackConstants.CLOCK_TICK)
            render(dictation.state)
        }
        var down_x = 0f
        var down_y = 0f
        val density = resources.displayMetrics.density
        for (key in listOf(screen.transcribe, screen.translate)) {
            key.setOnTouchListener { _, event ->
                when (event.actionMasked) {
                    MotionEvent.ACTION_DOWN -> down_x = event.rawX
                    MotionEvent.ACTION_UP -> if (kotlin.math.abs(event.rawX - down_x) > 18 * density) {
                        choose(event.rawX > down_x)
                        key.isPressed = false
                        return@setOnTouchListener true
                    }
                }
                false
            }
        }
        screen.mode.setOnClickListener { if (dictation.state.recording) choose(!translate) }
        screen.partial.setOnClickListener { if (dictation.state.recording) dictation.finish() }
        screen.captions.setOnScrollChangeListener { view, _, y, _, old_y ->
            val above = view.canScrollVertically(1) && (scrolled_back || y < old_y)
            if (above != scrolled_back && dictation.state.recording) {
                scrolled_back = above
                render(dictation.state)
            }
        }
        screen.jump.setOnClickListener {
            scrolled_back = false
            screen.captions.scrollTo(0, screen.partial.height)
            render(dictation.state)
        }
        var finishing_tap = false
        screen.microphone.setOnTouchListener { button, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    if (!isInputViewShown || !available || !permitted || !configured) return@setOnTouchListener false
                    finishing_tap = dictation.state.recording
                    down_x = event.rawX
                    down_y = event.rawY
                    pressed_at_milliseconds = event.downTime
                    button.drawableHotspotChanged(event.x, event.y)
                    button.isPressed = true
                    button.performHapticFeedback(HapticFeedbackConstants.KEYBOARD_PRESS)
                    screen.pad.animate().scaleX(0.975f).scaleY(0.975f).setDuration(90).start()
                    if (!finishing_tap) button.performClick()
                }
                MotionEvent.ACTION_UP -> {
                    if (pressed_at_milliseconds == null) return@setOnTouchListener false
                    pressed_at_milliseconds = null
                    button.isPressed = false
                    screen.pad.animate().scaleX(1f).scaleY(1f).setDuration(170).start()
                    val finish = if (finishing_tap) kotlin.math.hypot(event.rawX - down_x, event.rawY - down_y) < 28 * density
                        else event.eventTime - event.downTime >= HOLD_TO_TALK_MILLISECONDS
                    if (dictation.state.recording && finish) button.performClick()
                }
                MotionEvent.ACTION_CANCEL -> {
                    if (pressed_at_milliseconds == null) return@setOnTouchListener false
                    if (!finishing_tap) reset() else release_pad()
                }
                else -> return@setOnTouchListener pressed_at_milliseconds != null
            }
            true
        }
        screen.cancel.setOnClickListener {
            if (dictation.state.phase != Phase.READY) dictation.request_cancel()
            if (dictation.state.phase == Phase.READY) destination = null
        }
        screen.secondary.setOnClickListener {
            val take = dictation.state.retry
            when {
                dictation.state.phase != Phase.READY -> Unit
                !available -> show_picker()
                !configured || !permitted -> open_voxt()
                insertion != null -> undo()
                take != null && isInputViewShown -> {
                    destination = currentInputConnection
                    dictation.start(request = WritingRequest(take.feature, target = take.target), keyboard_mode = { take.feature },
                        replay = voxt.history.audio(take.audio), previous = take)
                }
                else -> Unit
            }
        }
        screen.restore.setOnClickListener {
            val text = recovery ?: return@setOnClickListener
            val editor = currentInputConnection ?: return@setOnClickListener
            if (available && isInputViewShown && dictation.state.phase == Phase.READY && restore(editor, text)) {
                recovery = null
                pending_replacement = null
                render(dictation.state)
            }
        }
        screen.cleanup.setOnClickListener {
            if (!isInputViewShown || !available) return@setOnClickListener
            if (dictation.state.can_use_raw) dictation.use_raw_now()
            else {
                val change = insertion ?: return@setOnClickListener
                dictation.retry_cleanup { text ->
                    if (insertion === change && at_insertion(change)) {
                        pending_replacement = change
                        recovery = text
                    }
                }
            }
        }
        screen.dismiss.setOnClickListener { recovery = null; pending_replacement = null; render(dictation.state) }
        screen.input.setOnClickListener {
            val microphones = dictation.state.microphones
            if (!dictation.state.recording || microphones.inputs.size < 2) return@setOnClickListener
            input_menu = PopupMenu(screen.root.context, screen.input).apply {
                for ((index, input) in (listOf(null) + microphones.inputs).withIndex()) {
                    val title = input?.label(screen.root.context) ?: screen.root.context.getString(R.string.mic_auto)
                    menu.add(0, index, index, title).apply {
                        isCheckable = true
                        isChecked = microphones.preferred == input?.id
                        setOnMenuItemClickListener { dictation.choose_microphone(input?.id); true }
                    }
                }
                setOnDismissListener { input_menu = null }
                show()
            }
        }
        screen.switchKeyboard.setOnClickListener { show_picker() }
        screen.open.setOnClickListener { reset(); open_voxt() }
        screen.transcribe.setOnClickListener { choose(false) }
        screen.translate.setOnClickListener { choose(true) }
        screen.pause.setOnClickListener { if (dictation.state.recording) dictation.pause_or_resume() }
        screen.space.setOnClickListener { forget_insertion(); currentInputConnection?.commitText(" ", 1) }
        screen.enter.setOnClickListener {
            forget_insertion()
            val action = keyboard_action(currentInputEditorInfo?.imeOptions ?: 0)
            if (action == EditorInfo.IME_ACTION_NONE) sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER)
            else currentInputConnection?.performEditorAction(action)
        }
        screen.delete.setOnTouchListener { key, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    key.isPressed = true
                    key.performClick()
                    key.postDelayed(repeat_delete, DELETE_DELAY_MILLISECONDS)
                }
                MotionEvent.ACTION_UP, MotionEvent.ACTION_CANCEL -> {
                    key.isPressed = false
                    key.removeCallbacks(repeat_delete)
                }
            }
            true
        }
        screen.delete.setOnClickListener {
            forget_insertion()
            currentInputConnection?.let { editor ->
                when {
                    !editor.getSelectedText(0).isNullOrEmpty() -> editor.commitText("", 1)
                    else -> editor.deleteSurroundingTextInCodePoints(1, 0)
                }
            }
        }
        return screen.root
    }

    private fun release_pad() {
        pressed_at_milliseconds = null
        keyboard?.apply {
            microphone.isPressed = false
            pad.animate().scaleX(1f).scaleY(1f).setDuration(0).start()
        }
    }

    private fun open_voxt() {
        val action = if (configured) "org.sglang.voxt.KEYBOARD" else PROVIDERS_ACTION
        startActivity(Intent(this, VoxtActivity::class.java).setAction(action).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }

    private fun show_picker() {
        reset()
        getSystemService(InputMethodManager::class.java).showInputMethodPicker()
    }

    private fun render(state: VoiceState) {
        keyboard?.let { screen ->
            val context = screen.root.context
            val settings = voxt.preferences.value
            val ready = state.phase == Phase.READY
            val edit = available && ready
            val busy = !ready && !state.recording
            val pressed = pressed_at_milliseconds
            screen.root.keepScreenOn = state.recording
            screen.toolbar.isVisible = ready
            screen.idle.isVisible = ready
            screen.stage.isVisible = !ready
            screen.status.text = when {
                !available -> context.getString(R.string.password)
                ready && !configured -> context.getString(R.string.keyboard_setup)
                ready && !permitted -> context.getString(R.string.need_permission)
                !ready -> ""
                state.status == R.string.finished && settings.show_timings -> context.getString(R.string.finished, state.wait_milliseconds / 1000.0)
                state.status == R.string.ready || state.status == R.string.finished -> context.getString(R.string.keyboard_tap)
                else -> context.getString(state.status)
            }
            screen.target.isVisible = translate && edit && configured && permitted
            if (screen.target.isVisible) screen.target.text = context.getString(R.string.key_target, context.getString(R.string.translate),
                Locale.forLanguageTag(settings.target).getDisplayName(context.resources.configuration.locales[0]))
            screen.hint.text = when {
                !state.recording || scrolled_back -> ""
                state.microphones.unavailable -> context.getString(R.string.mic_unavailable)
                state.phase == Phase.PAUSED -> state.recording_label(context)
                state.recording && pressed != null && SystemClock.uptimeMillis() - pressed >= HOLD_TO_TALK_MILLISECONDS -> context.getString(R.string.hold_release)
                else -> context.getString(R.string.keyboard_stop)
            }
            screen.hint.isVisible = state.recording
            val captions = !ready && available && state.transcript.isNotBlank()
            if (!captions || !state.recording) scrolled_back = false
            if (screen.captions.isVisible != captions) {
                screen.captions.isVisible = captions
                screen.wave.updateLayoutParams<LinearLayout.LayoutParams> {
                    height = if (captions) (28 * resources.displayMetrics.density).toInt() else 0
                    weight = if (captions) 0f else 1f
                }
            }
            if (screen.partial.text.toString() != state.transcript) {
                screen.partial.text = state.transcript
                if (captions && !scrolled_back) screen.captions.post {
                    if (!scrolled_back) screen.captions.scrollTo(0, screen.partial.height)
                }
            }
            screen.partial.alpha = if (busy) .55f else 1f
            screen.wave.isVisible = state.recording
            screen.wave.paused = state.phase == Phase.PAUSED
            screen.wave.peak = state.peak
            screen.progress.isVisible = busy
            screen.microphone.isEnabled = available && !busy
            val description = context.getString(when {
                !available -> R.string.password
                !configured || !permitted -> R.string.open_app
                state.recording -> R.string.stop
                else -> R.string.start
            })
            screen.microphone.contentDescription = if (edit && configured && permitted) "$description. ${context.getString(R.string.using_remote)}" else description
            screen.recovery.isVisible = edit && recovery != null
            screen.restore.text = recovery?.let { "${context.getString(R.string.keyboard_recover)}  ${it.lineSequence().first().take(80)}" }
            screen.cancel.isVisible = !ready
            if (screen.cancel.isSelected != state.confirming_discard) {
                screen.cancel.isSelected = state.confirming_discard
                screen.recording.updateLayoutParams<FrameLayout.LayoutParams> {
                    marginStart = ((if (state.confirming_discard) 102 else 54) * resources.displayMetrics.density).toInt()
                    marginEnd = marginStart
                }
            }
            screen.cancel.setText(if (state.confirming_discard) R.string.discard_question else R.string.key_dismiss)
            screen.cancel.textSize = if (state.confirming_discard) 13f else 22f
            screen.cancel.contentDescription = context.getString(if (state.confirming_discard) R.string.discard_question else R.string.cancel)
            screen.switchKeyboard.isVisible = ready
            val retry_cleanup = edit && state.failed_cleanup != null && settings.cleaning && recovery == null && insertion != null
            screen.secondary.isVisible = edit && !retry_cleanup && configured && permitted && (insertion != null || state.retry != null)
            screen.secondary.setText(if (insertion != null) R.string.undo else R.string.retry)
            screen.secondary.setCompoundDrawablesRelativeWithIntrinsicBounds(if (insertion != null) R.drawable.key_undo else 0, 0, 0, 0)
            screen.cleanup.isVisible = state.can_use_raw || retry_cleanup
            screen.cleanup.setText(if (retry_cleanup) R.string.keyboard_repolish else R.string.use_raw_now)
            screen.space.isVisible = ready && !retry_cleanup && !screen.secondary.isVisible
            screen.enter.isVisible = ready
            screen.pause.isVisible = state.recording
            val paused = state.phase == Phase.PAUSED
            screen.pause.setImageResource(if (paused) android.R.drawable.ic_media_play else android.R.drawable.ic_media_pause)
            screen.pause.contentDescription = context.getString(if (paused) R.string.resume else R.string.pause)
            screen.processing.isVisible = busy && !state.can_use_raw
            if (screen.processing.isVisible) screen.processing.setText(state.status)
            screen.jump.isVisible = state.recording && scrolled_back
            screen.recording.isVisible = state.recording && !scrolled_back
            if (state.recording) {
                val time = String.format(Locale.ROOT, "%d:%02d", state.elapsed_seconds / 60, state.elapsed_seconds % 60)
                val mode = context.getString(R.string.key_mode_time, context.getString(feature.title), time)
                screen.mode.text = if (state.confirming_discard) time else mode
                screen.mode.contentDescription = mode
                screen.mode.isEnabled = settings.language_choice != null
            }
            screen.input.isVisible = state.recording && !state.confirming_discard && state.microphones.inputs.size > 1
            val label = state.microphones.active?.label(context) ?: context.getString(R.string.mic_auto)
            screen.input.text = context.getString(R.string.key_input_menu, label)
            if (!screen.input.isVisible || !screen.recording.isVisible) input_menu?.dismiss()
            if (!ready) return
            for (key in listOf(screen.delete, screen.space, screen.enter, screen.transcribe, screen.translate)) key.isEnabled = edit
            for (key in listOf(screen.transcribe, screen.translate)) {
                key.isSelected = (key === screen.translate) == translate
                key.setTextColor(getColor(if (key.isSelected) R.color.on_ink else R.color.key_label))
            }
            val action = keyboard_action(currentInputEditorInfo?.imeOptions ?: 0)
            val submit = action in listOf(EditorInfo.IME_ACTION_GO, EditorInfo.IME_ACTION_SEARCH, EditorInfo.IME_ACTION_SEND, EditorInfo.IME_ACTION_DONE)
            val title = getTextForImeAction(action)
            screen.enter.text = title
            screen.enter.foreground = if (title == null) context.getDrawable(R.drawable.key_return) else null
            screen.enter.contentDescription = title ?: context.getString(R.string.enter)
            screen.enter.backgroundTintList = ColorStateList.valueOf(getColor(if (submit) R.color.ink else R.color.key_fill))
            screen.enter.setTextColor(getColor(if (submit) R.color.on_ink else R.color.ink))
        }
    }

    private fun reset() {
        release_pad()
        keyboard?.delete?.apply { removeCallbacks(repeat_delete); isPressed = false }
        input_menu?.dismiss()
        keyboard?.root?.cancelPendingInputEvents()
        insertion = null
        recovery = null
        pending_replacement = null
        destination = null
        dictation.cancel()
    }

    override fun onStartInput(attribute: EditorInfo?, restarting: Boolean) {
        super.onStartInput(attribute, restarting)
        selection_start = attribute?.initialSelStart ?: -1
        selection_end = attribute?.initialSelEnd ?: -1
        reset()
    }

    override fun onStartInputView(editorInfo: EditorInfo?, restarting: Boolean) {
        super.onStartInputView(editorInfo, restarting)
        if (display_language != voxt.preferences.value.app_language) setInputView(onCreateInputView())
        reset()
    }

    override fun onFinishInputView(finishingInput: Boolean) {
        reset()
        super.onFinishInputView(finishingInput)
    }

    override fun onFinishInput() {
        reset()
        super.onFinishInput()
    }

    override fun onWindowHidden() {
        reset()
        super.onWindowHidden()
    }

    override fun onDestroy() {
        reset()
        keyboard = null
        super.onDestroy()
    }
}
