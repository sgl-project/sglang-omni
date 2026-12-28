package org.sglang.voxt

import android.Manifest
import android.annotation.SuppressLint
import android.content.Intent
import android.content.pm.PackageManager
import android.inputmethodservice.InputMethodService
import android.os.SystemClock
import android.text.InputType
import android.view.KeyEvent
import android.view.MotionEvent
import android.view.View
import android.view.inputmethod.EditorInfo
import android.view.inputmethod.InputConnection
import android.view.inputmethod.InputMethodManager
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.updatePadding
import org.sglang.voxt.databinding.KeyboardBinding
import java.util.Locale

private const val HOLD_TO_TALK_MILLISECONDS = 550L
private const val SLIDE_DISTANCE_DP = 36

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
    private var selection_start = -1
    private var selection_end = -1
    private var translate = false
    private val feature: Feature get() = if (translate) Feature.TRANSLATE else Feature.TRANSCRIBE
    private var pressed_at_milliseconds: Long? = null
    private var display_language = ""
    private val permitted: Boolean
        get() = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED
    private val available: Boolean
        get() = currentInputEditorInfo?.let { allows_dictation(it.inputType) } == true
    private val dictation by lazy {
        Dictation(this, ::render) { text ->
            val original = destination
            destination = null
            original != null && original === currentInputConnection && available && isInputViewShown && insert(original, text)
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

    private fun undo() {
        val change = insertion ?: return
        forget_insertion()
        val editor = change.editor
        if (!available || !isInputViewShown || currentInputConnection !== editor || selection_start != change.end ||
            selection_end != change.end || !editor.getSelectedText(0).isNullOrEmpty() ||
            editor.getTextBeforeCursor(change.text.length, 0)?.toString() != change.text) return
        editor.beginBatchEdit()
        try {
            if (editor.setSelection(change.start, change.end)) editor.commitText(change.replaced, 1)
        } finally {
            editor.endBatchEdit()
        }
    }

    private fun forget_insertion() {
        if (insertion == null) return
        insertion = null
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
        screen.root.setBackgroundColor(getColor(R.color.surface))
        val bottom = screen.root.paddingBottom
        val side = screen.root.paddingLeft
        ViewCompat.setOnApplyWindowInsetsListener(screen.root) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.navigationBars() or WindowInsetsCompat.Type.displayCutout())
            view.updatePadding(left = side + bars.left, right = side + bars.right, bottom = bottom + bars.bottom)
            insets
        }
        screen.controls.microphone.setOnClickListener {
            when {
                !isInputViewShown || !available -> Unit
                !permitted -> open_voxt()
                dictation.state.phase == Phase.READY -> {
                    forget_insertion()
                    destination = currentInputConnection
                    val settings = voxt.preferences.value
                    val private_input = (currentInputEditorInfo?.imeOptions ?: 0) and EditorInfo.IME_FLAG_NO_PERSONALIZED_LEARNING != 0
                    dictation.start(request = WritingRequest(feature, target = settings.target), keyboard_mode = { feature }, private_input = private_input)
                }
                dictation.state.recording -> dictation.finish()
                else -> Unit
            }
        }
        val slide_distance = SLIDE_DISTANCE_DP * resources.displayMetrics.density
        var origin = 0f
        var started_in_translation = false
        fun choose(translation: Boolean) {
            if (translation == translate) return
            translate = translation
            if (dictation.state.recording) render(dictation.state) else reset()
        }
        screen.controls.microphone.setOnTouchListener { button, event ->
            when (event.actionMasked) {
                MotionEvent.ACTION_DOWN -> {
                    if (!isInputViewShown || !available || !permitted || dictation.state.phase != Phase.READY) return@setOnTouchListener false
                    pressed_at_milliseconds = event.downTime
                    origin = event.rawX
                    started_in_translation = translate
                    button.performClick()
                }
                MotionEvent.ACTION_MOVE -> {
                    if (pressed_at_milliseconds == null || !dictation.state.recording) return@setOnTouchListener false
                    val distance = event.rawX - origin
                    val settings = voxt.preferences.value
                    // An accidental slide must not route otherwise local speech to an online translator.
                    val online_translation = !settings.cleanup && settings.language_model == LanguageModel.SERVICE
                    choose(when {
                        distance > slide_distance && !online_translation && voxt.models.can_write(settings.language_model) -> true
                        distance < -slide_distance -> false
                        else -> started_in_translation
                    })
                }
                MotionEvent.ACTION_UP -> {
                    if (pressed_at_milliseconds == null) return@setOnTouchListener false
                    pressed_at_milliseconds = null
                    if (dictation.state.recording && event.eventTime - event.downTime >= HOLD_TO_TALK_MILLISECONDS) dictation.finish()
                }
                MotionEvent.ACTION_CANCEL -> {
                    if (pressed_at_milliseconds == null) return@setOnTouchListener false
                    reset()
                }
                else -> return@setOnTouchListener pressed_at_milliseconds != null
            }
            true
        }
        screen.controls.secondary.setOnClickListener {
            val take = dictation.state.retry
            when {
                dictation.state.phase != Phase.READY -> {
                    dictation.request_cancel()
                    if (dictation.state.phase == Phase.READY) destination = null
                }
                !available -> show_picker()
                !permitted -> open_voxt()
                insertion != null -> undo()
                take != null && isInputViewShown -> {
                    destination = currentInputConnection
                    dictation.start(request = WritingRequest(take.feature, target = take.target), keyboard_mode = { take.feature },
                        replay = voxt.history.audio(take.audio), previous = take)
                }
                else -> Unit
            }
        }
        screen.switchKeyboard.setOnClickListener { show_picker() }
        screen.open.setOnClickListener { reset(); open_voxt() }
        screen.transcribe.setOnClickListener { choose(false) }
        screen.translate.setOnClickListener { choose(true) }
        screen.controls.pause.setOnClickListener { if (dictation.state.recording) dictation.pause_or_resume() }
        screen.space.setOnClickListener { forget_insertion(); currentInputConnection?.commitText(" ", 1) }
        screen.enter.setOnClickListener { forget_insertion(); sendDownUpKeyEvents(KeyEvent.KEYCODE_ENTER) }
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

    private fun open_voxt() {
        startActivity(Intent(this, VoxtActivity::class.java).setAction("org.sglang.voxt.KEYBOARD").addFlags(Intent.FLAG_ACTIVITY_NEW_TASK))
    }

    private fun show_picker() {
        reset()
        getSystemService(InputMethodManager::class.java).showInputMethodPicker()
    }

    private fun render(state: VoiceState) {
        keyboard?.let { screen ->
            val controls = screen.controls
            when {
                !available -> {
                    controls.show(VoiceState(status = R.string.password), R.string.switch_keyboard)
                    controls.microphone.isEnabled = false
                    controls.microphone.alpha = 0.35f
                }
                !permitted -> {
                    controls.show(VoiceState(status = R.string.need_permission), R.string.open_app)
                    controls.microphone.contentDescription = screen.root.context.getString(R.string.open_app)
                    controls.microphone.alpha = 1f
                }
                else -> {
                    val secondary = when {
                        insertion != null -> R.string.undo
                        state.retry != null -> R.string.retry
                        else -> null
                    }
                    controls.show(state, secondary)
                    val pressed = pressed_at_milliseconds
                    if (pressed != null && state.phase == Phase.LISTENING && SystemClock.uptimeMillis() - pressed >= HOLD_TO_TALK_MILLISECONDS) {
                        controls.status.text = screen.root.context.getString(R.string.hold_release)
                    }
                    if (state.confirming_discard) controls.secondary.setText(R.string.discard_question)
                    if (state.status == R.string.ready || state.recording || state.status == R.string.finished && voxt.preferences.value.speech_model == SpeechModel.SYSTEM) {
                        val context = screen.root.context
                        val settings = voxt.preferences.value
                        val target = Locale.forLanguageTag(settings.target).getDisplayName(context.resources.configuration.locales[0])
                        val mode = when {
                            state.recording || state.status == R.string.finished -> controls.status.text
                            translate -> "${context.getString(R.string.translate)} → $target"
                            else -> context.getString(R.string.ready)
                        }
                        val online = settings.speech_model == SpeechModel.SERVICE || (translate || settings.cleanup) && settings.language_model == LanguageModel.SERVICE
                        controls.status.text = when {
                            translate && !voxt.models.can_write(settings.language_model) -> context.getString(R.string.writing_required)
                            online -> "$mode · ${context.getString(R.string.using_remote)}"
                            settings.speech_model == SpeechModel.SYSTEM -> "$mode · ${context.getString(R.string.system_keyboard)}"
                            else -> mode
                        }
                    }
                    controls.microphone.alpha = 1f
                }
            }
            val edit = available && state.phase == Phase.READY
            screen.transcribe.isEnabled = edit || available && state.recording
            screen.translate.isEnabled = screen.transcribe.isEnabled && (!state.recording || voxt.models.can_write(voxt.preferences.value.language_model))
            for (key in listOf(screen.delete, screen.space, screen.enter)) key.isEnabled = edit
            screen.transcribe.setBackgroundResource(if (!translate) R.drawable.keycap else 0)
            screen.translate.setBackgroundResource(if (translate) R.drawable.keycap else 0)
            screen.transcribe.isSelected = !translate
            screen.translate.isSelected = translate
        }
    }

    private fun reset() {
        pressed_at_milliseconds = null
        keyboard?.root?.cancelPendingInputEvents()
        insertion = null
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
        keyboard = null
        reset()
        super.onDestroy()
    }
}
