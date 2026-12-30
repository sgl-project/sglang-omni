import SwiftUI
import VoxtBridge
import VoxtDesign
#if os(iOS)
import UIKit
#endif

/// Full-bleed 248 pt pressable glass keyboard sharing ONE unified `VoxtSiriWave` ribbon
/// language across streaming and non-streaming capture, Direction A inline mic switching,
/// and live UI Lab toggling between `.tactile` (finalized press-down glass) and
/// `.liquidGlass` (native iOS 26/27 `GlassEffectContainer` + `.glassEffect`).
struct KeyboardFullPadView: View {
    let model: KeyboardModel
    let showsNextKeyboard: Bool
    let nextKeyboard: () -> Void
    let returnKeyTitle: String?
    let returnKeyProminent: Bool
    #if os(iOS)
    let makeNextKeyboardButton: (() -> UIButton)?
    #endif

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.accessibilityReduceTransparency) private var reduceTransparency
    @Namespace private var glassNamespace

    @GestureState private var isPadTouched = false
    @State private var touchHandled = false
    @State private var wasLatchedOnTouchDown = false
    @State private var isScrolledBack = false
    @State private var scrollToBottomTrigger = 0

    #if os(iOS)
    init(
        model: KeyboardModel,
        showsNextKeyboard: Bool,
        nextKeyboard: @escaping () -> Void,
        returnKeyTitle: String? = nil,
        returnKeyProminent: Bool = false,
        makeNextKeyboardButton: (() -> UIButton)? = nil
    ) {
        self.model = model
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
        self.returnKeyTitle = returnKeyTitle
        self.returnKeyProminent = returnKeyProminent
        self.makeNextKeyboardButton = makeNextKeyboardButton
    }
    #else
    init(
        model: KeyboardModel,
        showsNextKeyboard: Bool,
        nextKeyboard: @escaping () -> Void,
        returnKeyTitle: String? = nil,
        returnKeyProminent: Bool = false
    ) {
        self.model = model
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
        self.returnKeyTitle = returnKeyTitle
        self.returnKeyProminent = returnKeyProminent
    }
    #endif

    private var glassStyle: UILabKeyboardGlassStyle {
        model.uiLab.glassStyle
    }

    private var isRecording: Bool {
        model.stage == .listening || model.stage == .choosing
    }

    private var isProcessing: Bool {
        if case .processing = model.status { return true }
        return false
    }

    private var isTranslating: Bool {
        if case .processing(let t) = model.status { return t }
        return false
    }

    private var isActive: Bool {
        isRecording || isProcessing
    }

    private var pressAmount: Double {
        if isPadTouched && !isProcessing && !model.isRepolishing { return 1.0 }
        if isRecording { return 0.48 }
        return 0.0
    }

    private var stageScale: CGFloat {
        guard !reduceMotion else { return 1.0 }
        let maxCompress: Double = glassStyle == .tactile
            ? (theme.isDark ? 0.016 : 0.009)
            : (theme.isDark ? 0.010 : 0.008)
        return CGFloat(1.0 - pressAmount * maxCompress)
    }

    var body: some View {
        ZStack(alignment: .top) {
            fullPadBackdrop
                .allowsHitTesting(false)

            // Whole-pad pressable hit surface sits behind buttons and scrollable lyrics.
            Color.clear
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0)
                        .updating($isPadTouched) { _, state, _ in
                            state = true
                        }
                        .onChanged { _ in
                            guard !isProcessing, !model.isRepolishing else { return }
                            guard !touchHandled else { return }
                            touchHandled = true
                            VoxtHaptics.keyClick()
                            if model.stage == nil {
                                wasLatchedOnTouchDown = false
                                model.press()
                            } else {
                                wasLatchedOnTouchDown = true
                            }
                        }
                        .onEnded { value in
                            guard touchHandled else { return }
                            touchHandled = false
                            let moved = hypot(value.translation.width, value.translation.height)
                            if wasLatchedOnTouchDown {
                                if moved < 12 {
                                    VoxtHaptics.lightImpact()
                                    model.finish()
                                }
                            } else {
                                model.release()
                            }
                            wasLatchedOnTouchDown = false
                        }
                )

            ZStack(alignment: .top) {
                topBar
                    .padding(.top, 12)
                    .padding(.horizontal, 16)
                    .opacity(isActive ? 0 : 1)
                    .scaleEffect(isActive && !reduceMotion ? 0.965 : 1.0)
                    .allowsHitTesting(!isActive)

                openVoiceStage

                bottomDock
                    .padding(.top, 192)
                    .padding(.horizontal, 16)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .scaleEffect(stageScale)
            .animation(
                reduceMotion ? nil : .spring(response: 0.24, dampingFraction: 0.78),
                value: pressAmount
            )
            .animation(
                reduceMotion ? nil : .spring(response: 0.26, dampingFraction: 0.86),
                value: isActive
            )
        }
        .frame(height: 248, alignment: .top)
        .onChange(of: model.isHoldToTalkActive) { _, active in
            if active {
                VoxtHaptics.lightImpact()
            }
        }
        .onChange(of: isRecording) { _, active in
            if !active && isScrolledBack {
                isScrolledBack = false
            }
        }
        .onChange(of: isPadTouched) { wasTouched, nowTouched in
            if wasTouched && !nowTouched && touchHandled {
                touchHandled = false
                if !wasLatchedOnTouchDown {
                    model.release()
                }
                wasLatchedOnTouchDown = false
            }
        }
        .onDisappear {
            touchHandled = false
            wasLatchedOnTouchDown = false
        }
    }

    // MARK: - Full-Bleed Backdrop

    @ViewBuilder
    private var fullPadBackdrop: some View {
        switch glassStyle {
        case .tactile:
            ZStack(alignment: .top) {
                if reduceTransparency {
                    theme.colors.groupedCanvas.color
                } else {
                    Color.clear
                        .background(.ultraThinMaterial)
                }

                // Calibrated monochrome density shift when pressing down (steady dark face, no flash).
                Group {
                    if theme.isDark {
                        let topA = 0.24 + pressAmount * 0.20
                        let botA = 0.30 + pressAmount * 0.16
                        LinearGradient(
                            colors: [Color.black.opacity(topA), Color.black.opacity(botA)],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    } else {
                        let washA = 0.28 - pressAmount * 0.08
                        let pressTint = pressAmount * 0.075
                        ZStack {
                            Color.white.opacity(washA)
                            Color.black.opacity(pressTint)
                        }
                    }
                }

                if theme.isDark && pressAmount > 0.01 {
                    // Single-edge top overhang shadow directly under the host composer bar.
                    LinearGradient(
                        colors: [Color.black.opacity(0.45 * pressAmount), Color.clear],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                    .frame(height: 6)
                }

                Rectangle()
                    .fill(
                        theme.isDark
                            ? Color.white.opacity(0.24 - pressAmount * 0.14)
                            : Color.white.opacity(0.76 - pressAmount * 0.42)
                    )
                    .frame(height: 0.5)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)

        case .liquidGlass:
            if #available(iOS 26.0, macOS 26.0, *) {
                Color.primary
                    .opacity(pressAmount * (theme.isDark ? 0.05 : 0.035))
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if reduceTransparency {
                theme.colors.groupedCanvas.color
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ZStack(alignment: .top) {
                    Color.clear
                        .background(.ultraThinMaterial)
                    Color.primary.opacity(pressAmount * (theme.isDark ? 0.06 : 0.04))
                    Rectangle()
                        .fill(theme.isDark ? Color.white.opacity(0.14) : Color.black.opacity(0.06))
                        .frame(height: 0.5)
                }
                .frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
    }

    // MARK: - Top Bar

    private var topBar: some View {
        VoxtGlassContainer(spacing: 12) {
            ZStack {
                HStack(spacing: 0) {
                    Button {
                        VoxtHaptics.keyClick()
                        VoxtHaptics.lightImpact()
                        model.openMainApp()
                    } label: {
                        Image(systemName: "arrow.up.forward.app")
                            .font(.system(size: 16, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .frame(width: 42, height: 40)
                            .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
                    .voxtGlassID("fp.open", in: glassNamespace)
                    .accessibilityLabel(K("Open Voxt"))

                    Spacer(minLength: 0)

                    FullPadRepeatingDeleteKey(
                        style: glassStyle,
                        pressAmount: pressAmount,
                        width: 42,
                        height: 40,
                        accessibilityLabel: K("Delete"),
                        action: model.deleteBackward
                    )
                    .voxtGlassID("fp.delete", in: glassNamespace)
                }

                FullPadModeRail(
                    selection: Binding(
                        get: { model.stage == .choosing ? model.choice : model.preferredChoice },
                        set: { next in
                            guard model.stage != .choosing else { return }
                            model.select(next)
                        }
                    ),
                    transcribeTitle: K("Transcribe"),
                    translateTitle: K("Translate"),
                    glassStyle: glassStyle,
                    pressAmount: pressAmount,
                    isEnabled: model.stage != .choosing
                )
                .voxtGlassID("fp.mode", in: glassNamespace)
            }
            .frame(height: 40)
        }
    }

    // MARK: - Unified Open Voice Stage

    private var openVoiceStage: some View {
        let showLyrics = (isRecording && model.supportsRealtimeLiveCaptions)
            || (isProcessing && model.hadLiveTranscriptInCurrentTake)
        let isNonStreamingRecording = isRecording && !model.supportsRealtimeLiveCaptions
        let showWave = !isProcessing
        let waveTop: CGFloat = isNonStreamingRecording ? 44 : 140
        let waveHeight: CGFloat = isNonStreamingRecording ? 116 : 44

        return ZStack(alignment: .top) {
            if !isActive {
                VStack(spacing: 6) {
                    Image(systemName: "mic")
                        .font(.system(size: 22, weight: .regular))
                        .foregroundStyle(theme.colors.textMuted.color)
                    Text(K("Tap anywhere to speak"))
                        .font(.system(size: 14.5, weight: .medium))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
                .frame(maxWidth: .infinity)
                .frame(height: 64)
                .padding(.top, 62)
                .allowsHitTesting(false)
                .transition(.opacity)

                idleTransientNotice
                    .padding(.top, 118)
                    .padding(.horizontal, 16)
            }

            if showLyrics {
                KeyboardFullPadLyricsView(
                    model: model,
                    staticText: isProcessing ? processingPreviewText : nil,
                    dimmed: isProcessing,
                    reduceMotion: reduceMotion,
                    isScrolledBack: $isScrolledBack,
                    scrollToBottomTrigger: scrollToBottomTrigger,
                    onTapFinish: {
                        guard isRecording else { return }
                        VoxtHaptics.lightImpact()
                        model.finish()
                    }
                )
                .frame(height: 116)
                .padding(.top, 14)
                .padding(.horizontal, 20)
                .transition(.opacity)
                .accessibilityIdentifier("keyboard.liveTranscript")
            } else if isNonStreamingRecording && model.noisyEnvironmentNudge {
                Button {
                    VoxtHaptics.mediumImpact()
                    model.acceptNoisyNudge()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "exclamationmark.circle.fill")
                            .font(.system(size: 11.5, weight: .semibold))
                        Text(K("Too noisy — open Voxt for noise cancel"))
                            .font(.system(size: 12, weight: .medium))
                            .lineLimit(1)
                            .minimumScaleFactor(0.82)
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 12)
                    .frame(height: 28)
                    .background(Capsule().fill(theme.colors.warningSoft.color))
                }
                .buttonStyle(.plain)
                .padding(.top, 14)
                .accessibilityIdentifier("keyboard.noisyNudge")
            }

            // ONE unified 3-layer VoxtSiriWave ribbon across idle, streaming, and non-streaming.
            KeyboardFullPadWaveBand(
                model: model,
                isRecording: isRecording,
                isExpanded: isNonStreamingRecording,
                reduceMotion: reduceMotion
            )
            .frame(height: waveHeight)
            .padding(.top, waveTop)
            .opacity(showWave ? 1 : 0)
            .allowsHitTesting(false)
            .animation(
                reduceMotion ? nil : .spring(response: 0.38, dampingFraction: 0.86),
                value: isNonStreamingRecording
            )

            if isProcessing {
                ProgressView()
                    .tint(theme.colors.textSecondary.color)
                    .frame(maxWidth: .infinity)
                    .frame(height: showLyrics ? 36 : 112)
                    .padding(.top, showLyrics ? 144 : 68)
                    .allowsHitTesting(false)
                    .accessibilityIdentifier("keyboard.processingSpinner")
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private var processingPreviewText: String {
        let raw = model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.isEmpty ? model.liveTranscript : raw
    }

    @ViewBuilder
    private var idleTransientNotice: some View {
        if model.showPausedWhileClosedPill {
            HStack(spacing: 6) {
                Text(K("Paused while closed"))
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
                Button {
                    VoxtHaptics.lightImpact()
                    model.openKeyboardMicSettings()
                } label: {
                    Text(K("Keep recording"))
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(1)
                }
                .buttonStyle(.plain)
                Button {
                    VoxtHaptics.lightImpact()
                    model.dismissPausedWhileClosedPill()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 10.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textMuted.color)
                        .frame(width: 24, height: 24)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(K("Dismiss"))
            }
        } else if let alert = currentIdleWarning {
            Text(alert)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
                .truncationMode(.tail)
        } else if let learned = model.learnedDictionaryTerm {
            Text(String(format: K("Added \"%@\" to Dictionary"), learned))
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.colors.textSecondary.color)
                .lineLimit(1)
                .truncationMode(.middle)
        } else if let suggestion = model.dictionarySuggestion {
            HStack(spacing: 6) {
                Text(suggestion.term)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(1)
                Button {
                    VoxtHaptics.success()
                    model.acceptDictionarySuggestion()
                } label: {
                    Text(K("Add to Dictionary"))
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(theme.colors.onInk.color)
                        .padding(.horizontal, 9)
                        .frame(height: 22)
                        .background(Capsule().fill(theme.colors.ink.color))
                }
                .buttonStyle(.plain)
                Button {
                    VoxtHaptics.lightImpact()
                    model.dismissDictionarySuggestion()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .frame(width: 24, height: 24)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(K("Dismiss"))
            }
        } else if let recovered = model.recoveryText {
            HStack(spacing: 6) {
                Button {
                    VoxtHaptics.lightImpact()
                    model.insertRecovery()
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "text.insert")
                            .font(.system(size: 11.5, weight: .semibold))
                        Text(K("Insert"))
                            .font(.system(size: 12, weight: .semibold))
                        Text(KeyboardView.compactRecoveryPreview(recovered))
                            .font(.system(size: 12, weight: .regular))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                }
                .buttonStyle(.plain)
                Button {
                    VoxtHaptics.lightImpact()
                    model.dismissRecovery()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 10, weight: .semibold))
                        .foregroundStyle(theme.colors.textMuted.color)
                        .frame(width: 24, height: 24)
                }
                .buttonStyle(.plain)
                .accessibilityLabel(K("Dismiss"))
            }
        } else if let compileModel = model.compileNeededModel {
            Button {
                VoxtHaptics.lightImpact()
                model.openLocalModelsToCompile()
            } label: {
                Text(String(format: K("Compile %@ in Voxt"), compileModel))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
            }
            .buttonStyle(.plain)
        }
    }

    private var currentIdleWarning: String? {
        if case .warning(let alert, _) = model.caption {
            if case .failed = model.status, model.saved != nil {
                return alert + " " + K("Your recording is saved.")
            }
            return alert
        }
        return nil
    }

    // MARK: - Bottom Dock (Direction A, Strictly Centered)

    private var bottomDock: some View {
        let returnLabel = returnKeyTitle ?? K("Return")
        let hasExplicitReturnLabel = !(returnKeyTitle?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        let returnWidth: CGFloat = hasExplicitReturnLabel ? 84 : 68

        return VoxtGlassContainer(spacing: 12) {
            ZStack {
                HStack(spacing: 0) {
                    bottomLeftControl
                    Spacer(minLength: 0)
                    Button {
                        VoxtHaptics.keyClick()
                        VoxtHaptics.lightImpact()
                        model.type("\n")
                    } label: {
                        Group {
                            if let title = returnKeyTitle, !title.isEmpty {
                                HStack(spacing: 4) {
                                    Text(title)
                                        .font(.system(size: 14, weight: .semibold))
                                        .lineLimit(1)
                                        .fixedSize()
                                    Image(systemName: returnKeyProminent ? "arrow.up" : "return")
                                        .font(.system(size: 13, weight: .bold))
                                }
                            } else {
                                Image(systemName: "return")
                                    .font(.system(size: 17, weight: .medium))
                            }
                        }
                        .foregroundStyle(returnKeyProminent ? theme.colors.onInk.color : theme.colors.textPrimary.color)
                        .frame(width: returnWidth, height: 44)
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .modifier(FullPadGlassModifier(style: glassStyle, prominent: returnKeyProminent, pressAmount: pressAmount))
                    .opacity(isActive ? 0 : 1)
                    .allowsHitTesting(!isActive)
                    .accessibilityLabel(returnLabel)
                }

                bottomCenterControl
            }
            .frame(height: 44)
        }
    }

    @ViewBuilder
    private var bottomLeftControl: some View {
        if isRecording {
            VoxtCancelConfirmButton(
                cancelAccessibilityLabel: K("Cancel"),
                confirmTitle: K("Discard?"),
                height: 44
            ) {
                model.cancel()
            }
            .voxtGlassID("fp.left", in: glassNamespace)
        } else if isProcessing {
            Button {
                VoxtHaptics.lightImpact()
                model.cancelProcessing()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .frame(width: 44, height: 44)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
            .voxtGlassID("fp.left", in: glassNamespace)
            .accessibilityLabel(K("Cancel"))
        } else if showsNextKeyboard {
            #if os(iOS)
            if let makeNextKeyboardButton {
                NativeNextKeyboardKey(
                    accessibilityLabel: K("Next keyboard"),
                    height: 44,
                    transparentGlass: true,
                    makeButton: makeNextKeyboardButton
                )
                .frame(width: 44, height: 44)
                .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
                .voxtGlassID("fp.left", in: glassNamespace)
            } else {
                globeButton
            }
            #else
            globeButton
            #endif
        } else {
            Color.clear
                .frame(width: 44, height: 44)
                .accessibilityHidden(true)
        }
    }

    private var globeButton: some View {
        Button {
            VoxtHaptics.keyClick()
            VoxtHaptics.lightImpact()
            nextKeyboard()
        } label: {
            Image(systemName: "globe")
                .font(.system(size: 17, weight: .medium))
                .foregroundStyle(theme.colors.textPrimary.color)
                .frame(width: 44, height: 44)
                .contentShape(Circle())
        }
        .buttonStyle(.plain)
        .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
        .voxtGlassID("fp.left", in: glassNamespace)
        .accessibilityLabel(K("Next keyboard"))
    }

    @ViewBuilder
    private var bottomCenterControl: some View {
        if isRecording && isScrolledBack && model.supportsRealtimeLiveCaptions {
            Button {
                VoxtHaptics.lightImpact()
                scrollToBottomTrigger += 1
            } label: {
                Text(K("Back to bottom"))
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 16)
                    .frame(height: 36)
                    .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
            .accessibilityIdentifier("keyboard.backToBottom")
        } else if isRecording {
            directionAStatusCapsule
        } else if isProcessing {
            if model.showSlowPolishSkip && model.canUseRawNow {
                Button {
                    VoxtHaptics.mediumImpact()
                    model.useRawNow()
                } label: {
                    Text(K("Use raw text"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.colors.onInk.color)
                        .padding(.horizontal, 18)
                        .frame(height: 38)
                        .contentShape(Capsule())
                }
                .buttonStyle(.plain)
                .modifier(FullPadGlassModifier(style: glassStyle, prominent: true, pressAmount: pressAmount))
                .accessibilityIdentifier("keyboard.useRawNow")
            } else {
                let isPolishing = !isTranslating && !model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let statusText = !model.waitingMessage.isEmpty
                    ? model.waitingMessage
                    : (isTranslating ? K("Translating…") : (isPolishing ? K("Polishing…") : K("Transcribing…")))
                Text(statusText)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            }
        } else if model.failedPolishRawText != nil {
            Button {
                VoxtHaptics.lightImpact()
                model.repolishFailedTake()
            } label: {
                HStack(spacing: 6) {
                    if model.isRepolishing {
                        ProgressView()
                            .controlSize(.mini)
                            .tint(theme.colors.onInk.color)
                    }
                    Text(K("Re-polish"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .lineLimit(1)
                }
                .foregroundStyle(theme.colors.onInk.color)
                .padding(.horizontal, 18)
                .frame(height: 38)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .disabled(model.isRepolishing)
            .modifier(FullPadGlassModifier(style: glassStyle, prominent: true, pressAmount: pressAmount))
            .accessibilityIdentifier("keyboard.repolish")
        } else if model.canUndo {
            Button {
                VoxtHaptics.lightImpact()
                model.undo()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "arrow.uturn.backward")
                        .font(.system(size: 13, weight: .semibold))
                    Text(K("Undo"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .lineLimit(1)
                }
                .foregroundStyle(theme.colors.textPrimary.color)
                .padding(.horizontal, 18)
                .frame(height: 38)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
            .accessibilityIdentifier("keyboard.undo")
        } else if model.saved != nil {
            Button {
                VoxtHaptics.lightImpact()
                model.retry()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "arrow.clockwise")
                        .font(.system(size: 13, weight: .semibold))
                    Text(K("Retry"))
                        .font(.system(size: 13.5, weight: .semibold))
                        .lineLimit(1)
                }
                .foregroundStyle(theme.colors.textPrimary.color)
                .padding(.horizontal, 18)
                .frame(height: 38)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
        }
    }

    private var directionAStatusCapsule: some View {
        let selectedOption = model.preferredInputID.flatMap { id in
            model.availableInputs.first(where: { $0.id == id })
        }
        let displaySource = model.activeInputDevice ?? selectedOption?.name ?? ""
        let micLabel: String = {
            if let raw = model.activeInputDevice, !raw.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return AudioInputDisplay.shortLabel(for: raw)
            }
            if let selectedOption {
                return AudioInputDisplay.shortLabel(for: selectedOption.name)
            }
            return K("Automatic")
        }()
        let micSymbol = displaySource.isEmpty ? "mic.fill" : AudioInputDisplay.symbolName(for: displaySource)

        return HStack(spacing: 0) {
            if model.isConnectingMic {
                Text(K("Connecting mic…"))
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
            } else {
                HStack(spacing: 5) {
                    Text(model.choice == .translate ? K("Translate") : K("Transcribe"))
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                    VoxtElapsedTimer(since: model.startedAt)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }

            if model.availableInputs.count >= 2 {
                Rectangle()
                    .fill(theme.colors.divider.color)
                    .frame(width: 0.5, height: 12)
                    .padding(.horizontal, 9)

                Menu {
                    Button {
                        VoxtHaptics.selection()
                        model.selectAudioInput(nil)
                    } label: {
                        if model.preferredInputID == nil {
                            Label(K("Automatic"), systemImage: "checkmark")
                        } else {
                            Text(K("Automatic"))
                        }
                    }
                    Divider()
                    ForEach(model.availableInputs) { option in
                        Button {
                            VoxtHaptics.selection()
                            model.selectAudioInput(option)
                        } label: {
                            if model.preferredInputID == option.id {
                                Label(AudioInputDisplay.shortLabel(for: option.name), systemImage: "checkmark")
                            } else {
                                Label(AudioInputDisplay.shortLabel(for: option.name), systemImage: AudioInputDisplay.symbolName(for: option.name))
                            }
                        }
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: micSymbol)
                            .font(.system(size: 11, weight: .semibold))
                        Text(micLabel)
                            .font(.system(size: 12.5, weight: .medium))
                            .lineLimit(1)
                    }
                    .foregroundStyle(theme.colors.textPrimary.color.opacity(0.84))
                    .frame(height: 32)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel(K("Microphone"))
                .accessibilityIdentifier("keyboard.micBadge")
            }
        }
        .padding(.horizontal, 13)
        .frame(height: 32)
        .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("keyboard.dockCenter")
    }

    private func K(_ key: String) -> String {
        KeyboardView.localized(key, language: model.language)
    }
}

// MARK: - Dual Glass Chrome Modifier (Tactile Press vs Native iOS 26 Liquid Glass)

private struct FullPadGlassModifier: ViewModifier {
    let style: UILabKeyboardGlassStyle
    var prominent: Bool = false
    let pressAmount: Double

    @Environment(\.voxtTheme) private var theme

    func body(content: Content) -> some View {
        switch style {
        case .liquidGlass:
            content
                .voxtGlass(
                    .regular,
                    tint: prominent ? theme.colors.ink.color : nil,
                    interactive: true,
                    in: Capsule()
                )
        case .tactile:
            if prominent {
                content
                    .background(Capsule().fill(theme.colors.ink.color))
                    .overlay(
                        Capsule()
                            .strokeBorder(
                                Color.white.opacity(theme.isDark ? 0.22 : 0.16),
                                lineWidth: 0.5
                            )
                    )
                    .shadow(
                        color: Color.black.opacity(theme.isDark ? 0.34 : 0.16),
                        radius: 6 - pressAmount * 3,
                        y: 2 - pressAmount * 1
                    )
            } else if theme.isDark {
                // Steady dark floating key face; physical bottom lip compresses 2.0 -> 0.5 pt.
                let lipY = 2.0 - pressAmount * 1.5
                let rimA = 0.26 - pressAmount * 0.16
                let ambRadius = 8.0 - pressAmount * 6.5
                let ambY = 3.5 - pressAmount * 2.5
                content
                    .background(Capsule().fill(Color(white: 0.23, opacity: 0.90)))
                    .overlay(
                        Capsule()
                            .strokeBorder(
                                LinearGradient(
                                    colors: [Color.white.opacity(rimA), Color.white.opacity(0.05)],
                                    startPoint: .top,
                                    endPoint: .bottom
                                ),
                                lineWidth: 0.75
                            )
                    )
                    .shadow(color: Color.black.opacity(0.56 - pressAmount * 0.16), radius: 0, y: lipY)
                    .shadow(color: Color.black.opacity(0.38 - pressAmount * 0.16), radius: ambRadius, y: ambY)
            } else {
                // Light floating glass key whose shadow flattens cleanly with pressAmount.
                let ambRadius = 8.0 - pressAmount * 6.5
                let ambY = 3.0 - pressAmount * 2.5
                content
                    .background(Capsule().fill(Color.white.opacity(0.92 - pressAmount * 0.06)))
                    .overlay(
                        Capsule()
                            .strokeBorder(Color.white.opacity(0.94), lineWidth: 0.75)
                    )
                    .shadow(color: Color.black.opacity(0.11 - pressAmount * 0.03), radius: ambRadius, y: ambY)
            }
        }
    }
}

// MARK: - Repeating Delete Key matching Full-Pad Glass Style

private struct FullPadRepeatingDeleteKey: View {
    let style: UILabKeyboardGlassStyle
    let pressAmount: Double
    let width: CGFloat
    let height: CGFloat
    let accessibilityLabel: String
    let action: () -> Void

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @State private var repeating: Task<Void, Never>?
    @State private var pressed = false

    var body: some View {
        Image(systemName: "delete.left")
            .font(.system(size: 16, weight: .medium))
            .foregroundStyle(theme.colors.textPrimary.color)
            .frame(width: width, height: height)
            .modifier(FullPadGlassModifier(style: style, pressAmount: pressAmount))
            .scaleEffect(pressed && !reduceMotion ? (style == .liquidGlass ? 1.05 : 0.94) : 1.0)
            .animation(VoxtMotion.resolved(VoxtMotion.press, reduceMotion: reduceMotion), value: pressed)
            .contentShape(Capsule())
            .gesture(
                DragGesture(minimumDistance: 0)
                    .onChanged { _ in
                        guard repeating == nil else { return }
                        pressed = true
                        VoxtHaptics.keyClick()
                        VoxtHaptics.lightImpact()
                        action()
                        repeating = Task { @MainActor in
                            try? await Task.sleep(for: .milliseconds(360))
                            while !Task.isCancelled {
                                VoxtHaptics.keyClick()
                                action()
                                try? await Task.sleep(for: .milliseconds(75))
                            }
                        }
                    }
                    .onEnded { _ in
                        pressed = false
                        repeating?.cancel()
                        repeating = nil
                    }
            )
            .onDisappear {
                pressed = false
                repeating?.cancel()
                repeating = nil
            }
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(accessibilityLabel)
            .accessibilityAddTraits(.isButton)
            .accessibilityAction { action() }
    }
}

// MARK: - Draggable Mode Switcher (Transcribe | Translate)

private struct FullPadModeRail: View {
    @Binding var selection: DictationFeature
    let transcribeTitle: String
    let translateTitle: String
    let glassStyle: UILabKeyboardGlassStyle
    let pressAmount: Double
    let isEnabled: Bool

    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var thumbNamespace
    @State private var dragOffset: CGFloat = 0
    @State private var isDragging = false

    var body: some View {
        let content = HStack(spacing: 2) {
            segmentButton(.transcribe, title: transcribeTitle)
            segmentButton(.translate, title: translateTitle)
        }
        .padding(3)
        .frame(height: 36)
        .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
        .contentShape(Capsule())
        .simultaneousGesture(
            DragGesture(minimumDistance: 6)
                .onChanged { value in
                    guard isEnabled else { return }
                    isDragging = true
                    dragOffset = max(-24, min(24, value.translation.width))
                }
                .onEnded { value in
                    guard isEnabled else { return }
                    isDragging = false
                    dragOffset = 0
                    if value.translation.width > 18 && selection != .translate {
                        VoxtHaptics.selection()
                        withAnimation(VoxtMotion.resolved(VoxtMotion.snappy, reduceMotion: reduceMotion)) {
                            selection = .translate
                        }
                    } else if value.translation.width < -18 && selection != .transcribe {
                        VoxtHaptics.selection()
                        withAnimation(VoxtMotion.resolved(VoxtMotion.snappy, reduceMotion: reduceMotion)) {
                            selection = .transcribe
                        }
                    }
                }
        )
        .opacity(isEnabled ? 1.0 : 0.5)
        .disabled(!isEnabled)

        return content
    }

    private func segmentButton(_ value: DictationFeature, title: String) -> some View {
        let active = selection == value
        return Button {
            guard selection != value else { return }
            VoxtHaptics.selection()
            withAnimation(VoxtMotion.resolved(VoxtMotion.snappy, reduceMotion: reduceMotion)) {
                selection = value
            }
        } label: {
            Text(title)
                .font(.system(size: 13, weight: active ? .semibold : .medium))
                .foregroundStyle(active ? theme.colors.textPrimary.color : theme.colors.textMuted.color)
                .lineLimit(1)
                .padding(.horizontal, 14)
                .frame(height: 30)
                .background {
                    if active {
                        thumbBackground
                            .offset(x: isDragging ? dragOffset * 0.35 : 0)
                            .scaleEffect(
                                x: isDragging && !reduceMotion ? 1.06 : 1.0,
                                y: isDragging && !reduceMotion ? 1.04 : 1.0
                            )
                            .matchedGeometryEffect(id: "fp.thumb", in: thumbNamespace)
                    }
                }
                .contentShape(Capsule())
        }
        .buttonStyle(.plain)
        .accessibilityAddTraits(active ? .isSelected : [])
    }

    @ViewBuilder
    private var thumbBackground: some View {
        if glassStyle == .liquidGlass {
            Capsule()
                .fill(theme.isDark ? Color.white.opacity(0.20) : Color.white.opacity(0.84))
                .shadow(color: Color.black.opacity(theme.isDark ? 0.24 : 0.08), radius: 4, y: 1.5)
        } else {
            Capsule()
                .fill(theme.isDark ? Color(white: 0.30, opacity: 0.94) : Color.white.opacity(0.96))
                .shadow(color: Color.black.opacity(theme.isDark ? 0.30 : 0.10), radius: 3, y: 1)
        }
    }
}

// MARK: - Unified 3-Layer VoxtSiriWave Ribbon (Idle, Streaming, Non-Streaming)

private struct KeyboardFullPadWaveBand: View {
    let model: KeyboardModel
    let isRecording: Bool
    let isExpanded: Bool
    let reduceMotion: Bool

    @Environment(\.voxtTheme) private var theme
    @State private var level: Float = 0
    @State private var startDate = Date()

    var body: some View {
        let baseColor = theme.colors.ink.color
        let paused = reduceMotion || !isRecording

        TimelineView(.animation(minimumInterval: VoxtSiriWave.frameInterval, paused: paused)) { timeline in
            let elapsed = paused ? 0.9 : max(0, timeline.date.timeIntervalSince(startDate))
            let clamped = level.isFinite ? Double(min(max(level, 0), 1)) : 0
            let activeEnergy = isRecording ? pow(max(0.08, clamped), 0.55) : 0.0
            let strokeScale: CGFloat = isExpanded ? 1.15 : 1.0
            let alphaScale: Double = isRecording ? 1.0 : 0.26

            GeometryReader { geo in
                let bounds = CGRect(origin: .zero, size: geo.size)
                ZStack {
                    Rectangle()
                        .fill(
                            LinearGradient(
                                stops: [
                                    .init(color: baseColor.opacity(0.0), location: 0.0),
                                    .init(color: baseColor.opacity(0.16 * alphaScale), location: 0.5),
                                    .init(color: baseColor.opacity(0.0), location: 1.0),
                                ],
                                startPoint: .leading,
                                endPoint: .trailing
                            )
                        )
                        .frame(height: 0.6)

                    ForEach(0..<3, id: \.self) { idx in
                        let paths = VoxtSiriWave.ribbonPaths(
                            in: bounds,
                            layerIndex: idx,
                            elapsed: elapsed,
                            active: activeEnergy
                        )
                        let layerOpacity: Double = [0.34, 0.60, 0.88][idx] * alphaScale
                        let layerWidth: CGFloat = [1.25, 1.55, 2.0][idx] * strokeScale

                        FullPadRibbonShape(path: paths.fill)
                            .fill(
                                LinearGradient(
                                    stops: [
                                        .init(color: baseColor.opacity(0.0), location: 0.0),
                                        .init(color: baseColor.opacity(layerOpacity * 0.16), location: 0.5),
                                        .init(color: baseColor.opacity(0.0), location: 1.0),
                                    ],
                                    startPoint: .leading,
                                    endPoint: .trailing
                                )
                            )

                        FullPadRibbonShape(path: paths.stroke)
                            .stroke(
                                LinearGradient(
                                    stops: [
                                        .init(color: baseColor.opacity(0.0), location: 0.0),
                                        .init(color: baseColor.opacity(layerOpacity), location: 0.22),
                                        .init(color: baseColor.opacity(layerOpacity), location: 0.78),
                                        .init(color: baseColor.opacity(0.0), location: 1.0),
                                    ],
                                    startPoint: .leading,
                                    endPoint: .trailing
                                ),
                                style: StrokeStyle(lineWidth: layerWidth, lineCap: .round, lineJoin: .round)
                            )
                    }
                }
            }
        }
        .onReceive(model.$status) { status in
            if case .recording(let next) = status {
                level = next
            } else if level != 0 {
                level = 0
            }
        }
    }
}

private struct FullPadRibbonShape: Shape {
    let path: Path

    func path(in _: CGRect) -> Path {
        path
    }
}

// MARK: - Conflict-Free Scrollable Lyrics Stream (Zero Blur, Overflow-Only Pure-Alpha Fade)

private struct KeyboardFullPadLyricsView: View {
    let model: KeyboardModel
    let staticText: String?
    let dimmed: Bool
    let reduceMotion: Bool
    @Binding var isScrolledBack: Bool
    let scrollToBottomTrigger: Int
    let onTapFinish: () -> Void

    @Environment(\.voxtTheme) private var theme
    @State private var text: String
    @State private var contentHeight: CGFloat = 0
    @State private var viewportHeight: CGFloat = 116
    @State private var userInteracting = false

    init(
        model: KeyboardModel,
        staticText: String?,
        dimmed: Bool,
        reduceMotion: Bool,
        isScrolledBack: Binding<Bool>,
        scrollToBottomTrigger: Int,
        onTapFinish: @escaping () -> Void
    ) {
        self.model = model
        self.staticText = staticText
        self.dimmed = dimmed
        self.reduceMotion = reduceMotion
        self._isScrolledBack = isScrolledBack
        self.scrollToBottomTrigger = scrollToBottomTrigger
        self.onTapFinish = onTapFinish
        let initial = LiveTranscriptWindow.tailDisplay(staticText ?? model.liveTranscript, maxChars: 600)
        _text = State(initialValue: initial)
    }

    var body: some View {
        let ink = theme.colors.textPrimary.color.opacity(dimmed ? 0.50 : 1.0)
        let isOverflowing = contentHeight > viewportHeight + 2

        Group {
            if !text.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView(.vertical, showsIndicators: false) {
                        VStack(alignment: .leading, spacing: 0) {
                            Text(text)
                                .font(.system(size: 17, weight: .medium))
                                .foregroundStyle(ink)
                                .lineSpacing(5)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.top, 10)
                                .padding(.bottom, 6)
                                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { newHeight in
                                    contentHeight = newHeight
                                }

                            Color.clear
                                .frame(height: 1)
                                .id("fullPadLyricsBottom")

                            Spacer(minLength: 0)
                        }
                        .frame(minHeight: viewportHeight, alignment: .topLeading)
                    }
                    .defaultScrollAnchor(.bottom)
                    .voxtDisableScrollEdgeEffects()
                    .clipped()
                    .simultaneousGesture(
                        DragGesture(minimumDistance: 10)
                            .onChanged { value in
                                guard isOverflowing else { return }
                                if abs(value.translation.height) > abs(value.translation.width) {
                                    userInteracting = true
                                    if value.translation.height > 12 && !isScrolledBack {
                                        isScrolledBack = true
                                    }
                                }
                            }
                            .onEnded { _ in
                                userInteracting = false
                            }
                    )
                    .simultaneousGesture(
                        TapGesture().onEnded {
                            onTapFinish()
                        }
                    )
                    .mask {
                        if isOverflowing {
                            LinearGradient(
                                stops: [
                                    .init(color: .clear, location: 0.0),
                                    .init(color: .black.opacity(0.28), location: 0.16),
                                    .init(color: .black, location: 0.30),
                                    .init(color: .black, location: 0.94),
                                    .init(color: .clear, location: 1.0),
                                ],
                                startPoint: .top,
                                endPoint: .bottom
                            )
                        } else {
                            Color.black
                        }
                    }
                    .onChange(of: text) { _, _ in
                        guard isOverflowing, !isScrolledBack, !userInteracting else { return }
                        if reduceMotion {
                            proxy.scrollTo("fullPadLyricsBottom", anchor: .bottom)
                        } else {
                            withAnimation(.easeOut(duration: 0.18)) {
                                proxy.scrollTo("fullPadLyricsBottom", anchor: .bottom)
                            }
                        }
                    }
                    .onChange(of: scrollToBottomTrigger) { _, _ in
                        isScrolledBack = false
                        if reduceMotion {
                            proxy.scrollTo("fullPadLyricsBottom", anchor: .bottom)
                        } else {
                            withAnimation(.spring(response: 0.28, dampingFraction: 0.88)) {
                                proxy.scrollTo("fullPadLyricsBottom", anchor: .bottom)
                            }
                        }
                    }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { newHeight in
            viewportHeight = max(newHeight, 1)
        }
        .onReceive(model.$liveTranscript) { next in
            guard staticText == nil else { return }
            let bounded = LiveTranscriptWindow.tailDisplay(next, maxChars: 600)
            if bounded != text {
                text = bounded
            }
        }
    }
}

private extension View {
    @ViewBuilder
    func voxtDisableScrollEdgeEffects() -> some View {
        #if os(iOS)
        if #available(iOS 26.0, *) {
            self.scrollEdgeEffectHidden(true, for: .all)
        } else {
            self
        }
        #else
        self
        #endif
    }
}
