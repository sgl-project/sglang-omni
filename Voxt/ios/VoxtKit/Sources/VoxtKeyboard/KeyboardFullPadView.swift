import SwiftUI
import VoxtBridge
import VoxtDesign
#if os(iOS)
import UIKit
#endif

/// Shared layout geometry for the full-bleed 248 pt spring-plate keyboard.
public enum FullPadLayout {
    /// Aligns top controls, transcript left edge, and bottom Cancel with the
    /// system Globe key center across iPhone portrait widths and landscape.
    public static func horizontalInset(forWidth width: CGFloat) -> CGFloat {
        guard width > 0 else { return 16 }
        if width > 500 { return 20 }
        return min(max((width * 0.096 - 20.0).rounded(), 16), 22)
    }

    /// Hard symmetric max width for the centered recording status/mic capsule
    /// guaranteeing >= 12 pt clearance to the 40 pt bottom-left Cancel button.
    public static func maxStatusCapsuleWidth(forWidth width: CGFloat) -> CGFloat {
        let effectiveWidth = width > 0 ? width : 393
        let inset = horizontalInset(forWidth: effectiveWidth)
        return max(120, effectiveWidth - (inset + 40 + 12) * 2)
    }
}

/// Pure alpha stop model for the seamless silk-ribbon transcript mask.
public struct FullPadMaskStop: Equatable, Sendable {
    public let location: CGFloat
    public let opacity: Double

    public init(location: CGFloat, opacity: Double) {
        self.location = location
        self.opacity = opacity
    }
}

/// Dynamic 7-stop cosine S-curve fades eliminating Mach-band cutoff lines
/// where transcripts slide behind the top edge or the 148..174 pt wave ribbon.
public enum FullPadLyricsMask {
    public static func stops(hasTop: Bool, hasBottom: Bool) -> [FullPadMaskStop] {
        if !hasTop && !hasBottom {
            return [FullPadMaskStop(location: 0.0, opacity: 1.0)]
        }
        var result: [FullPadMaskStop] = []
        if hasTop {
            result.append(contentsOf: [
                FullPadMaskStop(location: 0.00, opacity: 0.00),
                FullPadMaskStop(location: 0.04, opacity: 0.06),
                FullPadMaskStop(location: 0.08, opacity: 0.24),
                FullPadMaskStop(location: 0.125, opacity: 0.54),
                FullPadMaskStop(location: 0.17, opacity: 0.84),
                FullPadMaskStop(location: 0.20, opacity: 0.97),
                FullPadMaskStop(location: 0.23, opacity: 1.00),
            ])
        } else {
            result.append(FullPadMaskStop(location: 0.00, opacity: 1.00))
        }
        if hasBottom {
            result.append(contentsOf: [
                FullPadMaskStop(location: 0.71, opacity: 1.00),
                FullPadMaskStop(location: 0.75, opacity: 0.96),
                FullPadMaskStop(location: 0.80, opacity: 0.82),
                FullPadMaskStop(location: 0.85, opacity: 0.56),
                FullPadMaskStop(location: 0.90, opacity: 0.28),
                FullPadMaskStop(location: 0.95, opacity: 0.08),
                FullPadMaskStop(location: 1.00, opacity: 0.00),
            ])
        } else {
            result.append(FullPadMaskStop(location: 1.00, opacity: 1.00))
        }
        return result
    }

    public static func gradientStops(hasTop: Bool, hasBottom: Bool) -> [Gradient.Stop] {
        stops(hasTop: hasTop, hasBottom: hasBottom).map {
            Gradient.Stop(color: .black.opacity($0.opacity), location: $0.location)
        }
    }
}

private enum RecoveryDismissStyle {
    case ignoredUp
    case confirmedUp
    case dismissedInPlace

    var duration: TimeInterval {
        switch self {
        case .ignoredUp: return 0.22
        case .confirmedUp, .dismissedInPlace: return 0.18
        }
    }

    var offsetY: CGFloat {
        switch self {
        case .ignoredUp: return -10
        case .confirmedUp: return -6
        case .dismissedInPlace: return 0
        }
    }

    var scale: CGFloat {
        switch self {
        case .ignoredUp, .dismissedInPlace: return 0.94
        case .confirmedUp: return 0.96
        }
    }
}

private struct FullPadScrollEdgeState: Equatable {
    var hasTop: Bool = false
    var hasBottom: Bool = false
}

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
    let structuralRevision: UInt64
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
    @State private var gestureToken = 0
    @State private var isScrolledBack = false
    @State private var scrollToBottomTrigger = 0
    @State private var padSize: CGSize = CGSize(width: 393, height: 248)
    @State private var touchNorm = CGPoint(x: 0.5, y: 0.5)
    @State private var rippleOrigin: CGPoint = .zero
    @State private var rippleToken = 0
    @State private var departingRecoveryText: String?
    @State private var departingRecoveryAnimated = false
    @State private var departingRecoveryStyle: RecoveryDismissStyle = .ignoredUp
    @State private var departingRecoveryToken = 0
    @State private var repolishShakeOffset: CGFloat = 0
    @State private var isCancelArmed = false
    @State private var cancelDisarmTask: Task<Void, Never>?

    #if os(iOS)
    init(
        model: KeyboardModel,
        showsNextKeyboard: Bool,
        nextKeyboard: @escaping () -> Void,
        returnKeyTitle: String? = nil,
        returnKeyProminent: Bool = false,
        makeNextKeyboardButton: (() -> UIButton)? = nil,
        structuralRevision: UInt64 = 0
    ) {
        self.model = model
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
        self.returnKeyTitle = returnKeyTitle
        self.returnKeyProminent = returnKeyProminent
        self.makeNextKeyboardButton = makeNextKeyboardButton
        self.structuralRevision = structuralRevision
    }
    #else
    init(
        model: KeyboardModel,
        showsNextKeyboard: Bool,
        nextKeyboard: @escaping () -> Void,
        returnKeyTitle: String? = nil,
        returnKeyProminent: Bool = false,
        structuralRevision: UInt64 = 0
    ) {
        self.model = model
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
        self.returnKeyTitle = returnKeyTitle
        self.returnKeyProminent = returnKeyProminent
        self.structuralRevision = structuralRevision
    }
    #endif

    private var glassStyle: UILabKeyboardGlassStyle {
        model.uiLab.glassStyle
    }

    private var horizontalInset: CGFloat {
        FullPadLayout.horizontalInset(forWidth: padSize.width)
    }

    private var hasIdleTransientNotice: Bool {
        model.showPausedWhileClosedPill
            || currentIdleWarning != nil
            || model.learnedDictionaryTerm != nil
            || model.dictionarySuggestion != nil
            || model.recoveryText != nil
            || model.compileNeededModel != nil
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

    private var isPhysicallyDepressed: Bool {
        isPadTouched && !isProcessing && !model.isRepolishing
    }

    private var pressAmount: Double {
        isPhysicallyDepressed ? 1.0 : 0.0
    }

    private var stageScale: CGFloat {
        guard !reduceMotion else { return 1.0 }
        return isPhysicallyDepressed ? 0.974 : 1.0
    }

    private var tiltX: Double {
        guard !reduceMotion, isPhysicallyDepressed else { return 0 }
        return Double(0.5 - touchNorm.y) * 2.4
    }

    private var tiltY: Double {
        guard !reduceMotion, isPhysicallyDepressed else { return 0 }
        return Double(touchNorm.x - 0.5) * 3.0
    }

    var body: some View {
        ZStack(alignment: .top) {
            fullPadBackdrop
                .allowsHitTesting(false)

            // Whisper-soft monochrome glass contact ring originating at the finger point.
            if rippleToken > 0 && !reduceMotion {
                FullPadContactRipple(origin: rippleOrigin, isDark: theme.isDark)
                    .id(rippleToken)
                    .allowsHitTesting(false)
            }

            // Whole-pad pressable hit surface sits behind buttons and scrollable lyrics.
            Color.black.opacity(0.001)
                .contentShape(Rectangle())
                .gesture(
                    DragGesture(minimumDistance: 0, coordinateSpace: .local)
                        .updating($isPadTouched) { _, state, _ in
                            state = true
                        }
                        .onChanged { value in
                            guard !isProcessing, !model.isRepolishing else { return }
                            let nx = min(max(value.location.x / max(padSize.width, 1), 0), 1)
                            let ny = min(max(value.location.y / max(padSize.height, 1), 0), 1)
                            if !touchHandled || hypot(nx - touchNorm.x, ny - touchNorm.y) > 0.04 {
                                touchNorm = CGPoint(x: nx, y: ny)
                            }

                            guard !touchHandled else { return }
                            gestureToken &+= 1
                            touchHandled = true
                            VoxtHaptics.keyClick()
                            VoxtHaptics.padPressDown()
                            if !reduceMotion {
                                rippleOrigin = value.location
                                rippleToken &+= 1
                            }
                            if model.stage == nil {
                                if let recovered = model.recoveryText {
                                    triggerDepartingRecovery(recovered, style: .ignoredUp)
                                }
                                wasLatchedOnTouchDown = false
                                model.press()
                            } else {
                                wasLatchedOnTouchDown = true
                            }
                        }
                        .onEnded { value in
                            touchNorm = CGPoint(x: 0.5, y: 0.5)
                            guard touchHandled else { return }
                            touchHandled = false
                            VoxtHaptics.padSpringUp()
                            let moved = hypot(value.translation.width, value.translation.height)
                            if wasLatchedOnTouchDown {
                                if moved < 28 {
                                    VoxtHaptics.lightImpact()
                                    if isCancelArmed {
                                        disarmCancelConfirm()
                                    } else {
                                        model.finish()
                                    }
                                }
                            } else {
                                model.release()
                            }
                            wasLatchedOnTouchDown = false
                        }
                )

            ZStack(alignment: .top) {
                if !isActive {
                    topBar
                        .padding(.top, 12)
                        .padding(.horizontal, horizontalInset)
                        .transition(.opacity)
                }

                openVoiceStage

                bottomDock
                    .padding(.top, 202)
                    .padding(.horizontal, horizontalInset)
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
            .scaleEffect(stageScale)
            .rotation3DEffect(.degrees(tiltX), axis: (x: 1, y: 0, z: 0), perspective: 0.45)
            .rotation3DEffect(.degrees(tiltY), axis: (x: 0, y: 1, z: 0), perspective: 0.45)
            .animation(
                reduceMotion
                    ? nil
                    : (isPhysicallyDepressed
                        ? .spring(response: 0.16, dampingFraction: 0.86)
                        : .spring(response: 0.36, dampingFraction: 0.54)),
                value: isPhysicallyDepressed
            )
            .animation(
                reduceMotion ? nil : .interactiveSpring(response: 0.14, dampingFraction: 0.88),
                value: touchNorm
            )
            .animation(
                reduceMotion ? nil : .spring(response: 0.26, dampingFraction: 0.86),
                value: isActive
            )
        }
        .frame(height: 248, alignment: .top)
        .clipped()
        .onGeometryChange(for: CGSize.self) { $0.size } action: { newSize in
            padSize = newSize
        }
        .onChange(of: model.isHoldToTalkActive) { _, active in
            if active {
                VoxtHaptics.lightImpact()
            }
        }
        .onChange(of: isRecording) { _, active in
            if !active && isScrolledBack {
                isScrolledBack = false
            }
            if !active && isCancelArmed {
                disarmCancelConfirm()
            }
        }
        .onChange(of: isPadTouched) { wasTouched, nowTouched in
            if wasTouched && !nowTouched && touchHandled {
                let token = gestureToken
                Task { @MainActor in
                    try? await Task.sleep(for: .milliseconds(40))
                    guard gestureToken == token, !isPadTouched, touchHandled else { return }
                    touchHandled = false
                    touchNorm = CGPoint(x: 0.5, y: 0.5)
                    VoxtHaptics.padSpringUp()
                    if !wasLatchedOnTouchDown {
                        model.release()
                    }
                    wasLatchedOnTouchDown = false
                }
            }
        }
        .onDisappear {
            gestureToken &+= 1
            touchHandled = false
            wasLatchedOnTouchDown = false
            cancelDisarmTask?.cancel()
            cancelDisarmTask = nil
            isCancelArmed = false
        }
    }

    // MARK: - Full-Bleed Backdrop

    @ViewBuilder
    private var fullPadBackdrop: some View {
        Color.clear
            .frame(maxWidth: .infinity, maxHeight: .infinity)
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
        let waveTop: CGFloat = isNonStreamingRecording ? 46 : 148
        let waveHeight: CGFloat = isNonStreamingRecording ? 108 : 26
        let hintTop: CGFloat = isNonStreamingRecording ? 164 : 178
        let hintHeight: CGFloat = isNonStreamingRecording ? 18 : 16

        return ZStack(alignment: .top) {
            if !isActive {
                idleTransientNotice
                    .padding(.top, 78)
                    .padding(.horizontal, horizontalInset)

                Text(K("Tap anywhere to speak"))
                    .font(.system(size: 14.5, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(maxWidth: .infinity)
                    .frame(height: 24)
                    .padding(.top, hasIdleTransientNotice ? 126 : 112)
                    .allowsHitTesting(false)
                    .transition(.opacity)
                    .animation(
                        reduceMotion ? nil : .spring(response: 0.28, dampingFraction: 0.88),
                        value: hasIdleTransientNotice
                    )
                    .accessibilityIdentifier("keyboard.idleHint")
            }

            if showLyrics {
                KeyboardFullPadLyricsView(
                    model: model,
                    staticText: isProcessing ? processingRawText : nil,
                    dimmed: isProcessing,
                    reduceMotion: reduceMotion,
                    isScrolledBack: $isScrolledBack,
                    scrollToBottomTrigger: scrollToBottomTrigger,
                    onTapFinish: {
                        guard isRecording else { return }
                        VoxtHaptics.lightImpact()
                        if isCancelArmed {
                            disarmCancelConfirm()
                        } else {
                            model.finish()
                        }
                    }
                )
                .frame(height: 184)
                .padding(.top, 0)
                .padding(.horizontal, horizontalInset)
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

            // Live 3-layer VoxtSiriWave ribbon appears strictly while recording (no dead idle line).
            if isRecording {
                KeyboardFullPadWaveBand(
                    model: model,
                    isRecording: true,
                    isExpanded: isNonStreamingRecording,
                    reduceMotion: reduceMotion
                )
                .frame(height: waveHeight)
                .padding(.top, waveTop)
                .allowsHitTesting(false)
                .transition(.opacity.combined(with: .scale(scale: 0.94, anchor: .center)))
                .animation(
                    reduceMotion ? nil : .spring(response: 0.38, dampingFraction: 0.86),
                    value: isNonStreamingRecording
                )
            }

            if isRecording && !isScrolledBack {
                let hintTitle = isCancelArmed
                    ? K("Tap anywhere to keep recording")
                    : (model.isHoldToTalkActive ? K("Release to finish") : K("Tap anywhere to finish"))
                Text(hintTitle)
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.colors.textMuted.color)
                    .lineLimit(1)
                    .frame(maxWidth: .infinity)
                    .frame(height: hintHeight)
                    .padding(.top, hintTop)
                    .allowsHitTesting(false)
                    .transition(.opacity)
                    .accessibilityIdentifier("keyboard.finishHint")
            }

            if isProcessing {
                ProgressView()
                    .tint(theme.colors.textSecondary.color)
                    .frame(maxWidth: .infinity)
                    .frame(height: showLyrics ? 26 : 108)
                    .padding(.top, showLyrics ? 148 : 62)
                    .allowsHitTesting(false)
                    .accessibilityIdentifier("keyboard.processingSpinner")
            }

            if let ghostText = departingRecoveryText {
                recoveryStripCapsule(ghostText, interactive: false)
                    .padding(.top, 78)
                    .padding(.horizontal, horizontalInset)
                    .offset(y: (departingRecoveryAnimated && !reduceMotion) ? departingRecoveryStyle.offsetY : 0)
                    .scaleEffect((departingRecoveryAnimated && !reduceMotion) ? departingRecoveryStyle.scale : 1.0)
                    .opacity(departingRecoveryAnimated ? 0.0 : 1.0)
                    .allowsHitTesting(false)
                    .zIndex(14)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
    }

    private var processingRawText: String? {
        let raw = model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines)
        return raw.isEmpty ? nil : raw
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
            recoveryStripCapsule(recovered, interactive: true)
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

    private func recoveryStripCapsule(_ recovered: String, interactive: Bool) -> some View {
        let maxStripWidth = min(340, max(200, padSize.width - horizontalInset * 2))
        let isRawFromPolishFailure = model.failedPolishRawText != nil && recovered == model.failedPolishRawText
        let insertTitle = isRawFromPolishFailure ? K("Insert Raw") : K("Insert Last")
        return HStack(spacing: 8) {
            Button {
                guard interactive else { return }
                VoxtHaptics.lightImpact()
                triggerDepartingRecovery(recovered, style: .confirmedUp)
                model.insertRecovery()
            } label: {
                HStack(spacing: 6) {
                    HStack(spacing: 4) {
                        Image(systemName: "arrow.turn.down.right")
                            .font(.system(size: 12, weight: .semibold))
                        Text(insertTitle)
                            .font(.system(size: 12.5, weight: .semibold))
                            .fixedSize()
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)

                    Text(KeyboardView.compactRecoveryPreview(recovered, maxChars: 24))
                        .font(.system(size: 12.5, weight: .regular))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                        .truncationMode(.tail)
                }
                .frame(height: 32)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier(interactive ? "keyboard.recovery.insert" : "keyboard.recovery.ghostInsert")

            Button {
                guard interactive else { return }
                VoxtHaptics.lightImpact()
                triggerDepartingRecovery(recovered, style: .dismissedInPlace)
                model.dismissRecovery()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textMuted.color)
                    .frame(width: 24, height: 24)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(K("Dismiss"))
            .accessibilityIdentifier(interactive ? "keyboard.recovery.dismiss" : "keyboard.recovery.ghostDismiss")
        }
        .padding(.leading, 12)
        .padding(.trailing, 6)
        .frame(height: 32)
        .frame(maxWidth: maxStripWidth)
        .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: interactive ? pressAmount : 0))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier(interactive ? "keyboard.recovery.strip" : "keyboard.recovery.ghost")
    }

    private func triggerDepartingRecovery(_ text: String, style: RecoveryDismissStyle) {
        departingRecoveryToken &+= 1
        let token = departingRecoveryToken
        departingRecoveryText = text
        departingRecoveryStyle = style
        departingRecoveryAnimated = false
        Task { @MainActor in
            await Task.yield()
            guard departingRecoveryToken == token else { return }
            let duration = reduceMotion ? 0.16 : style.duration
            withAnimation(.easeOut(duration: duration)) {
                departingRecoveryAnimated = true
            }
            try? await Task.sleep(for: .milliseconds(250))
            guard departingRecoveryToken == token else { return }
            departingRecoveryText = nil
            departingRecoveryAnimated = false
        }
    }

    private var currentIdleWarning: String? {
        if case .warning(let alert, _) = model.caption {
            let isSavedFailure: Bool
            if case .failed = model.status, model.saved != nil {
                isSavedFailure = true
            } else {
                isSavedFailure = false
            }
            return KeyboardModel.formattedSavedAlert(alert, saved: isSavedFailure, language: model.language)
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
                    if !isActive {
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
                            .frame(width: returnWidth, height: 40)
                            .contentShape(Capsule())
                        }
                        .buttonStyle(.plain)
                        .modifier(FullPadGlassModifier(style: glassStyle, prominent: returnKeyProminent, pressAmount: pressAmount))
                        .accessibilityLabel(returnLabel)
                        .accessibilityIdentifier("keyboard.returnKey")
                        .transition(.opacity)
                    } else {
                        Color.clear
                            .frame(width: returnWidth, height: 40)
                            .accessibilityHidden(true)
                    }
                }

                if !(isRecording && isCancelArmed) {
                    bottomCenterControl
                        .transition(.opacity.combined(with: .scale(scale: 0.95)))
                }
            }
            .frame(height: 40)
            .animation(
                reduceMotion ? nil : .spring(response: 0.24, dampingFraction: 0.86),
                value: isCancelArmed
            )
        }
    }

    private func armCancelConfirm() {
        VoxtHaptics.lightImpact()
        cancelDisarmTask?.cancel()
        if reduceMotion {
            isCancelArmed = true
        } else {
            withAnimation(.spring(response: 0.24, dampingFraction: 0.86)) {
                isCancelArmed = true
            }
        }
        cancelDisarmTask = Task { @MainActor in
            try? await Task.sleep(for: .milliseconds(3500))
            guard !Task.isCancelled else { return }
            disarmCancelConfirm()
        }
    }

    private func disarmCancelConfirm() {
        cancelDisarmTask?.cancel()
        cancelDisarmTask = nil
        if reduceMotion {
            isCancelArmed = false
        } else {
            withAnimation(.spring(response: 0.22, dampingFraction: 0.88)) {
                isCancelArmed = false
            }
        }
    }

    @ViewBuilder
    private var bottomLeftControl: some View {
        if isRecording {
            if isCancelArmed {
                HStack(spacing: 10) {
                    Button {
                        disarmCancelConfirm()
                        VoxtHaptics.mediumImpact()
                        model.cancel()
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "trash")
                                .font(.system(size: 12.5, weight: .semibold))
                            Text(K("Discard"))
                                .font(.system(size: 13, weight: .semibold))
                                .lineLimit(1)
                        }
                        .foregroundStyle(theme.colors.danger.color)
                        .padding(.horizontal, 15)
                        .frame(height: 40)
                        .background(Capsule().fill(theme.colors.dangerSoft.color))
                        .overlay(
                            Capsule().strokeBorder(
                                theme.colors.danger.color.opacity(theme.isDark ? 0.36 : 0.28),
                                lineWidth: 1
                            )
                        )
                        .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(K("Discard"))
                    .accessibilityIdentifier("keyboard.cancelConfirm.discard")

                    Button {
                        VoxtHaptics.lightImpact()
                        disarmCancelConfirm()
                    } label: {
                        Text(K("Keep"))
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.horizontal, 16)
                            .frame(height: 40)
                            .contentShape(Capsule())
                    }
                    .buttonStyle(.plain)
                    .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
                    .accessibilityLabel(K("Keep"))
                    .accessibilityIdentifier("keyboard.cancelConfirm.keep")
                }
                .transition(.opacity.combined(with: .scale(scale: 0.94, anchor: .leading)))
            } else {
                Button {
                    armCancelConfirm()
                } label: {
                    Image(systemName: "xmark")
                        .font(.system(size: 15, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .frame(width: 40, height: 40)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
                .voxtGlassID("fp.left", in: glassNamespace)
                .accessibilityLabel(K("Cancel"))
                .accessibilityIdentifier("keyboard.cancel")
            }
        } else if isProcessing {
            Button {
                VoxtHaptics.lightImpact()
                model.cancelProcessing()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .frame(width: 40, height: 40)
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
                    height: 40,
                    transparentGlass: true,
                    makeButton: makeNextKeyboardButton
                )
                .frame(width: 40, height: 40)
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
                .frame(width: 40, height: 40)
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
                .frame(width: 40, height: 40)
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
            .offset(x: repolishShakeOffset)
            .accessibilityIdentifier("keyboard.repolish")
            .onReceive(model.$repolishFailureToken.dropFirst()) { _ in
                VoxtHaptics.warning()
                guard !reduceMotion else { return }
                Task { @MainActor in
                    let steps: [(CGFloat, Double)] = [(-5, 0.06), (4, 0.08), (-2.5, 0.08), (0, 0.08)]
                    for (offset, dur) in steps {
                        withAnimation(.easeOut(duration: dur)) {
                            repolishShakeOffset = offset
                        }
                        try? await Task.sleep(for: .milliseconds(Int((dur * 1000).rounded())))
                    }
                }
            }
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
                        .lineLimit(1)
                    VoxtElapsedTimer(since: model.startedAt)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                .layoutPriority(1)
                .fixedSize(horizontal: true, vertical: false)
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
                            .truncationMode(.tail)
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
        .frame(height: 34)
        .modifier(FullPadGlassModifier(style: glassStyle, pressAmount: pressAmount))
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("keyboard.dockCenter")
        .frame(maxWidth: FullPadLayout.maxStatusCapsuleWidth(forWidth: padSize.width))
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
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    func body(content: Content) -> some View {
        let baseGlass = content
            .voxtGlass(
                .regular,
                tint: prominent ? theme.colors.ink.color : nil,
                interactive: true,
                in: Capsule()
            )
        switch style {
        case .liquidGlass:
            baseGlass
        case .tactile:
            baseGlass
                .scaleEffect(reduceMotion ? 1.0 : CGFloat(1.0 - pressAmount * 0.025))
                .shadow(
                    color: Color.black.opacity(
                        theme.isDark ? max(0, 0.24 - pressAmount * 0.14) : max(0, 0.08 - pressAmount * 0.05)
                    ),
                    radius: max(1, 6 - pressAmount * 4),
                    y: max(0.5, 2 - pressAmount * 1.5)
                )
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
                .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textSecondary.color)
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

    private var thumbBackground: some View {
        Capsule()
            .fill(theme.colors.ink.color)
            .shadow(color: Color.black.opacity(theme.isDark ? 0.26 : 0.10), radius: 4, y: 1)
    }
}

// MARK: - Unified 3-Layer VoxtSiriWave Ribbon (Single-Pass Canvas, ProMotion VSync, Exponential Smoother)

/// Exponential attack/decay smoother eliminating discontinuous 15 Hz meter steps on ProMotion displays.
public struct FullPadWaveSmoother: Sendable {
    private var current: Double = 0
    private var lastTime: Double = 0

    public init() {}

    public mutating func reset() {
        current = 0
        lastTime = 0
    }

    public mutating func advance(target: Double, time: Double) -> Double {
        let clampedTarget = target.isFinite ? min(max(target, 0), 1) : 0
        guard time > 0 else {
            current = clampedTarget
            return current
        }
        let dt = lastTime == 0 ? 1.0 / 120.0 : min(max(time - lastTime, 0.001), 0.08)
        lastTime = time
        let rate = clampedTarget > current ? 18.0 : 8.5
        let alpha = 1.0 - exp(-rate * dt)
        current += (clampedTarget - current) * alpha
        return min(max(current, 0), 1)
    }
}

private final class FullPadWaveLevelBox {
    var target: Double = 0
    var smoother = FullPadWaveSmoother()
}

private struct KeyboardFullPadWaveBand: View {
    let model: KeyboardModel
    let isRecording: Bool
    let isExpanded: Bool
    let reduceMotion: Bool

    @Environment(\.voxtTheme) private var theme
    @State private var levelBox = FullPadWaveLevelBox()
    @State private var startDate = Date()

    var body: some View {
        let baseColor = theme.colors.ink.color
        let paused = reduceMotion || !isRecording

        TimelineView(.animation(paused: paused)) { timeline in
            let elapsed = paused ? 0.9 : max(0, timeline.date.timeIntervalSince(startDate))
            let smoothed = paused ? 0.0 : levelBox.smoother.advance(target: levelBox.target, time: elapsed)
            let activeEnergy = isRecording ? pow(max(0.08, smoothed), 0.55) : 0.0
            let strokeScale: CGFloat = isExpanded ? 1.15 : 1.0
            let alphaScale: Double = isRecording ? 1.0 : 0.26

            Canvas(rendersAsynchronously: false) { context, size in
                guard size.width > 4, size.height > 4 else { return }
                let bounds = CGRect(origin: .zero, size: size)
                let midY = size.height / 2

                var horizon = Path()
                horizon.move(to: CGPoint(x: 0, y: midY))
                horizon.addLine(to: CGPoint(x: size.width, y: midY))
                context.stroke(
                    horizon,
                    with: .linearGradient(
                        Gradient(stops: [
                            .init(color: baseColor.opacity(0.0), location: 0.0),
                            .init(color: baseColor.opacity(0.16 * alphaScale), location: 0.5),
                            .init(color: baseColor.opacity(0.0), location: 1.0),
                        ]),
                        startPoint: CGPoint(x: 0, y: midY),
                        endPoint: CGPoint(x: size.width, y: midY)
                    ),
                    lineWidth: 0.6
                )

                for idx in 0..<3 {
                    let paths = VoxtSiriWave.ribbonPaths(
                        in: bounds,
                        layerIndex: idx,
                        elapsed: elapsed,
                        active: activeEnergy
                    )
                    let layerOpacity: Double = [0.34, 0.60, 0.88][idx] * alphaScale
                    let layerWidth: CGFloat = [1.25, 1.55, 2.0][idx] * strokeScale

                    context.fill(
                        paths.fill,
                        with: .linearGradient(
                            Gradient(stops: [
                                .init(color: baseColor.opacity(0.0), location: 0.0),
                                .init(color: baseColor.opacity(layerOpacity * 0.16), location: 0.5),
                                .init(color: baseColor.opacity(0.0), location: 1.0),
                            ]),
                            startPoint: CGPoint(x: 0, y: midY),
                            endPoint: CGPoint(x: size.width, y: midY)
                        )
                    )

                    context.stroke(
                        paths.stroke,
                        with: .linearGradient(
                            Gradient(stops: [
                                .init(color: baseColor.opacity(0.0), location: 0.0),
                                .init(color: baseColor.opacity(layerOpacity), location: 0.22),
                                .init(color: baseColor.opacity(layerOpacity), location: 0.78),
                                .init(color: baseColor.opacity(0.0), location: 1.0),
                            ]),
                            startPoint: CGPoint(x: 0, y: midY),
                            endPoint: CGPoint(x: size.width, y: midY)
                        ),
                        style: StrokeStyle(lineWidth: layerWidth, lineCap: .round, lineJoin: .round)
                    )
                }
            }
        }
        .onReceive(model.$status) { status in
            if case .recording(let next) = status {
                levelBox.target = next.isFinite ? Double(min(max(next, 0), 1)) : 0
            } else {
                levelBox.target = 0
                levelBox.smoother.reset()
            }
        }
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
    @State private var viewportHeight: CGFloat = 184
    @State private var userInteracting = false
    @State private var scrollEdges = FullPadScrollEdgeState()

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
        let hasTopFade: Bool = {
            if #available(iOS 18.0, macOS 15.0, *) {
                return scrollEdges.hasTop
            }
            return isOverflowing
        }()
        let hasBottomFade: Bool = {
            if #available(iOS 18.0, macOS 15.0, *) {
                return scrollEdges.hasBottom
            }
            return isOverflowing && isScrolledBack
        }()

        Group {
            if !text.isEmpty {
                ScrollViewReader { proxy in
                    ScrollView(.vertical, showsIndicators: false) {
                        VStack(alignment: .leading, spacing: 0) {
                            Text(text)
                                .font(.system(size: 16.5, weight: .regular))
                                .foregroundStyle(ink)
                                .lineSpacing(6)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.top, 14)
                                .padding(.bottom, 46)
                                .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { newHeight in
                                    contentHeight = newHeight
                                }

                            Color.clear
                                .frame(height: 1)
                                .id("fullPadLyricsBottom")

                            Spacer(minLength: 0)
                        }
                        .frame(minHeight: viewportHeight, alignment: .topLeading)
                        .contentShape(Rectangle())
                        .onTapGesture {
                            onTapFinish()
                        }
                    }
                    .defaultScrollAnchor(.bottom)
                    .modifier(FullPadScrollEdgeObserver(scrollEdges: $scrollEdges))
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
                    .mask {
                        LinearGradient(
                            stops: FullPadLyricsMask.gradientStops(
                                hasTop: hasTopFade,
                                hasBottom: hasBottomFade
                            ),
                            startPoint: .top,
                            endPoint: .bottom
                        )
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
        .onChange(of: staticText) { _, next in
            guard let next else { return }
            let bounded = LiveTranscriptWindow.tailDisplay(next, maxChars: 600)
            if bounded != text {
                text = bounded
            }
        }
    }
}

private struct FullPadContactRipple: View {
    let origin: CGPoint
    let isDark: Bool
    @State private var expanded = false

    var body: some View {
        Circle()
            .strokeBorder(
                (isDark ? Color.white : Color.black).opacity(expanded ? 0 : (isDark ? 0.16 : 0.10)),
                lineWidth: 1.25
            )
            .frame(width: 96, height: 96)
            .scaleEffect(expanded ? 1.0 : 0.22)
            .position(origin)
            .onAppear {
                withAnimation(.easeOut(duration: 0.36)) {
                    expanded = true
                }
            }
    }
}

private struct FullPadScrollEdgeObserver: ViewModifier {
    @Binding var scrollEdges: FullPadScrollEdgeState

    func body(content: Content) -> some View {
        if #available(iOS 18.0, macOS 15.0, *) {
            content.onScrollGeometryChange(for: FullPadScrollEdgeState.self) { geo in
                let hasTop = (geo.contentOffset.y + geo.contentInsets.top) > 2
                let hasBottom = (geo.contentOffset.y + geo.containerSize.height)
                    < (geo.contentSize.height - geo.contentInsets.bottom - 2)
                return FullPadScrollEdgeState(hasTop: hasTop, hasBottom: hasBottom)
            } action: { _, next in
                if next != scrollEdges {
                    scrollEdges = next
                }
            }
        } else {
            content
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
