import Combine
import SwiftUI
import VoxtBridge
import VoxtDesign
#if os(iOS)
import UIKit
#endif

/// The Voxt voice-first keyboard: Liquid Glass top mode rail / live status pill,
/// centered monochrome voice stage with live waveform, and native-feeling Liquid Glass
/// utility dock with dynamic return key and long-press globe switcher.
public struct KeyboardView: View {
    let model: KeyboardModel
    @StateObject private var observer: KeyboardModelStructureObserver
    /// Whether to show the next-keyboard key (`UIInputViewController.needsInputModeSwitchKey`).
    let showsNextKeyboard: Bool
    let nextKeyboard: () -> Void
    /// Optional contextual label for the Return key (e.g. Send, Search, Go, Done, Next).
    let returnKeyTitle: String?
    /// True when the Return key represents a primary submission action (Send/Search/Go).
    let returnKeyProminent: Bool
    #if os(iOS)
    /// Optional native UIButton factory for long-press system keyboard picker (`handleInputModeList`).
    let makeNextKeyboardButton: (() -> UIButton)?
    #endif

    @Environment(\.colorScheme) private var scheme
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Namespace private var stageNamespace
    @State private var touching = false
    @State private var inviteBreath = false
    @GestureState private var orbPressing = false
    @State private var dragBase: DictationFeature = .transcribe

    /// How far the finger slides before the side changes.
    static let sideDistance: CGFloat = 36

    private var theme: VoxtTheme {
        VoxtTheme(colorScheme: scheme, contrast: contrast, foundationV2: model.uiLab.designFoundationV2)
    }

    #if os(iOS)
    public init(
        model: KeyboardModel,
        showsNextKeyboard: Bool,
        nextKeyboard: @escaping () -> Void,
        returnKeyTitle: String? = nil,
        returnKeyProminent: Bool = false,
        makeNextKeyboardButton: (() -> UIButton)? = nil
    ) {
        self.model = model
        _observer = StateObject(wrappedValue: KeyboardModelStructureObserver(model: model))
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
        self.returnKeyTitle = returnKeyTitle
        self.returnKeyProminent = returnKeyProminent
        self.makeNextKeyboardButton = makeNextKeyboardButton
    }
    #else
    public init(
        model: KeyboardModel,
        showsNextKeyboard: Bool,
        nextKeyboard: @escaping () -> Void,
        returnKeyTitle: String? = nil,
        returnKeyProminent: Bool = false
    ) {
        self.model = model
        _observer = StateObject(wrappedValue: KeyboardModelStructureObserver(model: model))
        self.showsNextKeyboard = showsNextKeyboard
        self.nextKeyboard = nextKeyboard
        self.returnKeyTitle = returnKeyTitle
        self.returnKeyProminent = returnKeyProminent
    }
    #endif

    private var usesTopReclaimLayout: Bool {
        model.uiLab.keyboardRecordingUX != .legacy
    }

    public var body: some View {
        Group {
            if usesTopReclaimLayout, model.status != .off, model.status != .needsFullAccess {
                topReclaimKeyboardBody
            } else {
                VStack(spacing: 0) {
                    topBar
                        .frame(height: 42)
                        .padding(.top, 10)
                        .padding(.horizontal, 12)
                    Spacer(minLength: 4)
                    centerStage
                        .animation(VoxtMotion.resolved(VoxtMotion.stage, reduceMotion: reduceMotion), value: stageKey)
                    Spacer(minLength: 4)
                    dock
                        .padding(.horizontal, 12)
                        .padding(.bottom, 10)
                }
            }
        }
        .frame(maxWidth: 600, maxHeight: .infinity)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .environment(\.voxtTheme, theme)
        .tint(theme.colors.ink.color)
        .environment(\.locale, AppLocalization.locale(for: model.language))
        .onAppear(perform: model.appear)
        .onChange(of: ObjectIdentifier(model)) { _, _ in
            observer.bind(model)
        }
        .onDisappear {
            touching = false
            model.disappear()
        }
        .onChange(of: model.canUndo) { oldValue, newValue in
            if !oldValue && newValue {
                VoxtHaptics.success()
            }
        }
        .onChange(of: model.isRecording) { oldValue, newValue in
            if !oldValue && newValue && !touching {
                VoxtHaptics.mediumImpact()
            }
        }
    }

    private var stageKey: Int {
        if model.stage == .listening { return 1 }
        switch model.status {
        case .processing: return 2
        case .off: return 3
        case .needsFullAccess: return 4
        default: return 0
        }
    }

    // MARK: - Top Liquid Glass Bar

    @ViewBuilder
    private var topBar: some View {
        VoxtGlassContainer(spacing: 12) {
            if model.stage == .listening {
                HStack(spacing: 8) {
                    if model.uiLab.designFoundationV2 {
                        VoxtStatusPill(
                            model.choice == .translate ? K("Translate") : K("Transcribe"),
                            useGlass: true,
                            leading: { VoxtRecordingDot() },
                            trailing: { VoxtElapsedTimer(since: model.startedAt) }
                        )
                        .voxtGlassID("kb.top", in: stageNamespace)
                    } else {
                        Button {
                            let next: DictationFeature = model.choice == .transcribe ? .translate : .transcribe
                            VoxtHaptics.selection()
                            model.select(next)
                        } label: {
                            VoxtStatusPill(
                                model.choice == .translate ? K("Translate") : K("Transcribe"),
                                useGlass: true,
                                leading: { VoxtRecordingDot() },
                                trailing: { VoxtElapsedTimer(since: model.startedAt) }
                            )
                        }
                        .buttonStyle(.plain)
                        .voxtGlassID("kb.top", in: stageNamespace)
                    }

                    if let rawDevice = model.activeInputDevice {
                        let label = AudioInputDisplay.shortLabel(for: rawDevice)
                        if !label.isEmpty {
                            HStack(spacing: 4) {
                                Image(systemName: AudioInputDisplay.symbolName(for: rawDevice))
                                    .font(.system(size: 10.5, weight: .semibold))
                                Text(label)
                                    .font(.system(size: 11.5, weight: .medium))
                                    .lineLimit(1)
                            }
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .padding(.horizontal, 9)
                            .frame(height: 28)
                            .background(
                                Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.88) : Color.white.opacity(0.88))
                            )
                            .overlay(
                                Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                            )
                            .accessibilityIdentifier("keyboard.micBadge")
                        }
                    }
                }
            } else {
                switch model.status {
                case .processing(let translating):
                    VoxtStatusPill(
                        translating ? K("Translate") : K("Transcribe"),
                        useGlass: true,
                        leading: {
                            Image(systemName: "sparkles")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    )
                    .voxtGlassID("kb.top", in: stageNamespace)

                case .needsFullAccess:
                    Text("Voxt")
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 14)
                        .frame(height: 30)
                        .background(Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.92) : Color.white.opacity(0.92)))
                        .overlay(Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
                        .voxtGlassID("kb.top", in: stageNamespace)

                default:
                    let active = model.stage == .choosing ? model.choice : model.preferredChoice
                    // Balanced 3-zone top rail: Open Voxt (top-left), Mode Switcher (center),
                    // and wide Delete ⌫ pill (top-right, ~150 pt away from bottom-right Return/Send).
                    let modeSwitcher = VoxtSegmentedControl(
                        options: [
                            VoxtSegmentOption(.transcribe, title: K("Transcribe")),
                            VoxtSegmentOption(.translate, title: K("Translate")),
                        ],
                        selection: Binding(
                            get: { active },
                            set: { newChoice in
                                guard model.stage != .choosing else { return }
                                model.select(newChoice)
                            }
                        ),
                        style: .glass,
                        isEnabled: model.stage != .choosing
                    )
                    .voxtGlassID("kb.top", in: stageNamespace)

                    if model.uiLab.designFoundationV2 {
                        if model.stage == nil {
                            HStack(spacing: 6) {
                                VoxtDockKey(
                                    style: .standard,
                                    width: 44,
                                    height: 40,
                                    isCapsule: true,
                                    accessibilityLabel: K("Open Voxt"),
                                    action: model.openMainApp
                                ) {
                                    Image(systemName: "arrow.up.forward.app")
                                        .font(.system(size: 16.5, weight: .medium))
                                }

                                Spacer(minLength: 4)

                                modeSwitcher
                                    .layoutPriority(1)

                                Spacer(minLength: 4)

                                VoxtRepeatingDockKey(
                                    width: 52,
                                    height: 40,
                                    isCapsule: true,
                                    accessibilityLabel: K("Delete"),
                                    action: model.deleteBackward
                                )
                            }
                            .frame(maxWidth: .infinity)
                        } else {
                            modeSwitcher
                                .frame(maxWidth: .infinity)
                        }
                    } else {
                        ZStack {
                            modeSwitcher

                            if model.stage == nil {
                                HStack {
                                    VoxtDockKey(
                                        style: .standard,
                                        width: 48,
                                        height: 40,
                                        isCapsule: true,
                                        accessibilityLabel: K("Open Voxt"),
                                        action: model.openMainApp
                                    ) {
                                        Image(systemName: "arrow.up.forward.app")
                                            .font(.system(size: 16.5, weight: .medium))
                                    }

                                    Spacer()

                                    VoxtRepeatingDockKey(
                                        width: 56,
                                        height: 40,
                                        isCapsule: true,
                                        accessibilityLabel: K("Delete"),
                                        action: model.deleteBackward
                                    )
                                }
                            }
                        }
                        .frame(maxWidth: .infinity)
                    }
                }
            }
        }
    }

    // MARK: - Center Voice Stage

    @ViewBuilder
    private var centerStage: some View {
        if model.stage == .listening {
            listeningStage
        } else {
            switch model.status {
            case .processing(let translating):
                processingStage(translating: translating)
            case .off:
                offStage
            case .needsFullAccess:
                fullAccessStage
            default:
                readyStage
            }
        }
    }

    private var readyStage: some View {
        VStack(spacing: 8) {
            VoxtGlassContainer(spacing: 16) {
                HStack(spacing: 18) {
                    if model.saved != nil {
                        if case .failed = model.status {
                            VoxtIconButton(
                                symbol: "clock",
                                style: .glass,
                                diameter: 46,
                                accessibilityLabel: K("History")
                            ) {
                                VoxtHaptics.lightImpact()
                                model.openHistory()
                            }
                        } else {
                            VoxtIconButton(
                                symbol: "trash",
                                style: .glass,
                                diameter: 46,
                                accessibilityLabel: K("Delete")
                            ) {
                                VoxtHaptics.lightImpact()
                                model.discardSaved()
                            }
                        }
                    }

                    heroOrb

                    if model.saved != nil {
                        // Offer 1-tap retry for both failed AND cancelled saved takes (symmetric stage).
                        VoxtIconButton(
                            symbol: "arrow.clockwise",
                            style: .elevated,
                            diameter: 46,
                            accessibilityLabel: K("Retry")
                        ) {
                            VoxtHaptics.lightImpact()
                            model.retry()
                        }
                    }
                }
            }
            captionArea
                .animation(VoxtMotion.resolved(.spring(response: 0.28, dampingFraction: 0.86), reduceMotion: reduceMotion), value: captionTransitionKey)
        }
        .padding(.horizontal, VoxtSpacing.sp4)
    }

    private var captionTransitionKey: String {
        if let s = model.dictionarySuggestion { return "dict:\(s.term)" }
        if let l = model.learnedDictionaryTerm { return "learned:\(l)" }
        if model.recoveryText != nil { return "recovery" }
        return String(describing: model.caption)
    }

    private var heroOrb: some View {
        let activeChoosing = model.stage == .choosing
        return ZStack {
            // Subtle breathing halo gently invites the thumb without visual noise.
            KeyboardHeroOrbHalo(
                model: model,
                activeChoosing: activeChoosing,
                inviteBreath: inviteBreath,
                reduceMotion: reduceMotion
            )

            Image(systemName: "mic.fill")
                .font(.system(size: 27, weight: .semibold))
                .foregroundStyle(theme.colors.onInk.color)
                .frame(width: 82, height: 82)
                .background(Circle().fill(theme.colors.ink.color))
                .shadow(
                    color: .black.opacity(touching ? (theme.isDark ? 0.24 : 0.12) : (theme.isDark ? 0.42 : 0.16)),
                    radius: touching ? 6 : 14,
                    y: touching ? 2 : 6
                )
        }
        .onAppear {
            guard !reduceMotion else { return }
            inviteBreath = true
        }
        .scaleEffect(touching && !reduceMotion ? 0.93 : 1.0)
        .animation(VoxtMotion.resolved(.spring(response: 0.22, dampingFraction: 0.72), reduceMotion: reduceMotion), value: touching)
        .frame(width: 108, height: 104)
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .updating($orbPressing) { _, state, _ in
                    state = true
                }
                .onChanged { _ in
                    if !touching {
                        touching = true
                        VoxtHaptics.mediumImpact()
                        model.press()
                    }
                }
                .onEnded { _ in
                    endOrbTouch()
                }
        )
        .onChange(of: model.isHoldToTalkActive) { _, active in
            if active {
                VoxtHaptics.lightImpact()
            }
        }
        .onChange(of: orbPressing) { _, active in
            if !active {
                endOrbTouch()
            }
        }
        .onDisappear {
            touching = false
        }
        .accessibilityElement()
        .accessibilityLabel(K("Speak"))
        .accessibilityHint(K("Tap to start and stop, or hold to speak and release to finish."))
        .accessibilityAction {
            model.press()
            model.release()
        }
    }

    @ViewBuilder
    private var captionArea: some View {
        switch model.caption {
        case .choosing:
            Text(model.isHoldToTalkActive
                 ? K("Release to finish")
                 : K("Hold to speak, or tap to keep going"))
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(model.isHoldToTalkActive ? theme.colors.textPrimary.color : theme.colors.textSecondary.color)
                .lineLimit(1)
                .minimumScaleFactor(0.85)
                .frame(minHeight: 26)

        case .warning(let alert, let undo):
            HStack(spacing: 6) {
                HStack(spacing: 5) {
                    Image(systemName: "exclamationmark.circle.fill")
                        .font(.system(size: 11.5))
                    Text(withSavedNotice(alert))
                        .font(.system(size: 12, weight: .medium))
                        .lineLimit(2)
                        .multilineTextAlignment(.center)
                }
                .foregroundStyle(theme.colors.textPrimary.color)
                .padding(.horizontal, VoxtSpacing.sp3)
                .padding(.vertical, 5)
                .background(Capsule().fill(theme.colors.warningSoft.color))
                .frame(minHeight: 26)

                if undo {
                    VoxtKeyPill(K("Undo"), symbol: "arrow.uturn.backward") {
                        model.undo()
                    }
                }

                if model.failedPolishRawText != nil {
                    Button {
                        VoxtHaptics.lightImpact()
                        model.repolishFailedTake()
                    } label: {
                        HStack(spacing: 5) {
                            if model.isRepolishing {
                                ProgressView()
                                    .controlSize(.mini)
                                    .tint(theme.colors.onInk.color)
                            }
                            Text(K("Re-polish"))
                                .font(.system(size: 12, weight: .semibold))
                                .lineLimit(1)
                        }
                        .foregroundStyle(theme.colors.onInk.color)
                        .padding(.horizontal, 11)
                        .frame(height: 30)
                        .background(Capsule().fill(theme.colors.ink.color))
                    }
                    .buttonStyle(.plain)
                    .disabled(model.isRepolishing)
                    .accessibilityIdentifier("keyboard.repolish")
                }
            }

        case .undo:
            VoxtKeyPill(K("Undo"), symbol: "arrow.uturn.backward") {
                model.undo()
            }

        case .speak:
            if model.showPausedWhileClosedPill {
                pausedWhileClosedPill
            } else if let suggestion = model.dictionarySuggestion {
                dictionarySuggestionPill(suggestion)
            } else if let learned = model.learnedDictionaryTerm {
                HStack(spacing: 5) {
                    Image(systemName: "checkmark.circle.fill")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                    Text(String(format: K("Added \"%@\" to Dictionary"), learned))
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                .frame(minHeight: 26)
            } else if let recovered = model.recoveryText {
                recoveryPreviewPill(recovered)
            } else if let compileModel = model.compileNeededModel {
                VoxtKeyPill(String(format: K("Compile %@ in Voxt"), compileModel), symbol: "cpu") {
                    VoxtHaptics.lightImpact()
                    model.openLocalModelsToCompile()
                }
            } else {
                Text(model.saved != nil && model.status == .ready ? K("Saved in History") : K("Tap to speak"))
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(minHeight: 26)
            }
        }
    }

    private func recoveryPreviewPill(_ text: String) -> some View {
        let preview = Self.compactRecoveryPreview(text)
        return HStack(spacing: 6) {
            Button {
                VoxtHaptics.lightImpact()
                model.insertRecovery()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: "text.insert")
                        .font(.system(size: 11.5, weight: .semibold))
                    Text(K("Insert"))
                        .font(.system(size: 11.5, weight: .semibold))
                        .lineLimit(1)
                    if !preview.isEmpty {
                        Text(preview)
                            .font(.system(size: 11.5, weight: .regular))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                            .truncationMode(.tail)
                    }
                }
                .foregroundStyle(theme.colors.textPrimary.color)
                .padding(.leading, 10)
                .padding(.trailing, 4)
                .frame(height: 30)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("keyboard.recovery.insert")

            Button {
                VoxtHaptics.lightImpact()
                model.dismissRecovery()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(width: model.uiLab.designFoundationV2 ? 34 : 22, height: model.uiLab.designFoundationV2 ? 34 : 22)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .padding(.trailing, model.uiLab.designFoundationV2 ? 0 : 4)
            .accessibilityLabel(K("Dismiss"))
            .accessibilityIdentifier("keyboard.recovery.dismiss")
        }
        .frame(height: 30)
        .background(Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.94) : Color.white.opacity(0.94)))
        .overlay(Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
        .transition(.opacity.combined(with: .scale(scale: 0.96)))
    }

    static func compactRecoveryPreview(_ text: String, maxChars: Int = 15) -> String {
        let collapsed = text
            .components(separatedBy: .whitespacesAndNewlines)
            .filter { !$0.isEmpty }
            .joined(separator: " ")
        guard collapsed.count > maxChars else { return collapsed }
        return String(collapsed.prefix(maxChars)) + "…"
    }

    private var pausedWhileClosedPill: some View {
        HStack(spacing: 6) {
            Text(K("Paused while closed"))
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(theme.colors.textSecondary.color)
                .lineLimit(1)

            Button {
                VoxtHaptics.lightImpact()
                model.openKeyboardMicSettings()
            } label: {
                HStack(spacing: 3) {
                    Text(K("Keep recording"))
                        .font(.system(size: 11.5, weight: .semibold))
                        .lineLimit(1)
                    Image(systemName: "chevron.right")
                        .font(.system(size: 9.5, weight: .bold))
                }
                .foregroundStyle(theme.colors.onInk.color)
                .padding(.horizontal, 9)
                .frame(height: 22)
                .background(Capsule().fill(theme.colors.ink.color))
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("keyboard.pausedWhileClosed.settings")

            Button {
                VoxtHaptics.lightImpact()
                model.dismissPausedWhileClosedPill()
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 10, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(width: model.uiLab.designFoundationV2 ? 34 : 22, height: model.uiLab.designFoundationV2 ? 34 : 22)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(K("Dismiss"))
        }
        .padding(.leading, 10)
        .padding(.trailing, model.uiLab.designFoundationV2 ? 0 : 5)
        .frame(height: 30)
        .background(Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.94) : Color.white.opacity(0.94)))
        .overlay(Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
        .transition(.opacity.combined(with: .scale(scale: 0.96)))
    }

    private func dictionarySuggestionPill(_ suggestion: DictionarySuggestion) -> some View {
        let pairText = suggestion.term
        return HStack(spacing: 6) {
            Image(systemName: "text.badge.plus")
                .font(.system(size: 11.5, weight: .semibold))
                .foregroundStyle(theme.colors.textSecondary.color)

            Text(pairText)
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
                .truncationMode(.middle)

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
                    .frame(width: model.uiLab.designFoundationV2 ? 34 : 22, height: model.uiLab.designFoundationV2 ? 34 : 22)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(K("Dismiss"))
        }
        .padding(.leading, 10)
        .padding(.trailing, model.uiLab.designFoundationV2 ? 0 : 5)
        .frame(height: 30)
        .background(Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.94) : Color.white.opacity(0.94)))
        .overlay(Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
        .transition(.opacity.combined(with: .scale(scale: 0.96)))
    }

    private var listeningStage: some View {
        legacyListeningStage
    }

    private var legacyListeningStage: some View {
        VStack(spacing: 8) {
            VoxtGlassContainer(spacing: 16) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 14) {
                        listeningCancelButton
                        listeningCapsule(width: 212)
                        Color.clear
                            .frame(width: 48, height: 48)
                            .accessibilityHidden(true)
                    }
                    HStack(spacing: 12) {
                        listeningCancelButton
                        listeningCapsule(width: 196)
                    }
                }
            }

            if !model.liveTranscript.isEmpty {
                Text(LiveTranscriptWindow.tailDisplay(model.liveTranscript, maxChars: 160))
                    .font(.system(size: 13, weight: .medium))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(1)
                    .truncationMode(.head)
                    .padding(.horizontal, 12)
                    .frame(minHeight: 26)
            } else if model.noisyEnvironmentNudge {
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
                        Image(systemName: "arrow.up.forward")
                            .font(.system(size: 10.5, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 12)
                    .frame(height: 26)
                    .background(Capsule().fill(theme.colors.warningSoft.color))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("keyboard.noisyNudge")
            } else if model.isConnectingMic {
                Text(K("Connecting mic…"))
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(minHeight: 26)
            } else {
                Text(K("Tap to finish"))
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(minHeight: 26)
            }

            if !model.note.isEmpty {
                Text(model.note)
                    .font(.system(size: 11, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
                    .padding(.horizontal, 12)
            }
        }
        .padding(.horizontal, VoxtSpacing.sp4)
    }

    private var canvasListeningStage: some View {
        let softPacing = model.uiLab.transcriptPacing == .soft && !reduceMotion
        return VStack(spacing: 6) {
            ScrollViewReader { proxy in
                ScrollView(.vertical, showsIndicators: false) {
                    VStack(alignment: .leading, spacing: 0) {
                        Spacer(minLength: 0)
                        Text(model.liveTranscript)
                            .font(.system(size: 15, weight: .regular))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .lineSpacing(3)
                            .multilineTextAlignment(.leading)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .padding(.top, 12)
                            .padding(.horizontal, 4)
                            .animation(softPacing ? .easeOut(duration: 0.22) : nil, value: model.liveTranscript)
                        Color.clear
                            .frame(height: 1)
                            .id("kbStreamBottom")
                    }
                    .frame(minHeight: 80)
                }
                .frame(height: 80)
                .mask(
                    LinearGradient(
                        stops: [
                            .init(color: .clear, location: 0.0),
                            .init(color: .black, location: 0.24),
                            .init(color: .black, location: 1.0),
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .onChange(of: model.liveTranscript) { _, _ in
                    if softPacing {
                        withAnimation(.easeOut(duration: 0.18)) {
                            proxy.scrollTo("kbStreamBottom", anchor: .bottom)
                        }
                    } else {
                        proxy.scrollTo("kbStreamBottom", anchor: .bottom)
                    }
                }
                .accessibilityIdentifier("keyboard.canvas.stream")
            }

            HStack(spacing: 12) {
                VoxtCancelConfirmButton(
                    cancelAccessibilityLabel: K("Cancel"),
                    confirmTitle: K("Discard?"),
                    height: 44
                ) {
                    model.cancel()
                }
                .voxtGlassID("kb.cancel", in: stageNamespace)

                KeyboardSlimFinishCapsule(
                    model: model,
                    doneTitle: K("Done"),
                    accessibilityLabel: K("Finish")
                ) {
                    VoxtHaptics.mediumImpact()
                    model.finish()
                }

                Color.clear
                    .frame(width: 44, height: 44)
                    .accessibilityHidden(true)
            }
        }
        .padding(.horizontal, VoxtSpacing.sp3)
    }

    private var ribbonListeningStage: some View {
        let softPacing = model.uiLab.transcriptPacing == .soft && !reduceMotion
        return VStack(spacing: 8) {
            HStack(spacing: 12) {
                VoxtCancelConfirmButton(
                    cancelAccessibilityLabel: K("Cancel"),
                    confirmTitle: K("Discard?"),
                    height: 44
                ) {
                    model.cancel()
                }
                .voxtGlassID("kb.cancel", in: stageNamespace)

                KeyboardSlimFinishCapsule(
                    model: model,
                    doneTitle: K("Done"),
                    accessibilityLabel: K("Finish")
                ) {
                    VoxtHaptics.mediumImpact()
                    model.finish()
                }

                Color.clear
                    .frame(width: 44, height: 44)
                    .accessibilityHidden(true)
            }

            Text(LiveTranscriptWindow.tailDisplay(model.liveTranscript, maxChars: 160))
                .font(.system(size: 13.5, weight: .medium))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(2)
                .lineSpacing(2)
                .multilineTextAlignment(.center)
                .frame(maxWidth: .infinity, minHeight: 38, maxHeight: 44, alignment: .bottom)
                .padding(.horizontal, 6)
                .animation(softPacing ? .easeOut(duration: 0.22) : nil, value: model.liveTranscript)
                .mask(
                    LinearGradient(
                        stops: [
                            .init(color: .clear, location: 0.0),
                            .init(color: .black, location: 0.32),
                            .init(color: .black, location: 1.0),
                        ],
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
                .accessibilityIdentifier("keyboard.ribbon.stream")
        }
        .padding(.horizontal, VoxtSpacing.sp3)
    }

    // MARK: - Top-Reclaim Dead-Center Layout (cy = 120 pt, 0 nested cards, 0 jump)

    private var topReclaimKeyboardBody: some View {
        let isListening = model.stage == .listening
        let isProcessing: Bool = {
            if case .processing = model.status { return true }
            return false
        }()
        let translating: Bool = {
            if case .processing(let t) = model.status { return t }
            return false
        }()
        let isActiveOrProcessing = isListening || isProcessing
        let useCapsule = model.uiLab.keyboardRecordingUX == .waveCapsule && isActiveOrProcessing

        return ZStack(alignment: .top) {
            if isActiveOrProcessing {
                topReclaimUpperZone(isProcessing: isProcessing, translating: translating)
                    .frame(height: 62)
                    .padding(.top, 10)
                    .padding(.horizontal, 16)
                    .transition(.opacity)
            } else {
                topBar
                    .frame(height: 36)
                    .padding(.top, 8)
                    .padding(.horizontal, 12)
                    .transition(.opacity)
            }

            if isActiveOrProcessing {
                HStack(spacing: 8) {
                    if isListening {
                        VoxtCancelConfirmButton(
                            cancelAccessibilityLabel: K("Cancel"),
                            confirmTitle: K("Discard?"),
                            height: 44
                        ) {
                            model.cancel()
                        }
                        .voxtGlassID("kb.cancel", in: stageNamespace)
                    } else {
                        VoxtIconButton(
                            symbol: "xmark",
                            style: .glass,
                            diameter: 44,
                            accessibilityLabel: K("Cancel")
                        ) {
                            VoxtHaptics.lightImpact()
                            model.cancelProcessing()
                        }
                        .voxtGlassID("kb.cancel", in: stageNamespace)
                    }
                    Spacer(minLength: 0)
                    if isListening, let rawDevice = model.activeInputDevice {
                        let label = AudioInputDisplay.shortLabel(for: rawDevice)
                        if !label.isEmpty && model.uiLab.keyboardRecordingUX == .waveOrb {
                            HStack(spacing: 4) {
                                Image(systemName: AudioInputDisplay.symbolName(for: rawDevice))
                                    .font(.system(size: 10.5, weight: .semibold))
                                Text(label)
                                    .font(.system(size: 11, weight: .medium))
                                    .lineLimit(1)
                            }
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .padding(.horizontal, 9)
                            .frame(height: 28)
                            .background(Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.88) : Color.white.opacity(0.88)))
                            .overlay(Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
                            .accessibilityIdentifier("keyboard.micBadge")
                        }
                    }
                }
                .frame(height: 44)
                .padding(.top, 98) // centerY = 120 pt
                .padding(.horizontal, 16)
            } else if model.saved != nil {
                HStack {
                    Spacer(minLength: 0)
                    if case .failed = model.status {
                        VoxtIconButton(symbol: "clock", style: .glass, diameter: 44, accessibilityLabel: K("History")) {
                            VoxtHaptics.lightImpact()
                            model.openHistory()
                        }
                    } else {
                        VoxtIconButton(symbol: "trash", style: .glass, diameter: 44, accessibilityLabel: K("Delete")) {
                            VoxtHaptics.lightImpact()
                            model.discardSaved()
                        }
                    }
                    Spacer().frame(width: 114)
                    VoxtIconButton(symbol: "arrow.clockwise", style: .elevated, diameter: 44, accessibilityLabel: K("Retry")) {
                        VoxtHaptics.lightImpact()
                        model.retry()
                    }
                    Spacer(minLength: 0)
                }
                .frame(height: 44)
                .padding(.top, 98)
            }

            // Immutable dead-center primary control: centerY = 120.0 pt in ALL states.
            Group {
                if isListening {
                    if useCapsule {
                        KeyboardWaveCapsuleButton(
                            model: model,
                            accessibilityLabel: K("Finish")
                        ) {
                            VoxtHaptics.mediumImpact()
                            model.finish()
                        }
                    } else {
                        KeyboardWaveOrbButton(
                            model: model,
                            reduceMotion: reduceMotion,
                            accessibilityLabel: K("Finish")
                        ) {
                            VoxtHaptics.mediumImpact()
                            model.finish()
                        }
                    }
                } else if isProcessing {
                    let isPolishing = !translating && !model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    let stageLabel = !model.waitingMessage.isEmpty
                        ? model.waitingMessage
                        : (translating ? K("Translating…") : (isPolishing ? K("Polishing…") : K("Transcribing…")))
                    topReclaimProcessingCenter(useCapsule: useCapsule, label: stageLabel)
                } else {
                    topReclaimIdleOrb
                }
            }
            .padding(.top, useCapsule ? 92 : 81) // 92 + 28 = 120 pt, 81 + 39 = 120 pt

            if !isActiveOrProcessing {
                topReclaimNoticeStrip
                    .frame(height: 30)
                    .padding(.top, 162)
                    .padding(.horizontal, 16)
            }

            topReclaimDock(isListening: isListening, isProcessing: isProcessing, translating: translating)
                .frame(height: 44)
                .padding(.top, 196)
                .padding(.horizontal, 12)
        }
        .frame(height: 248, alignment: .top)
        .animation(VoxtMotion.resolved(.spring(response: 0.24, dampingFraction: 0.86), reduceMotion: reduceMotion), value: stageKey)
    }

    @ViewBuilder
    private func topReclaimUpperZone(isProcessing: Bool, translating: Bool) -> some View {
        if isProcessing {
            let preview = !model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? model.rawSpeech
                : model.liveTranscript
            if model.hadLiveTranscriptInCurrentTake && !preview.isEmpty {
                KeyboardLiveTranscriptView(
                    model: model,
                    staticText: preview,
                    dimmed: true,
                    whisperText: nil,
                    reduceMotion: reduceMotion
                )
                .accessibilityIdentifier("keyboard.processing.streamPreview")
            } else {
                let isPolishing = !translating && !model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                let label = !model.waitingMessage.isEmpty
                    ? model.waitingMessage
                    : (translating ? K("Translating…") : (isPolishing ? K("Polishing…") : K("Transcribing…")))
                Text(label)
                    .font(.system(size: 12.5, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
            }
        } else if model.supportsRealtimeLiveCaptions {
            KeyboardLiveTranscriptView(
                model: model,
                staticText: nil,
                dimmed: false,
                whisperText: model.isConnectingMic ? K("Connecting mic…") : K("Listening…"),
                reduceMotion: reduceMotion
            )
            .accessibilityIdentifier("keyboard.liveTranscript")
        } else if model.noisyEnvironmentNudge {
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
                    Image(systemName: "arrow.up.forward")
                        .font(.system(size: 10.5, weight: .semibold))
                }
                .foregroundStyle(theme.colors.textPrimary.color)
                .padding(.horizontal, 12)
                .frame(height: 28)
                .background(Capsule().fill(theme.colors.warningSoft.color))
            }
            .buttonStyle(.plain)
            .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
            .accessibilityIdentifier("keyboard.noisyNudge")
        } else {
            Text(model.isConnectingMic ? K("Connecting mic…") : K("Listening, polishes when finished"))
                .font(.system(size: 12.5, weight: .medium))
                .foregroundStyle(theme.colors.textSecondary.color)
                .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .center)
        }
    }

    private var topReclaimIdleOrb: some View {
        let activeChoosing = model.stage == .choosing
        return ZStack {
            KeyboardHeroOrbHalo(
                model: model,
                activeChoosing: activeChoosing,
                inviteBreath: inviteBreath,
                reduceMotion: reduceMotion
            )
            .frame(width: 78, height: 78)

            Image(systemName: "mic.fill")
                .font(.system(size: 26, weight: .semibold))
                .foregroundStyle(theme.colors.onInk.color)
                .frame(width: 78, height: 78)
                .background(Circle().fill(theme.colors.ink.color))
                .shadow(
                    color: .black.opacity(touching ? (theme.isDark ? 0.24 : 0.12) : (theme.isDark ? 0.40 : 0.15)),
                    radius: touching ? 6 : 12,
                    y: touching ? 2 : 5
                )
        }
        .scaleEffect(touching && !reduceMotion ? 0.93 : 1.0)
        .animation(VoxtMotion.resolved(.spring(response: 0.22, dampingFraction: 0.72), reduceMotion: reduceMotion), value: touching)
        .frame(width: 78, height: 78)
        .contentShape(Circle())
        .gesture(
            DragGesture(minimumDistance: 0)
                .updating($orbPressing) { _, state, _ in state = true }
                .onChanged { _ in
                    if !touching {
                        touching = true
                        VoxtHaptics.mediumImpact()
                        model.press()
                    }
                }
                .onEnded { _ in endOrbTouch() }
        )
        .onChange(of: orbPressing) { _, active in
            if !active { endOrbTouch() }
        }
        .onDisappear { touching = false }
        .accessibilityElement()
        .accessibilityLabel(K("Speak"))
        .accessibilityHint(K("Tap to start and stop, or hold to speak and release to finish."))
        .accessibilityAction {
            model.press()
            model.release()
        }
    }

    private func topReclaimProcessingCenter(useCapsule: Bool, label: String) -> some View {
        let obsidianFill: Color = theme.isDark
            ? Color(.sRGB, red: 46.0 / 255.0, green: 46.0 / 255.0, blue: 50.0 / 255.0, opacity: 1.0)
            : Color(white: 0.09)
        let rimOpacity = theme.isDark ? 0.20 : 0.12
        return Group {
            if useCapsule {
                HStack(spacing: 8) {
                    ProgressView()
                        .tint(.white)
                        .controlSize(.small)
                    Text(label)
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(Color.white)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
                .padding(.horizontal, 16)
                .frame(width: 180, height: 56)
                .background(Capsule().fill(obsidianFill))
                .overlay(Capsule().strokeBorder(Color.white.opacity(rimOpacity), lineWidth: 0.75))
            } else {
                ProgressView()
                    .tint(.white)
                    .frame(width: 78, height: 78)
                    .background(Circle().fill(obsidianFill))
                    .overlay(Circle().strokeBorder(Color.white.opacity(rimOpacity), lineWidth: 0.75))
            }
        }
        .allowsHitTesting(false)
        .accessibilityLabel(label)
    }

    @ViewBuilder
    private var topReclaimNoticeStrip: some View {
        if model.stage == .choosing {
            Text(model.isHoldToTalkActive ? K("Release to finish") : K("Hold to speak, or tap to keep going"))
                .font(.system(size: 12, weight: .medium))
                .foregroundStyle(theme.colors.textSecondary.color)
                .lineLimit(1)
        } else if case .warning(let alert, _) = model.caption {
            HStack(spacing: 6) {
                Text(withSavedNotice(alert))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(1)
                    .truncationMode(.tail)
                if model.failedPolishRawText != nil {
                    Button {
                        VoxtHaptics.lightImpact()
                        model.repolishFailedTake()
                    } label: {
                        HStack(spacing: 4) {
                            if model.isRepolishing {
                                ProgressView()
                                    .controlSize(.mini)
                                    .tint(theme.colors.onInk.color)
                            }
                            Text(K("Re-polish"))
                                .font(.system(size: 11.5, weight: .semibold))
                                .lineLimit(1)
                        }
                        .foregroundStyle(theme.colors.onInk.color)
                        .padding(.horizontal, 10)
                        .frame(height: 26)
                        .background(Capsule().fill(theme.colors.ink.color))
                    }
                    .buttonStyle(.plain)
                    .disabled(model.isRepolishing)
                    .accessibilityIdentifier("keyboard.repolish")
                }
            }
        } else if model.showPausedWhileClosedPill {
            pausedWhileClosedPill
        } else if let suggestion = model.dictionarySuggestion {
            dictionarySuggestionPill(suggestion)
        } else if let learned = model.learnedDictionaryTerm {
            HStack(spacing: 5) {
                Image(systemName: "checkmark.circle.fill")
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                Text(String(format: K("Added \"%@\" to Dictionary"), learned))
                    .font(.system(size: 12, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
                    .truncationMode(.middle)
            }
        } else if let recovered = model.recoveryText {
            recoveryPreviewPill(recovered)
        } else if let compileModel = model.compileNeededModel {
            VoxtKeyPill(String(format: K("Compile %@ in Voxt"), compileModel), symbol: "cpu") {
                VoxtHaptics.lightImpact()
                model.openLocalModelsToCompile()
            }
        }
    }

    private func topReclaimDock(isListening: Bool, isProcessing: Bool, translating: Bool) -> some View {
        let returnLabel = returnKeyTitle ?? K("Return")
        let keyHeight: CGFloat = 44
        let globeWidth: CGFloat = 52
        let hasExplicitReturnLabel = !(returnKeyTitle?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        let returnWidth: CGFloat = hasExplicitReturnLabel ? 84 : 74
        let isActiveOrProc = isListening || isProcessing

        return VoxtGlassContainer(spacing: 10) {
            HStack(spacing: 8) {
                if showsNextKeyboard {
                    #if os(iOS)
                    if let makeNextKeyboardButton {
                        NativeNextKeyboardKey(
                            accessibilityLabel: K("Next keyboard"),
                            height: keyHeight,
                            makeButton: makeNextKeyboardButton
                        )
                        .frame(width: globeWidth, height: keyHeight)
                    } else {
                        VoxtDockKey(style: .standard, width: globeWidth, height: keyHeight, isCapsule: true, accessibilityLabel: K("Next keyboard"), action: nextKeyboard) {
                            Image(systemName: "globe")
                                .font(.system(size: 17, weight: .medium))
                        }
                    }
                    #else
                    VoxtDockKey(style: .standard, width: globeWidth, height: keyHeight, isCapsule: true, accessibilityLabel: K("Next keyboard"), action: nextKeyboard) {
                        Image(systemName: "globe")
                            .font(.system(size: 17, weight: .medium))
                    }
                    #endif
                } else {
                    Color.clear.frame(width: globeWidth, height: keyHeight).accessibilityHidden(true)
                }

                Spacer(minLength: 4)

                if isListening {
                    VoxtStatusPill(
                        model.choice == .translate ? K("Translate") : K("Transcribe"),
                        useGlass: true,
                        leading: { VoxtRecordingDot() },
                        trailing: { VoxtElapsedTimer(since: model.startedAt) }
                    )
                    .frame(height: 36)
                } else if isProcessing {
                    if model.showSlowPolishSkip && model.canUseRawNow {
                        Button {
                            VoxtHaptics.mediumImpact()
                            model.useRawNow()
                        } label: {
                            Text(K("Use raw text"))
                                .font(.system(size: 13.5, weight: .semibold))
                                .foregroundStyle(theme.colors.onInk.color)
                                .padding(.horizontal, 16)
                                .frame(height: 44)
                                .background(Capsule().fill(theme.colors.ink.color))
                        }
                        .buttonStyle(VoxtTactilePressStyle())
                        .accessibilityIdentifier("keyboard.useRawNow")
                    } else {
                        Text(translating ? K("Translating…") : K("Polishing…"))
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                            .lineLimit(1)
                    }
                } else if model.canUndo {
                    Button {
                        VoxtHaptics.lightImpact()
                        model.undo()
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "arrow.uturn.backward")
                                .font(.system(size: 13.5, weight: .semibold))
                            Text(K("Undo"))
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                        }
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .padding(.horizontal, 16)
                        .frame(height: 44)
                        .background(Capsule().fill(theme.colors.keySurface.color))
                        .overlay(Capsule().strokeBorder(theme.colors.chromeHairline.color, lineWidth: VoxtBorder.hairline))
                    }
                    .buttonStyle(VoxtTactilePressStyle())
                    .accessibilityIdentifier("keyboard.undo")
                } else {
                    Text(model.saved != nil && model.status == .ready ? K("Saved in History") : K("Tap to speak"))
                        .font(.system(size: 12.5, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(1)
                }

                Spacer(minLength: 4)

                VoxtDockKey(
                    style: returnKeyProminent ? .ink : .standard,
                    width: returnWidth,
                    height: keyHeight,
                    isCapsule: true,
                    accessibilityLabel: returnLabel,
                    action: { model.type("\n") }
                ) {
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
                .opacity(isActiveOrProc ? 0.36 : 1.0)
                .allowsHitTesting(!isActiveOrProc)
            }
        }
        .frame(height: keyHeight)
    }

    private var listeningCancelButton: some View {
        VoxtCancelConfirmButton(
            cancelAccessibilityLabel: K("Cancel"),
            confirmTitle: K("Discard?"),
            height: 48
        ) {
            model.cancel()
        }
        .voxtGlassID("kb.cancel", in: stageNamespace)
    }

    private func listeningCapsule(width: CGFloat) -> some View {
        KeyboardListeningCapsule(
            model: model,
            width: width,
            accessibilityLabel: K("Finish")
        ) {
            VoxtHaptics.mediumImpact()
            model.finish()
        }
    }

    private func processingStage(translating: Bool) -> some View {
        let preview = !model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? model.rawSpeech
            : model.liveTranscript
        let softPacing = model.uiLab.transcriptPacing == .soft && !reduceMotion
        return Group {
            if model.uiLab.keyboardRecordingUX != .legacy && !preview.isEmpty {
                VStack(spacing: 6) {
                    ScrollView(.vertical, showsIndicators: false) {
                        VStack(alignment: .leading, spacing: 0) {
                            Spacer(minLength: 0)
                            Text(preview)
                                .font(.system(size: 15, weight: .regular))
                                .foregroundStyle(theme.colors.textPrimary.color.opacity(0.62))
                                .lineSpacing(3)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.top, 10)
                                .padding(.horizontal, 4)
                                .animation(softPacing ? .easeOut(duration: 0.28) : nil, value: preview)
                        }
                        .frame(minHeight: 80)
                    }
                    .frame(height: 80)
                    .mask(
                        LinearGradient(
                            stops: [
                                .init(color: .clear, location: 0.0),
                                .init(color: .black, location: 0.24),
                                .init(color: .black, location: 1.0),
                            ],
                            startPoint: .top,
                            endPoint: .bottom
                        )
                    )
                    .accessibilityIdentifier("keyboard.processing.streamPreview")

                    HStack(spacing: 12) {
                        VoxtIconButton(
                            symbol: "xmark",
                            style: .glass,
                            diameter: 44,
                            accessibilityLabel: K("Cancel")
                        ) {
                            VoxtHaptics.lightImpact()
                            model.cancelProcessing()
                        }
                        .voxtGlassID("kb.cancel", in: stageNamespace)

                        if model.showSlowPolishSkip && model.canUseRawNow {
                            Button {
                                VoxtHaptics.mediumImpact()
                                model.useRawNow()
                            } label: {
                                Text(K("Use raw text"))
                                    .font(.system(size: 13.5, weight: .semibold))
                                    .foregroundStyle(theme.colors.onInk.color)
                                    .padding(.horizontal, 18)
                                    .frame(height: 44)
                                    .background(Capsule().fill(theme.colors.ink.color))
                            }
                            .buttonStyle(VoxtTactilePressStyle())
                            .accessibilityIdentifier("keyboard.useRawNow")
                        } else {
                            processingCapsule(translating: translating, width: 164)
                                .frame(height: 44)
                        }

                        Color.clear
                            .frame(width: 44, height: 44)
                            .accessibilityHidden(true)
                    }
                }
                .padding(.horizontal, VoxtSpacing.sp3)
            } else {
                VStack(spacing: 8) {
                    VoxtGlassContainer(spacing: 16) {
                        ViewThatFits(in: .horizontal) {
                            HStack(spacing: 14) {
                                processingCancelButton
                                processingCapsule(translating: translating, width: 196)
                                Color.clear
                                    .frame(width: 48, height: 48)
                                    .accessibilityHidden(true)
                            }
                            HStack(spacing: 12) {
                                processingCancelButton
                                processingCapsule(translating: translating, width: 184)
                            }
                        }
                    }

                    if model.showSlowPolishSkip && model.canUseRawNow {
                        VoxtKeyPill(K("Use raw text")) {
                            VoxtHaptics.mediumImpact()
                            model.useRawNow()
                        }
                        .accessibilityIdentifier("keyboard.useRawNow")
                    } else if !preview.isEmpty {
                        Text(LiveTranscriptWindow.tailDisplay(preview, maxChars: 160))
                            .font(.system(size: 13, weight: .medium))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .lineLimit(1)
                            .truncationMode(.head)
                            .padding(.horizontal, 12)
                            .frame(minHeight: 26)
                            .accessibilityIdentifier("keyboard.processing.streamPreview")
                    } else {
                        Color.clear
                            .frame(height: 26)
                    }
                }
                .padding(.horizontal, VoxtSpacing.sp4)
            }
        }
    }

    private var processingCancelButton: some View {
        VoxtIconButton(
            symbol: "xmark",
            style: .glass,
            diameter: 48,
            accessibilityLabel: K("Cancel")
        ) {
            VoxtHaptics.lightImpact()
            model.cancelProcessing()
        }
        .voxtGlassID("kb.cancel", in: stageNamespace)
    }

    private func processingCapsule(translating: Bool, width: CGFloat) -> some View {
        let isPolishing = !translating && !model.rawSpeech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
        let label = !model.waitingMessage.isEmpty
            ? model.waitingMessage
            : (translating ? K("Translating…") : (isPolishing ? K("Polishing…") : K("Transcribing…")))
        return VoxtVoiceCaptureCapsule(
            mode: .processing(label: label),
            width: width,
            height: 54,
            accessibilityLabel: label
        ) {}
        .allowsHitTesting(false)
    }

    private var offStage: some View {
        // Serene, unified monochrome orb: tapping wakes Voxt once and automatically
        // starts recording the instant the user returns to their app.
        Button {
            VoxtHaptics.mediumImpact()
            model.activateApp()
        } label: {
            VStack(spacing: 10) {
                ZStack {
                    Circle()
                        .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.standard)
                        .frame(width: 90, height: 90)
                        .opacity(0.65)

                    Image(systemName: "mic.fill")
                        .font(.system(size: 25, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .frame(width: 78, height: 78)
                        .background(Circle().fill(theme.isDark ? Color(white: 0.14, opacity: 0.94) : Color.white.opacity(0.96)))
                        .overlay(Circle().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline))
                        .shadow(color: .black.opacity(theme.isDark ? 0.30 : 0.08), radius: 10, y: 4)
                }
                .frame(width: 106, height: 106)

                if let compileModel = model.compileNeededModel {
                    VoxtKeyPill(String(format: K("Compile %@ in Voxt"), compileModel), symbol: "cpu") {
                        VoxtHaptics.lightImpact()
                        model.openLocalModelsToCompile()
                    }
                } else {
                    Text(offStageCaption)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .multilineTextAlignment(.center)
                        .lineLimit(2)
                        .minimumScaleFactor(0.85)
                        .frame(minHeight: 26)
                        .padding(.horizontal, VoxtSpacing.sp5)
                }
            }
            .frame(maxWidth: .infinity)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(K("Open Voxt"))
    }

    private var offStageCaption: String {
        if model.closedByIdleTimeout {
            return model.idleTimeoutMinutes == 0
                ? K("Mic closes after each take. Tap to open Voxt")
                : String(format: K("Mic closes after %d min idle. Tap to open Voxt"), model.idleTimeoutMinutes)
        }
        if model.inKeyboardMicPausedForLocalSpeech {
            return K("On-device speech runs in Voxt. Tap to open")
        }
        return K("Tap to open Voxt to start voice")
    }

    private var fullAccessStage: some View {
        VStack(spacing: VoxtSpacing.sp2) {
            Image(systemName: "lock.fill")
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(theme.colors.textPrimary.color)
                .frame(width: 44, height: 44)
                .voxtGlass(.regular, in: Circle())

            Text(K("Allow Full Access"))
                .font(.system(size: 15, weight: .semibold))
                .foregroundStyle(theme.colors.textPrimary.color)

            Text(K("Settings → General → Keyboard → Keyboards → Voxt"))
                .font(.system(size: 12.5))
                .foregroundStyle(theme.colors.textSecondary.color)
                .multilineTextAlignment(.center)
                .lineLimit(2)
                .padding(.horizontal, VoxtSpacing.sp6)
        }
    }

    private func endOrbTouch() {
        guard touching else { return }
        touching = false
        if model.isRecording {
            VoxtHaptics.lightImpact()
        }
        model.release()
    }

    // MARK: - Slide selection

    static func choice(for translation: CGSize) -> DictationFeature {
        choice(for: translation, startingFrom: .transcribe)
    }

    static func choice(for translation: CGSize, startingFrom base: DictationFeature) -> DictationFeature {
        if translation.width > sideDistance { return .translate }
        if translation.width < -sideDistance { return .transcribe }
        return base
    }

    // MARK: - Spacious Corner Utility Dock (Globe Bottom-Left, Labeled Return/Send Bottom-Right; Open Voxt Top-Left, Delete Top-Right)

    private var dock: some View {
        let returnLabel = returnKeyTitle ?? K("Return")
        let keyHeight: CGFloat = 44
        let globeWidth: CGFloat = 54
        let hasExplicitReturnLabel = !(returnKeyTitle?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        let returnWidth: CGFloat = hasExplicitReturnLabel ? 92 : 74
        return VoxtGlassContainer(spacing: 12) {
            HStack(spacing: 12) {
                if showsNextKeyboard {
                    #if os(iOS)
                    if let makeNextKeyboardButton {
                        NativeNextKeyboardKey(
                            accessibilityLabel: K("Next keyboard"),
                            height: keyHeight,
                            makeButton: makeNextKeyboardButton
                        )
                        .frame(width: globeWidth, height: keyHeight)
                    } else {
                        VoxtDockKey(style: .standard, width: globeWidth, height: keyHeight, isCapsule: true, accessibilityLabel: K("Next keyboard"), action: nextKeyboard) {
                            Image(systemName: "globe")
                                .font(.system(size: 17, weight: .medium))
                        }
                    }
                    #else
                    VoxtDockKey(style: .standard, width: globeWidth, height: keyHeight, isCapsule: true, accessibilityLabel: K("Next keyboard"), action: nextKeyboard) {
                        Image(systemName: "globe")
                            .font(.system(size: 17, weight: .medium))
                    }
                    #endif
                } else if model.stage == nil, model.status == .ready, model.availableUpdateBuild != nil {
                    Button {
                        VoxtHaptics.lightImpact()
                        model.openUpdateInMainApp()
                    } label: {
                        HStack(spacing: 5) {
                            Image(systemName: "arrow.up.circle")
                                .font(.system(size: 13, weight: .semibold))
                            Text(K("Update"))
                                .font(.system(size: 13, weight: .medium))
                                .lineLimit(1)
                                .fixedSize()
                        }
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .padding(.horizontal, 12)
                        .frame(height: 36)
                        .background(
                            Capsule().fill(theme.isDark ? Color(white: 0.16, opacity: 0.92) : Color.white.opacity(0.94))
                        )
                        .overlay(
                            Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                        )
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(K("Update"))
                    .accessibilityIdentifier("keyboard.updateHint")
                    .transition(.opacity)
                }

                Spacer(minLength: 16)

                VoxtDockKey(
                    style: returnKeyProminent ? .ink : .standard,
                    width: returnWidth,
                    height: keyHeight,
                    isCapsule: true,
                    accessibilityLabel: returnLabel,
                    action: { model.type("\n") }
                ) {
                    if let title = returnKeyTitle, !title.isEmpty {
                        HStack(spacing: 5) {
                            Text(title)
                                .font(.system(size: 14, weight: .semibold))
                                .lineLimit(1)
                                .fixedSize()
                            Image(systemName: returnKeyProminent ? "arrow.up" : "return")
                                .font(.system(size: 13.5, weight: .bold))
                        }
                    } else {
                        Image(systemName: "return")
                            .font(.system(size: 17, weight: .medium))
                    }
                }
            }
        }
        .frame(height: keyHeight)
    }

    static func localized(_ key: String, language: String) -> String {
        AppLocalization.string(key, in: Bundle.module, language: language)
    }

    private func K(_ key: String) -> String {
        Self.localized(key, language: model.language)
    }

    private func withSavedNotice(_ alert: String) -> String {
        if case .failed = model.status, model.saved != nil {
            return alert + " " + K("Your recording is saved.")
        }
        return alert
    }
}

/// Observes only structural (non-audio-level) `KeyboardModel` properties so high-frequency
/// 30–60 Hz level ticks never trigger full `KeyboardView` body, `topBar`, `ViewThatFits`, or `dock` re-renders.
@MainActor
final class KeyboardModelStructureObserver: ObservableObject {
    enum CoarseStatus: Equatable {
        case needsFullAccess
        case off
        case ready
        case recording
        case processing(translating: Bool)
        case failed(String)

        init(_ status: KeyboardModel.Status) {
            switch status {
            case .needsFullAccess: self = .needsFullAccess
            case .off: self = .off
            case .ready: self = .ready
            case .recording: self = .recording
            case .processing(let translating): self = .processing(translating: translating)
            case .failed(let message): self = .failed(message)
            }
        }
    }

    private var boundID: ObjectIdentifier?
    private var cancellables: Set<AnyCancellable> = []

    init(model: KeyboardModel) {
        bind(model)
    }

    func bind(_ model: KeyboardModel) {
        let id = ObjectIdentifier(model)
        guard boundID != id else { return }
        boundID = id
        cancellables.removeAll()

        let notify: () -> Void = { [weak self] in
            self?.objectWillChange.send()
        }

        model.$status
            .map(CoarseStatus.init)
            .removeDuplicates()
            .dropFirst()
            .sink { _ in notify() }
            .store(in: &cancellables)

        let structural: [AnyPublisher<Void, Never>] = [
            model.$canUndo.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$note.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$recoveryText.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$saved.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$stage.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$choice.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$preferredChoice.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$language.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$startedAt.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$liveTranscript.map { !$0.isEmpty }.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$asrStreamsPartials.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$rawSpeech.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$activeInputDevice.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$isConnectingMic.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$availableUpdateBuild.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$noisyEnvironmentNudge.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$isHoldToTalkActive.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$dictionarySuggestion.dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$learnedDictionaryTerm.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$waitingMessage.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$showPausedWhileClosedPill.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$compileNeededModel.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$idleTimeoutMinutes.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$closedByIdleTimeout.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$inKeyboardMicPausedForLocalSpeech.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$uiLab.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$showSlowPolishSkip.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$failedPolishRawText.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            model.$isRepolishing.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
        ]

        Publishers.MergeMany(structural)
            .sink { _ in notify() }
            .store(in: &cancellables)
    }
}

/// Leaf view subscribing exclusively to live recording levels so `KeyboardView` and `ViewThatFits`
/// stay untouched during 30–60 Hz audio meter updates.
private struct KeyboardListeningCapsule: View {
    let model: KeyboardModel
    let width: CGFloat
    let accessibilityLabel: String
    let onFinish: () -> Void

    @State private var level: Float

    init(
        model: KeyboardModel,
        width: CGFloat,
        accessibilityLabel: String,
        onFinish: @escaping () -> Void
    ) {
        self.model = model
        self.width = width
        self.accessibilityLabel = accessibilityLabel
        self.onFinish = onFinish
        if case .recording(let current) = model.status {
            _level = State(initialValue: current)
        } else {
            _level = State(initialValue: 0)
        }
    }

    var body: some View {
        VoxtVoiceCaptureCapsule(
            mode: .recording(levels: [], level: level),
            width: width,
            height: 54,
            accessibilityLabel: accessibilityLabel,
            observeScenePhase: false,
            action: onFinish
        )
        .onReceive(model.$status) { status in
            if case .recording(let next) = status {
                level = next
            } else if level != 0 {
                level = 0
            }
        }
    }
}

/// Compact 44 pt bottom-center live finish bar used when the hero mic orb minimizes
/// to make room for the borderless live transcript canvas (Plan A) or soft ribbon (Plan B).
private struct KeyboardSlimFinishCapsule: View {
    let model: KeyboardModel
    let doneTitle: String
    let accessibilityLabel: String
    let onFinish: () -> Void

    @Environment(\.voxtTheme) private var theme
    @State private var level: Float = 0

    var body: some View {
        let capsuleFill: Color = {
            if theme.isDark {
                return theme.foundationV2
                    ? Color(.sRGB, red: 46.0 / 255.0, green: 46.0 / 255.0, blue: 50.0 / 255.0, opacity: 1.0)
                    : Color(white: 0.16)
            }
            return Color(white: 0.09)
        }()
        let borderOpacity = theme.isDark ? (theme.foundationV2 ? 0.18 : 0.14) : 0.10

        Button(action: onFinish) {
            HStack(spacing: 8) {
                VoxtSiriWave(
                    level: level,
                    foregroundColor: .white,
                    useAdditiveBlending: true,
                    isActive: true,
                    observeScenePhase: false
                )
                .frame(width: 56, height: 20)
                .clipShape(Capsule())

                Text(doneTitle)
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(Color.white)
                    .lineLimit(1)
            }
            .padding(.horizontal, 16)
            .frame(minWidth: 132, minHeight: 44, maxHeight: 44)
            .background(Capsule().fill(capsuleFill))
            .overlay(
                Capsule().strokeBorder(Color.white.opacity(borderOpacity), lineWidth: 0.75)
            )
            .shadow(color: Color.black.opacity(theme.isDark ? 0.24 : 0.12), radius: 4, y: 1.5)
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(accessibilityLabel)
        .accessibilityIdentifier("keyboard.slimFinish")
        .onReceive(model.$status) { status in
            if case .recording(let next) = status {
                level = next
            } else if level != 0 {
                level = 0
            }
        }
    }
}

/// Leaf halo ring isolating live audio level scaling during hold-to-talk choosing mode.
private struct KeyboardHeroOrbHalo: View {
    let model: KeyboardModel
    let activeChoosing: Bool
    let inviteBreath: Bool
    let reduceMotion: Bool

    @Environment(\.voxtTheme) private var theme
    @State private var level: Float = 0

    var body: some View {
        Circle()
            .strokeBorder(theme.colors.orbHalo.color, lineWidth: VoxtBorder.standard)
            .frame(width: 96, height: 96)
            .scaleEffect(activeChoosing ? 1.14 + CGFloat(level) * 0.24 : 1.0)
            .opacity(activeChoosing ? 0.9 : 0.72)
            .animation(
                activeChoosing
                    ? VoxtMotion.resolved(VoxtMotion.level, reduceMotion: reduceMotion)
                    : nil,
                value: activeChoosing ? Double(level) : 0.0
            )
            .onReceive(model.$status) { status in
                guard activeChoosing else { return }
                if case .recording(let next) = status {
                    level = next
                } else if level != 0 {
                    level = 0
                }
            }
    }
}

/// Obsidian 78×78 pt circle housing Voxt's signature 3-layer flowing silver-white `VoxtSiriWave`.
/// Leaf view isolating 30–60 Hz audio meter ticks from parent layout.
private struct KeyboardWaveOrbButton: View {
    let model: KeyboardModel
    let reduceMotion: Bool
    let accessibilityLabel: String
    let onFinish: () -> Void

    @Environment(\.voxtTheme) private var theme
    @State private var level: Float = 0

    var body: some View {
        let obsidianFill: Color = theme.isDark
            ? Color(.sRGB, red: 46.0 / 255.0, green: 46.0 / 255.0, blue: 50.0 / 255.0, opacity: 1.0)
            : Color(white: 0.09)
        let rimOpacity = theme.isDark ? 0.20 : 0.12

        Button(action: onFinish) {
            ZStack {
                Circle()
                    .strokeBorder(theme.colors.orbHalo.color, lineWidth: VoxtBorder.standard)
                    .frame(width: 78, height: 78)
                    .scaleEffect(reduceMotion ? 1.08 : 1.09 + CGFloat(min(max(level, 0), 1)) * 0.07)
                    .opacity(0.82)
                    .animation(VoxtMotion.resolved(VoxtMotion.level, reduceMotion: reduceMotion), value: level)

                ZStack {
                    Circle().fill(obsidianFill)
                    VoxtSiriWave(
                        level: level,
                        foregroundColor: .white,
                        useAdditiveBlending: true,
                        isActive: true,
                        observeScenePhase: false
                    )
                    .frame(width: 72, height: 44)
                    .clipShape(Circle())
                }
                .frame(width: 78, height: 78)
                .clipShape(Circle())
                .overlay(Circle().strokeBorder(Color.white.opacity(rimOpacity), lineWidth: 0.75))
                .shadow(color: Color.black.opacity(theme.isDark ? 0.36 : 0.16), radius: 8, y: 3)
            }
            .frame(width: 78, height: 78)
            .contentShape(Circle())
        }
        .buttonStyle(VoxtTactilePressStyle())
        .accessibilityLabel(accessibilityLabel)
        .accessibilityIdentifier("keyboard.waveOrb")
        .onReceive(model.$status) { status in
            if case .recording(let next) = status {
                level = next
            } else if level != 0 {
                level = 0
            }
        }
    }
}

/// Symmetric in-place 180×56 pt obsidian capsule carrying the wide 3-layer `VoxtSiriWave` (`ΔY = 0 pt`).
private struct KeyboardWaveCapsuleButton: View {
    let model: KeyboardModel
    let accessibilityLabel: String
    let onFinish: () -> Void

    @State private var level: Float = 0

    var body: some View {
        VoxtVoiceCaptureCapsule(
            mode: .recording(levels: [], level: level),
            width: 180,
            height: 56,
            accessibilityLabel: accessibilityLabel,
            observeScenePhase: false,
            action: onFinish
        )
        .accessibilityIdentifier("keyboard.waveCapsule")
        .onReceive(model.$status) { status in
            if case .recording(let next) = status {
                level = next
            } else if level != 0 {
                level = 0
            }
        }
    }
}

private struct TranscriptContentHeightKey: PreferenceKey {
    static var defaultValue: CGFloat = 0
    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// Zero-latency soft-settling text: settled prefix stays 100% solid, newly arrived tail
/// appears on frame 0 and ink-settles 0.40 -> 1.0 over 140 ms.
private struct SettlingTranscriptText: View, Animatable {
    let settled: String
    let fresh: String
    let inkColor: Color
    var settleProgress: Double

    var animatableData: Double {
        get { settleProgress }
        set { settleProgress = newValue }
    }

    var body: some View {
        var result = AttributedString()
        if !settled.isEmpty {
            var head = AttributedString(settled)
            head.foregroundColor = inkColor
            result.append(head)
        }
        if !fresh.isEmpty {
            var tail = AttributedString(fresh)
            let alpha = 0.40 + 0.60 * min(max(settleProgress, 0), 1)
            tail.foregroundColor = inkColor.opacity(alpha)
            result.append(tail)
        }
        return Text(result)
            .font(.system(size: 15, weight: .regular))
            .lineSpacing(4)
            .multilineTextAlignment(.leading)
            .frame(maxWidth: .infinity, alignment: .leading)
    }
}

/// Leaf view subscribing directly to `model.$liveTranscript` so streaming tokens never
/// invalidate the surrounding keyboard controls. Uses top-leading alignment and overflow-only top fade.
private struct KeyboardLiveTranscriptView: View {
    let model: KeyboardModel
    let staticText: String?
    let dimmed: Bool
    let whisperText: String?
    let reduceMotion: Bool

    @Environment(\.voxtTheme) private var theme
    @State private var text: String
    @State private var settledText: String = ""
    @State private var freshText: String = ""
    @State private var settleProgress: Double = 1.0
    @State private var contentHeight: CGFloat = 0

    init(
        model: KeyboardModel,
        staticText: String?,
        dimmed: Bool,
        whisperText: String?,
        reduceMotion: Bool
    ) {
        self.model = model
        self.staticText = staticText
        self.dimmed = dimmed
        self.whisperText = whisperText
        self.reduceMotion = reduceMotion
        let initial = LiveTranscriptWindow.tailDisplay(staticText ?? model.liveTranscript, maxChars: 420)
        _text = State(initialValue: initial)
        _settledText = State(initialValue: initial)
    }

    @ViewBuilder
    var body: some View {
        let ink = theme.colors.textPrimary.color.opacity(dimmed ? 0.55 : 1.0)
        let isOverflowing = contentHeight > 63
        let maskStops: [Gradient.Stop] = isOverflowing
            ? [
                .init(color: .clear, location: 0.0),
                .init(color: .black, location: 0.22),
                .init(color: .black, location: 1.0),
            ]
            : [
                .init(color: .black, location: 0.0),
                .init(color: .black, location: 1.0),
            ]

        Group {
            if text.isEmpty {
                Text(whisperText ?? "")
                    .font(.system(size: 14, weight: .regular))
                    .foregroundStyle(theme.colors.textMuted.color)
                    .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            } else {
                ScrollView(.vertical, showsIndicators: false) {
                    SettlingTranscriptText(
                        settled: settledText,
                        fresh: freshText,
                        inkColor: ink,
                        settleProgress: settleProgress
                    )
                    .background(
                        GeometryReader { geo in
                            Color.clear.preference(key: TranscriptContentHeightKey.self, value: geo.size.height)
                        }
                    )
                }
                .defaultScrollAnchor(.bottom)
                .onPreferenceChange(TranscriptContentHeightKey.self) { next in
                    if abs(contentHeight - next) > 0.5 {
                        contentHeight = next
                    }
                }
                .mask(
                    LinearGradient(
                        stops: maskStops,
                        startPoint: .top,
                        endPoint: .bottom
                    )
                )
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .onReceive(model.$liveTranscript) { next in
            guard staticText == nil else { return }
            let bounded = LiveTranscriptWindow.tailDisplay(next, maxChars: 420)
            guard bounded != text else { return }
            let common = String(zip(text, bounded).prefix { $0 == $1 }.map(\.0))
            let tail = String(bounded.dropFirst(common.count))
            text = bounded
            if reduceMotion || tail.isEmpty {
                settledText = bounded
                freshText = ""
                settleProgress = 1.0
            } else {
                settledText = common
                freshText = tail
                settleProgress = 0.0
                withAnimation(.easeOut(duration: 0.14)) {
                    settleProgress = 1.0
                }
            }
        }
    }
}

#if os(iOS)
/// Hosts a real `UIButton` wired to `UIInputViewController.handleInputModeList(from:with:)`
/// so long-pressing the globe key opens the native iOS keyboard switcher.
private struct NativeNextKeyboardKey: UIViewRepresentable {
    let accessibilityLabel: String
    let height: CGFloat
    let makeButton: () -> UIButton
    @Environment(\.voxtTheme) private var theme

    func makeUIView(context: Context) -> UIView {
        let container = UIView()
        container.backgroundColor = .clear
        let button = makeButton()
        button.translatesAutoresizingMaskIntoConstraints = false
        button.accessibilityLabel = accessibilityLabel
        container.addSubview(button)
        NSLayoutConstraint.activate([
            button.leadingAnchor.constraint(equalTo: container.leadingAnchor),
            button.trailingAnchor.constraint(equalTo: container.trailingAnchor),
            button.topAnchor.constraint(equalTo: container.topAnchor),
            button.bottomAnchor.constraint(equalTo: container.bottomAnchor),
        ])
        applyStyle(to: button)
        return container
    }

    func updateUIView(_ uiView: UIView, context: Context) {
        if let button = uiView.subviews.first as? UIButton {
            button.accessibilityLabel = accessibilityLabel
            applyStyle(to: button)
        }
    }

    private func applyStyle(to button: UIButton) {
        let config = UIImage.SymbolConfiguration(pointSize: 17, weight: .medium)
        button.setImage(UIImage(systemName: "globe", withConfiguration: config), for: .normal)
        button.tintColor = UIColor(theme.colors.textPrimary.color)
        button.backgroundColor = UIColor(theme.colors.keySurface.color)
        button.layer.cornerRadius = height / 2
        button.layer.cornerCurve = .continuous
        button.layer.borderWidth = VoxtBorder.hairline
        button.layer.borderColor = UIColor(theme.colors.chromeHairline.color).cgColor
    }
}
#endif
