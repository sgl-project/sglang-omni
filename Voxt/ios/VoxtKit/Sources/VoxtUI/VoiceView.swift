import Combine
import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// The Voice screen: minimalist monochrome canvas with one primary record button,
/// a single compact latest-note row linking to History, and secondary Translate /
/// Paste & rewrite actions tucked into the top-right `•••` menu.
struct VoiceView: View {
    @ObservedObject var model: AppModel
    let session: VoiceSession
    var onOpenHistory: () -> Void
    var onOpenSettings: () -> Void

    @StateObject private var sessionObserver: VoiceSessionStructureObserver
    @FocusState private var editing: Bool
    @State private var showTargetLanguagePicker = false
    @Namespace private var stageNamespace
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(
        model: AppModel,
        session: VoiceSession,
        onOpenHistory: @escaping () -> Void = {},
        onOpenSettings: @escaping () -> Void = {}
    ) {
        self.model = model
        self.session = session
        self.onOpenHistory = onOpenHistory
        self.onOpenSettings = onOpenSettings
        _sessionObserver = StateObject(wrappedValue: VoiceSessionStructureObserver(session: session))
    }

    var body: some View {
        ZStack(alignment: .bottom) {
            ScrollView {
                VStack(spacing: VoxtSpacing.sp4) {
                    if session.feature != .transcribe {
                        composerSection
                    }

                    if session.feature == .rewrite && !session.turns.isEmpty {
                        turnsStrip
                    }

                    if (session.state == .recording || session.state == .paused) && !session.liveTranscript.isEmpty {
                        liveTranscriptCard(session.liveTranscript)
                    }

                    ResultCard(
                        session: session,
                        onEditResult: { edited, previous in
                            model.applyEditedSessionResult(edited, previous: previous)
                            return model.evaluateEditedTranscript(original: previous, edited: edited)
                        },
                        onLearnSuggestion: { suggestion in
                            model.learnDictionarySuggestion(suggestion)
                        },
                        onHandoff: { targetFeature in
                            let output = session.result
                            session.feature = targetFeature
                            model.settings.lastFeature = targetFeature
                            session.clearConversation()
                            session.source = output
                        }
                    )

                    if case .failed(let problem) = session.state {
                        VoxtNotice(tone: .error, message: problem.message, messageIdentifier: "voice.status")
                    }

                    if shouldShowLatestCard {
                        minimalIdleCanvas
                        if let latest = model.recentHistory.first {
                            latestNoteRow(latest)
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
                .padding(.bottom, 168)
                .voxtReadableColumn()
            }
            .scrollDismissesKeyboard(.interactively)

            floatingVoiceStage
                .voxtReadableColumn()
        }
        .background(
            (theme.isDark ? theme.colors.groupedCanvas.color : Color(red: 0.961, green: 0.961, blue: 0.969))
                .ignoresSafeArea()
        )
        .navigationTitle("Voxt")
        .inlineTitle()
        .toolbar {
            if session.isBusy {
                Button(L("Cancel"), role: .cancel) { session.cancel() }
            } else if session.feature != .transcribe || !session.result.isEmpty {
                Button(L("Clear")) {
                    resetToTranscribe()
                }
                .accessibilityIdentifier("voice.clear")
            } else {
                moreToolbarMenu
            }
        }
        .sheet(isPresented: $showTargetLanguagePicker) {
            NavigationStack {
                LanguagePickerList(
                    model: model,
                    title: L("Translate to"),
                    code: $model.settings.translate.targetLanguage,
                    automatic: false,
                    showDoneButton: true
                )
            }
            .presentationDetents([.medium, .large])
            .presentationDragIndicator(.visible)
        }
        .onChange(of: ObjectIdentifier(session)) { _, _ in
            sessionObserver.bind(session)
        }
        .onChange(of: model.activeRecordingFocusNonce) { _, _ in
            showTargetLanguagePicker = false
            editing = false
        }
    }

    private var shouldShowLatestCard: Bool {
        session.feature == .transcribe && session.state == .idle && session.result.isEmpty
    }

    private func resetToTranscribe() {
        session.feature = .transcribe
        model.settings.lastFeature = .transcribe
        session.clearConversation()
    }

    private func openTranslateMode() {
        session.feature = .translate
        model.settings.lastFeature = .translate
        session.clearConversation()
    }

    private func openPasteRewriteMode() {
        session.feature = .rewrite
        model.settings.lastFeature = .rewrite
        session.clearConversation()
        if let clip = Clipboard.text?.trimmingCharacters(in: .whitespacesAndNewlines), !clip.isEmpty {
            session.source = clip
        }
    }

    private var moreToolbarMenu: some View {
        Menu {
            Button(action: openTranslateMode) {
                Label(L("Translate"), systemImage: "globe")
            }
            .accessibilityIdentifier("voice.feature.translate")
            Button(action: openPasteRewriteMode) {
                Label(L("Paste & rewrite"), systemImage: "wand.and.stars")
            }
            .accessibilityIdentifier("voice.feature.rewrite")
            if model.shouldShowUpdateBanner {
                Divider()
                Button {
                    model.showAppUpdateSheet = true
                } label: {
                    Label(L("Check for updates"), systemImage: "arrow.down.circle")
                }
            }
        } label: {
            Image(systemName: "ellipsis.circle")
                .font(.system(size: 17, weight: .regular))
                .foregroundStyle(theme.colors.textSecondary.color)
        }
        .accessibilityLabel(L("More"))
        .accessibilityIdentifier("voice.more")
    }

    // MARK: - Live Streaming Transcript Preview

    private func liveTranscriptCard(_ text: String) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                VoxtRecordingDot()
                Text(L("Live preview"))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.colors.textMuted.color)
                Spacer()
            }
            Text(LiveTranscriptWindow.tailDisplay(text, maxChars: 280))
                .font(.system(size: 15.5, weight: .regular))
                .lineSpacing(3)
                .foregroundStyle(theme.colors.textPrimary.color)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
        .accessibilityIdentifier("voice.liveTranscript")
    }

    // MARK: - Minimal Breathable Idle Canvas (Option 2)

    private var minimalIdleCanvas: some View {
        VStack(spacing: 14) {
            ZStack {
                Circle()
                    .fill(theme.colors.elevatedCard.color)
                    .frame(width: 68, height: 68)
                    .overlay(
                        Circle()
                            .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                    )
                Image(systemName: "waveform")
                    .font(.system(size: 24, weight: .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            VStack(spacing: 6) {
                Text(L("Ready whenever you are"))
                    .font(.system(size: 16, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                Text(L("Short notes or meetings, cleaned up automatically"))
                    .font(.system(size: 13.5, weight: .regular))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .multilineTextAlignment(.center)
            }
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 96)
        .padding(.bottom, 48)
    }

    /// Single compact hairline pill linking to the most recent recording.
    private func latestNoteRow(_ item: HistoryEntry) -> some View {
        NavigationLink {
            HistoryDetail(model: model, entry: item)
        } label: {
            HStack(spacing: 10) {
                Text(L("Latest"))
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textMuted.color)

                Text(item.title.isEmpty ? item.result : item.title)
                    .font(.system(size: 13.5, weight: .regular))
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(1)
                    .truncationMode(.tail)
                    .frame(maxWidth: .infinity, alignment: .leading)

                Image(systemName: "chevron.right")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(theme.colors.textMuted.color)
            }
            .padding(.horizontal, 14)
            .frame(minHeight: 44)
            .background(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(theme.colors.elevatedCard.color)
            )
            .overlay(
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
            )
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("voice.latestRow")
    }

    // MARK: - Translate / Rewrite Composer

    private var composerSection: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            if session.feature == .translate {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    if !model.languages.isEmpty {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Text(L("Translate to"))
                                .voxtText(.footnote)
                                .foregroundStyle(theme.colors.textSecondary.color)

                            Spacer(minLength: 0)

                            Button {
                                editing = false
                                VoxtHaptics.selection()
                                showTargetLanguagePicker = true
                            } label: {
                                VoxtActionChip(
                                    model.languageName(model.settings.translate.targetLanguage),
                                    trailingSymbol: "chevron.down",
                                    style: .outlined
                                )
                            }
                            .buttonStyle(.plain)
                            .disabled(session.isBusy)
                            .accessibilityIdentifier("voice.translate.targetLanguage")
                        }
                    }

                    Text(L("Speak or type below to translate."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .multilineTextAlignment(.leading)
                        .fixedSize(horizontal: false, vertical: true)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                Text(session.turns.isEmpty
                     ? L("Paste a text and say what to do with it, or just say what to write.")
                     : L("Say what to change in the answer."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            if session.feature == .translate || session.turns.isEmpty {
                VoxtTextArea(
                    text: Binding(
                        get: { session.source },
                        set: { session.source = $0 }
                    ),
                    placeholder: session.feature == .translate ? L("Text to translate (optional)") : L("Text to rewrite (optional)"),
                    isFocused: editing
                )
                .disabled(session.isBusy)
                .focused($editing)
                .accessibilityIdentifier("voice.source")
            }

            ViewThatFits(in: .horizontal) {
                HStack(spacing: VoxtSpacing.sp2) {
                    composerPrimaryActions
                    Spacer(minLength: 0)
                    composerSecondaryActions
                }
                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    HStack(spacing: VoxtSpacing.sp2) {
                        composerPrimaryActions
                        Spacer(minLength: 0)
                    }
                    if session.feature == .rewrite && !session.turns.isEmpty {
                        composerSecondaryActions
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var composerPrimaryActions: some View {
        if session.feature == .translate || session.turns.isEmpty {
            Button(L("Paste")) {
                session.source = Clipboard.text ?? session.source
            }
            .buttonStyle(.voxt(.subtle, size: .compact))
            .disabled(session.isBusy)
        }
        if !session.source.isEmpty && (session.feature == .translate || session.turns.isEmpty) {
            Button(L("Clear")) {
                session.source = ""
            }
            .buttonStyle(.voxt(.ghost, size: .compact))
            .disabled(session.isBusy)
        }
        if session.feature == .translate {
            Button(L("Translate text")) {
                editing = false
                session.translateTyped()
            }
            .buttonStyle(.voxt(session.source.isEmpty ? .secondary : .primary, size: .compact))
            .disabled(session.isBusy || session.source.isEmpty)
            .accessibilityIdentifier("voice.translate")
        }
    }

    @ViewBuilder
    private var composerSecondaryActions: some View {
        if session.feature == .rewrite && !session.turns.isEmpty {
            Button(L("New conversation")) {
                session.clearConversation()
            }
            .buttonStyle(.voxt(.subtle, size: .compact))
            .disabled(session.isBusy)
        }
    }

    private var turnsStrip: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: VoxtSpacing.sp2) {
                ForEach(Array(session.turns.enumerated()), id: \.offset) { index, turn in
                    VoxtBadge("\(index + 1). \(turn.instruction)")
                        .lineLimit(1)
                }
            }
        }
    }

    // MARK: - Bottom Liquid Glass Thumb Zone (Mode Glass Capsule + Pill Voice Button)

    @ViewBuilder
    private var floatingVoiceStage: some View {
        Group {
            if editing && !session.isBusy {
                VoxtGlassContainer(spacing: 12) {
                    HStack(spacing: VoxtSpacing.sp3) {
                        Button(L("Done")) {
                            editing = false
                        }
                        .buttonStyle(.voxt(.glass, size: .compact))

                        Spacer(minLength: VoxtSpacing.sp2)

                        VoxtMicOrb(
                            state: .idle,
                            style: .compact,
                            accessibilityLabel: L("Start recording")
                        ) {
                            editing = false
                            Task { await session.start() }
                        }
                        .accessibilityIdentifier("voice.record")
                    }
                }
                .padding(.horizontal, VoxtSpacing.gutter)
                .padding(.vertical, VoxtSpacing.sp2)
            } else {
                VStack(spacing: 11) {
                    activeStatusPill

                    VoxtGlassContainer(spacing: 12) {
                        switch session.state {
                        case .recording:
                            ViewThatFits(in: .horizontal) {
                                HStack(spacing: VoxtSpacing.sp3) {
                                    recordingCancelButton
                                    recordingCapsule(width: 204)
                                    recordingPauseButton
                                }
                                HStack(spacing: VoxtSpacing.sp2) {
                                    recordingCancelButton
                                    recordingCapsule(width: 176)
                                    recordingPauseButton
                                }
                            }

                        case .paused:
                            HStack(spacing: VoxtSpacing.sp3) {
                                recordingCancelButton
                                pausedResumeCapsule
                                pausedStopButton
                            }

                        case .starting, .recognizing, .composing:
                            ViewThatFits(in: .horizontal) {
                                HStack(spacing: VoxtSpacing.sp3) {
                                    processingCancelButton
                                    processingCapsule(width: 204)
                                    Color.clear.frame(width: 44, height: 44)
                                }
                                HStack(spacing: VoxtSpacing.sp2) {
                                    processingCancelButton
                                    processingCapsule(width: 184)
                                }
                            }

                        case .idle, .done, .failed:
                            Button {
                                editing = false
                                VoxtHaptics.mediumImpact()
                                Task { await session.start() }
                            } label: {
                                HStack(spacing: 8) {
                                    Image(systemName: "mic.fill")
                                        .font(.system(size: 16, weight: .semibold))
                                    Text(idleMicLabel)
                                        .font(.system(size: 15.5, weight: .semibold))
                                }
                                .foregroundStyle(theme.colors.onInk.color)
                                .padding(.horizontal, 32)
                                .frame(minWidth: 208, minHeight: 52)
                                .background(Capsule().fill(theme.colors.ink.color))
                                .shadow(
                                    color: .black.opacity(theme.isDark ? 0.36 : 0.14),
                                    radius: 12,
                                    y: 5
                                )
                            }
                            .buttonStyle(.plain)
                            .accessibilityLabel(L("Start recording"))
                            .accessibilityIdentifier("voice.record")
                        }
                    }
                    .animation(VoxtMotion.resolved(VoxtMotion.stage, reduceMotion: reduceMotion), value: session.state)
                }
                .frame(maxWidth: .infinity)
                .padding(.horizontal, 16)
                .padding(.top, 4)
                .padding(.bottom, 12)
            }
        }
    }

    private var idleMicLabel: String {
        switch session.feature {
        case .transcribe: return L("Start recording")
        case .translate: return L("Speak to translate")
        case .rewrite: return L("Speak instruction")
        }
    }

    @ViewBuilder
    private var activeStatusPill: some View {
        switch session.state {
        case .recording:
            VStack(spacing: 6) {
                VoxtStatusPill(
                    L("Listening… tap to stop"),
                    textIdentifier: "voice.status",
                    useGlass: true,
                    leading: { VoxtRecordingDot() },
                    trailing: { VoxtElapsedTimer(since: session.startedAt) }
                )
                if let rawDevice = session.activeInputDevice {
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
                        .padding(.horizontal, 10)
                        .frame(height: 24)
                        .background(
                            Capsule().fill(theme.isDark ? Color(white: 0.14, opacity: 0.85) : Color.white.opacity(0.85))
                        )
                        .overlay(
                            Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                        )
                        .accessibilityIdentifier("voice.micBadge")
                    }
                }
            }
        case .paused:
            VoxtStatusPill(
                session.pausedByInterruption ? L("Paused by interruption") : L("Paused"),
                textIdentifier: "voice.status",
                useGlass: true,
                leading: {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10.5, weight: .bold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                },
                trailing: {
                    Text(Self.formattedElapsed(session.elapsedRecordedSeconds))
                        .font(.system(size: 12, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            )
        case .recognizing:
            VoxtStatusPill(
                L("Recognising speech…"),
                textIdentifier: "voice.status",
                useGlass: true,
                leading: {
                    Image(systemName: "waveform")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            )
        case .composing:
            VoxtStatusPill(
                L("Asking the language model…"),
                textIdentifier: "voice.status",
                useGlass: true,
                leading: {
                    Image(systemName: "sparkles")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            )
        case .idle, .starting, .done, .failed:
            EmptyView()
        }
    }

    private var processingShortLabel: String {
        switch session.state {
        case .composing: return L("Asking the language model…")
        default: return L("Recognising speech…")
        }
    }

    private var recordingCancelButton: some View {
        VoxtCancelConfirmButton(
            cancelAccessibilityLabel: L("Cancel"),
            confirmTitle: L("Discard?"),
            height: 44
        ) {
            session.cancel()
        }
        .voxtGlassID("voice.stage.cancel", in: stageNamespace)
    }

    private var recordingPauseButton: some View {
        VoxtIconButton(
            symbol: "pause.fill",
            style: .glass,
            diameter: 44,
            accessibilityLabel: L("Pause")
        ) {
            VoxtHaptics.lightImpact()
            session.pause()
        }
        .accessibilityIdentifier("voice.stage.pause")
    }

    private var pausedResumeCapsule: some View {
        Button {
            VoxtHaptics.mediumImpact()
            Task { await session.resume() }
        } label: {
            HStack(spacing: 8) {
                Image(systemName: "play.fill")
                    .font(.system(size: 14, weight: .semibold))
                Text(L("Resume"))
                    .font(.system(size: 15, weight: .semibold))
            }
            .foregroundStyle(theme.colors.onInk.color)
            .padding(.horizontal, 28)
            .frame(minWidth: 168, minHeight: 50)
            .background(Capsule().fill(theme.colors.ink.color))
        }
        .buttonStyle(.plain)
        .accessibilityIdentifier("voice.stage.resume")
    }

    private var pausedStopButton: some View {
        VoxtIconButton(
            symbol: "stop.fill",
            style: .glass,
            diameter: 44,
            accessibilityLabel: L("Stop recording")
        ) {
            VoxtHaptics.mediumImpact()
            session.stop()
        }
        .accessibilityIdentifier("voice.record")
    }

    private static func formattedElapsed(_ seconds: TimeInterval) -> String {
        let clamped = max(0, Int(seconds.rounded()))
        return String(format: "%d:%02d", clamped / 60, clamped % 60)
    }

    private func recordingCapsule(width: CGFloat) -> some View {
        VoiceStageLevelCapsule(
            session: session,
            width: width,
            accessibilityLabel: L("Stop recording")
        ) {
            VoxtHaptics.mediumImpact()
            session.stop()
        }
        .accessibilityIdentifier("voice.record")
    }

    private var processingCancelButton: some View {
        VoxtIconButton(
            symbol: "xmark",
            style: .glass,
            diameter: 44,
            accessibilityLabel: L("Cancel")
        ) {
            VoxtHaptics.lightImpact()
            session.cancel()
        }
        .voxtGlassID("voice.stage.cancel", in: stageNamespace)
    }

    private func processingCapsule(width: CGFloat) -> some View {
        VoxtVoiceCaptureCapsule(
            mode: .processing(label: processingShortLabel),
            width: width,
            height: 54,
            accessibilityLabel: L("Cancel")
        ) {
            session.cancel()
        }
        .accessibilityIdentifier("voice.record")
    }
}

/// Observes only structural (non-audio-level) `VoiceSession` properties so 30–60 Hz
/// `session.level` / `session.levels` updates never trigger full `VoiceView` or `ResultCard` re-renders.
@MainActor
final class VoiceSessionStructureObserver: ObservableObject {
    private var boundID: ObjectIdentifier?
    private var cancellables: Set<AnyCancellable> = []

    init(session: VoiceSession) {
        bind(session)
    }

    func bind(_ session: VoiceSession) {
        let id = ObjectIdentifier(session)
        guard boundID != id else { return }
        boundID = id
        cancellables.removeAll()

        let notify: () -> Void = { [weak self] in
            self?.objectWillChange.send()
        }

        let structural: [AnyPublisher<Void, Never>] = [
            session.$state.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$kept.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$startedAt.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$elapsedRecordedSeconds.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$pausedByInterruption.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$activeInputDevice.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$liveTranscript.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$speech.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$result.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$title.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$warning.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$warningField.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$turns.dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$feature.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$source.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
        ]

        Publishers.MergeMany(structural)
            .sink { _ in notify() }
            .store(in: &cancellables)
    }
}

/// Dedicated leaf subview reading `session.$level` so `ResultCard`, `recentNotesCard`,
/// `VoiceInsightsCard`, `liveTranscriptCard`, and `ViewThatFits` stay untouched during level ticks.
private struct VoiceStageLevelCapsule: View {
    let session: VoiceSession
    let width: CGFloat
    let accessibilityLabel: String
    let onStop: () -> Void

    @State private var level: Float

    init(
        session: VoiceSession,
        width: CGFloat,
        accessibilityLabel: String,
        onStop: @escaping () -> Void
    ) {
        self.session = session
        self.width = width
        self.accessibilityLabel = accessibilityLabel
        self.onStop = onStop
        _level = State(initialValue: session.level)
    }

    var body: some View {
        VoxtVoiceCaptureCapsule(
            mode: .recording(levels: [], level: level),
            width: width,
            height: 54,
            accessibilityLabel: accessibilityLabel,
            action: onStop
        )
        .onReceive(session.$level) { next in
            level = next
        }
    }
}

/// The session's result: elevated monochrome card with inline editing,
/// edit-to-dictionary suggestions, copy confirmation, share, workflow handoffs,
/// and collapsible raw recognition text.
struct ResultCard: View {
    let session: VoiceSession
    var onEditResult: (String, String) -> DictionarySuggestion?
    var onLearnSuggestion: (DictionarySuggestion) -> Void
    var onHandoff: (Feature) -> Void

    @StateObject private var sessionObserver: VoiceSessionStructureObserver
    @Environment(\.locale) private var locale
    @Environment(\.voxtTheme) private var theme

    @State private var isEditingResult = false
    @State private var editDraft = ""
    @State private var originalBeforeEdit = ""
    @State private var dictionarySuggestion: DictionarySuggestion?
    @State private var learnedTermNotice: String?
    @FocusState private var resultFieldFocused: Bool

    init(
        session: VoiceSession,
        onEditResult: @escaping (String, String) -> DictionarySuggestion? = { _, _ in nil },
        onLearnSuggestion: @escaping (DictionarySuggestion) -> Void = { _ in },
        onHandoff: @escaping (Feature) -> Void = { _ in }
    ) {
        self.session = session
        self.onEditResult = onEditResult
        self.onLearnSuggestion = onLearnSuggestion
        self.onHandoff = onHandoff
        _sessionObserver = StateObject(wrappedValue: VoiceSessionStructureObserver(session: session))
    }

    var body: some View {
        let _ = locale
        if session.state == .done, !session.result.isEmpty {
            VoxtCard(surface: .elevated) {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                    if !session.title.isEmpty {
                        Text(session.title)
                            .voxtText(.cardTitle)
                            .foregroundStyle(theme.colors.textPrimary.color)
                    }
                    if isEditingResult {
                        TextField(L("Edit transcript"), text: $editDraft, axis: .vertical)
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .focused($resultFieldFocused)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 8)
                            .background(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .fill(theme.colors.control.color)
                            )
                            .overlay(
                                RoundedRectangle(cornerRadius: 10, style: .continuous)
                                    .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                            )
                            .accessibilityIdentifier("voice.result.editor")
                    } else {
                        Text(session.result)
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .accessibilityIdentifier("voice.result")
                    }
                    if let suggestion = dictionarySuggestion, !isEditingResult {
                        dictionarySuggestionBar(suggestion)
                    } else if let learned = learnedTermNotice, !isEditingResult {
                        HStack(spacing: 6) {
                            Image(systemName: "checkmark.circle.fill")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Text(L("Added \"%@\" to Dictionary", learned))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textSecondary.color)
                        }
                    }
                    if let problem = session.warningProblem {
                        VoxtNotice(tone: .warning, message: L("Kept as recognised: %@", problem.message))
                    }
                    resultActionBar
                    if !session.speech.isEmpty && session.speech != session.result {
                        DisclosureGroup(L("What was recognised")) {
                            Text(session.speech)
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .padding(.top, VoxtSpacing.sp1)
                        }
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
            }
            .onChange(of: session.state) { _, newState in
                if newState != .done {
                    isEditingResult = false
                    resultFieldFocused = false
                    dictionarySuggestion = nil
                    learnedTermNotice = nil
                }
            }
            .onChange(of: ObjectIdentifier(session)) { _, _ in
                sessionObserver.bind(session)
            }
        }
    }

    private func dictionarySuggestionBar(_ suggestion: DictionarySuggestion) -> some View {
        let pairText = suggestion.term
        return HStack(spacing: 8) {
            Image(systemName: "text.badge.plus")
                .font(.system(size: 12.5, weight: .semibold))
                .foregroundStyle(theme.colors.textSecondary.color)

            Text(pairText)
                .font(.system(size: 13, weight: .medium))
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
                .truncationMode(.middle)

            Spacer(minLength: 4)

            Button {
                VoxtHaptics.success()
                onLearnSuggestion(suggestion)
                dictionarySuggestion = nil
                learnedTermNotice = suggestion.term
            } label: {
                Text(L("Add to Dictionary"))
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(theme.colors.onInk.color)
                    .padding(.horizontal, 10)
                    .frame(height: 26)
                    .background(Capsule().fill(theme.colors.ink.color))
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("voice.result.learnTerm")

            Button {
                VoxtHaptics.lightImpact()
                dictionarySuggestion = nil
            } label: {
                Image(systemName: "xmark")
                    .font(.system(size: 11, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .frame(width: 24, height: 24)
                    .contentShape(Circle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L("Dismiss"))
        }
        .padding(.leading, 11)
        .padding(.trailing, 7)
        .padding(.vertical, 6)
        .background(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .fill(theme.colors.control.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 11, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }

    @ViewBuilder
    private var resultActionBar: some View {
        if isEditingResult {
            HStack(spacing: VoxtSpacing.sp2) {
                Button(L("Done")) {
                    commitEdit()
                }
                .buttonStyle(.voxt(.primary, size: .compact))

                Button(L("Cancel")) {
                    cancelEdit()
                }
                .buttonStyle(.voxt(.ghost, size: .compact))

                Spacer(minLength: 0)
            }
        } else {
            // Single sleek row on wide screens (iPad / Pro Max when text fits);
            // balanced 2-row footer on compact & standard iPhones (SE 375pt, iPhone 14/15/16 390pt)
            // so action pills never squeeze or wrap mid-word.
            ViewThatFits(in: .horizontal) {
                HStack(spacing: VoxtSpacing.sp2) {
                    primaryOutputActions
                    Spacer(minLength: VoxtSpacing.sp2)
                    if session.feature == .transcribe {
                        handoffActions
                    }
                }

                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    HStack(spacing: VoxtSpacing.sp2) {
                        primaryOutputActions
                        Spacer(minLength: 0)
                    }
                    if session.feature == .transcribe {
                        Divider()
                        HStack(spacing: VoxtSpacing.sp2) {
                            handoffActions
                            Spacer(minLength: 0)
                        }
                    }
                }

                VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                    HStack(spacing: VoxtSpacing.sp2) {
                        VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
                            Clipboard.copy(session.result)
                        }
                        editActionButton
                        Spacer(minLength: 0)
                    }
                    HStack(spacing: VoxtSpacing.sp2) {
                        shareActionButton
                        if session.feature == .transcribe {
                            handoffActions
                        }
                        Spacer(minLength: 0)
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var primaryOutputActions: some View {
        VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
            Clipboard.copy(session.result)
        }
        editActionButton
        shareActionButton
    }

    private var editActionButton: some View {
        Button {
            beginEdit()
        } label: {
            HStack(spacing: 6) {
                Image(systemName: "pencil")
                    .font(.system(size: 12, weight: .semibold))
                Text(L("Edit"))
            }
        }
        .buttonStyle(.voxt(.subtle, size: .compact))
        .accessibilityIdentifier("voice.result.edit")
    }

    private var shareActionButton: some View {
        ShareLink(item: session.result) {
            HStack(spacing: 6) {
                Image(systemName: "square.and.arrow.up")
                    .font(.system(size: 12, weight: .semibold))
                Text(L("Share"))
            }
        }
        .buttonStyle(.voxt(.subtle, size: .compact))
    }

    @ViewBuilder
    private var handoffActions: some View {
        Button(L("Translate")) {
            onHandoff(.translate)
        }
        .buttonStyle(.voxt(.ghost, size: .compact))

        Button(L("Rewrite")) {
            onHandoff(.rewrite)
        }
        .buttonStyle(.voxt(.ghost, size: .compact))
    }

    private func beginEdit() {
        originalBeforeEdit = session.result
        editDraft = session.result
        learnedTermNotice = nil
        isEditingResult = true
        resultFieldFocused = true
    }

    private func cancelEdit() {
        isEditingResult = false
        resultFieldFocused = false
        editDraft = session.result
    }

    private func commitEdit() {
        let trimmed = editDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        isEditingResult = false
        resultFieldFocused = false
        guard !trimmed.isEmpty, trimmed != originalBeforeEdit else { return }
        dictionarySuggestion = onEditResult(trimmed, originalBeforeEdit)
    }
}
