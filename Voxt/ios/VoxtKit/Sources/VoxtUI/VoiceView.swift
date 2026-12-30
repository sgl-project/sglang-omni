import Combine
import KotoSessionKit
import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// The Voice screen: minimalist monochrome canvas with a persistent Transcribe /
/// Translate / Rewrite mode switcher, one primary record button, and a single
/// compact latest-note row linking to History.
struct VoiceView: View {
    @ObservedObject var model: AppModel
    let session: VoiceSession

    @StateObject private var sessionObserver: VoiceSessionStructureObserver
    @FocusState private var editing: Bool
    @State private var showTargetLanguagePicker = false
    @State private var showingSpeechPicker = false
    @State private var showingLanguagePicker = false
    @State private var sendSheetEntry: HistoryEntry?
    @State private var copiedLatest = false
    @Namespace private var stageNamespace
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    init(
        model: AppModel,
        session: VoiceSession
    ) {
        self.model = model
        self.session = session
        _sessionObserver = StateObject(wrappedValue: VoiceSessionStructureObserver(session: session))
    }

    var body: some View {
        ZStack(alignment: .bottom) {
            VStack(spacing: 0) {
                modeSwitcherRail

                ScrollView {
                    VStack(spacing: VoxtSpacing.sp4) {
                        if session.feature != .transcribe {
                            composerSection
                        }

                    if session.feature == .rewrite && !session.turns.isEmpty {
                        turnsStrip
                    }

                    if session.state == .recording || session.state == .paused {
                        if !session.liveTranscript.isEmpty || !session.liveSegments.isEmpty {
                            LiveSpeakerPreviewCard(
                                text: session.liveTranscript,
                                segments: session.liveSegments,
                                startedAt: session.startedAt,
                                isPaused: session.state == .paused,
                                pausedSeconds: session.elapsedRecordedSeconds,
                                inputDevice: session.activeInputDevice,
                                engineLabel: model.speechDisplayName
                            )
                        } else {
                            BatchAmbientCaptureCard(
                                session: session,
                                engineLabel: model.speechDisplayName,
                                inputDevice: session.activeInputDevice,
                                isPaused: session.state == .paused,
                                pausedByInterruption: session.pausedByInterruption
                            )
                        }
                        if session.feature == .transcribe {
                            LiveCaptureNotesBar(
                                notes: session.liveNotes,
                                onAddBookmark: { session.addSessionBookmark() },
                                onAddNote: { session.addSessionNote($0) }
                            )
                        }
                    } else if session.state == .recognizing || session.state == .composing {
                        let preview = !session.speech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                            ? session.speech
                            : session.liveTranscript
                        if !preview.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                            LiveSpeakerPreviewCard(
                                text: preview,
                                segments: session.liveSegments,
                                inputDevice: session.activeInputDevice,
                                engineLabel: model.speechDisplayName,
                                isProcessing: true,
                                onUseRaw: (session.state == .composing && !session.speech.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                                    ? { session.useRawSpeechNow() }
                                    : nil
                            )
                        }
                    }

                    ResultCard(
                        model: model,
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
                            editing = false
                            session.switchFeature(to: targetFeature)
                            model.settings.lastFeature = targetFeature
                            session.clearConversation()
                            session.source = output
                        },
                        onSend: {
                            if let id = session.currentEntryID,
                               let existing = model.historyEntry(id: id) {
                                sendSheetEntry = existing
                            } else {
                                sendSheetEntry = HistoryEntry(
                                    feature: session.feature,
                                    speech: session.speech,
                                    result: session.result,
                                    title: session.title,
                                    seconds: session.latestCompletedDurationSeconds,
                                    meeting: session.meetingSummary
                                )
                            }
                        }
                    )

                    if let problem = session.activeFailureForCurrentFeature {
                        VoxtNotice(tone: .error, message: problem.message, messageIdentifier: "voice.status")
                    }

                    if shouldShowLatestCard {
                        if let latest = model.recentHistory.first {
                            latestNoteCard(latest)
                        } else {
                            minimalIdleCanvas
                        }
                    }
                    }
                    .padding(.horizontal, 16)
                    .padding(.top, 12)
                    .padding(.bottom, 168)
                    .voxtReadableColumn()
                }
                .scrollDismissesKeyboard(.interactively)
            }

            floatingVoiceStage
                .voxtReadableColumn()
        }
        .background(
            theme.colors.groupedCanvas.color
                .ignoresSafeArea()
        )
        .onAppear {
            session.refreshAudioInputs()
        }
        .sheet(item: $sendSheetEntry) { item in
            SendToConnectorSheet(
                model: model,
                entry: item,
                artifact: model.session.currentArtifactID.flatMap { model.artifact(id: $0) }
            )
            .voxtThemed()
        }
        .sheet(isPresented: $showingSpeechPicker) {
            ActiveSpeechPickerSheet(model: model)
                .voxtThemed()
        }
        .sheet(isPresented: $showingLanguagePicker) {
            ActiveLanguagePickerSheet(model: model)
                .voxtThemed()
        }
        .navigationTitle("Voxt")
        .inlineTitle()
        .toolbar {
            if !session.isBusy {
                ToolbarItem(placement: .principal) {
                    compactPipelineBar
                }
            }
            ToolbarItem(placement: .automatic) {
                if session.isBusy {
                    Button(L("Cancel"), role: .cancel) { session.cancel() }
                } else if session.hasClearableContentForCurrentFeature {
                    Button(L("Clear")) {
                        editing = false
                        session.clearCurrentMode()
                    }
                    .accessibilityIdentifier("voice.clear")
                }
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
            .voxtThemed()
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
        session.feature == .transcribe
            && !session.isBusy
            && !session.showsResultForCurrentFeature
            && session.activeFailureForCurrentFeature == nil
    }

    private func startVoiceTake() {
        if model.settings.speech.engine == .remote && !model.isActiveSpeechModelConfigured {
            model.pendingModelReselection = .speech
            return
        }
        if model.settings.transcribe.cleanup && !model.settings.speech.hasLocalCleanupActive && !model.isActiveLanguageModelConfigured {
            model.pendingModelReselection = .language
            return
        }
        Task { await session.start() }
    }

    private func selectFeature(_ next: Feature) {
        guard !session.isBusy, next != session.feature else { return }
        editing = false
        session.switchFeature(to: next)
        model.settings.lastFeature = next
    }

    private var modeSwitcherRail: some View {
        VStack(spacing: 0) {
            VoxtSegmentedControl(
                options: [
                    VoxtSegmentOption(.transcribe, title: L("Transcribe"), accessibilityIdentifier: "voice.feature.transcribe"),
                    VoxtSegmentOption(.translate, title: L("Translate"), accessibilityIdentifier: "voice.feature.translate"),
                    VoxtSegmentOption(.rewrite, title: L("Rewrite"), accessibilityIdentifier: "voice.feature.rewrite"),
                ],
                selection: Binding(
                    get: { session.feature },
                    set: { selectFeature($0) }
                ),
                style: .pill,
                isEnabled: !session.isBusy,
                fillsWidth: true
            )
            .padding(.horizontal, 16)
            .padding(.top, 4)
            .padding(.bottom, 10)
            .voxtReadableColumn()

            Divider()
                .overlay(theme.colors.divider.color)
        }
        .background(theme.colors.groupedCanvas.color)
    }

    private var compactPipelineBar: some View {
        let speechUnconfigured = model.settings.speech.engine == .remote && !model.isActiveSpeechModelConfigured
        let languageUnconfigured = model.settings.transcribe.cleanup && !model.settings.speech.hasLocalCleanupActive && !model.isActiveLanguageModelConfigured
        return HStack(spacing: 4) {
            Button {
                VoxtHaptics.selection()
                showingSpeechPicker = true
            } label: {
                Text(model.speechDisplayName)
                    .font(.system(size: 11.5, weight: speechUnconfigured ? .semibold : .medium))
                    .foregroundStyle(speechUnconfigured ? theme.colors.textSecondary.color : theme.colors.textPrimary.color)
                    .lineLimit(1)
                    .padding(.horizontal, speechUnconfigured ? 6 : 0)
                    .padding(.vertical, speechUnconfigured ? 2 : 0)
                    .overlay {
                        if speechUnconfigured {
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [3, 2]))
                                .foregroundStyle(theme.colors.border.color)
                        }
                    }
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("voice.pipeline.speech")

            Text(verbatim: "→")
                .font(.system(size: 10.5, weight: .regular))
                .foregroundStyle(theme.colors.textMuted.color)

            Button {
                VoxtHaptics.selection()
                showingLanguagePicker = true
            } label: {
                Text(model.pipelineLanguageName(session.feature))
                    .font(.system(size: 11.5, weight: languageUnconfigured ? .semibold : .medium))
                    .foregroundStyle(theme.colors.textSecondary.color)
                    .lineLimit(1)
                    .padding(.horizontal, languageUnconfigured ? 6 : 0)
                    .padding(.vertical, languageUnconfigured ? 2 : 0)
                    .overlay {
                        if languageUnconfigured {
                            RoundedRectangle(cornerRadius: 6, style: .continuous)
                                .strokeBorder(style: StrokeStyle(lineWidth: 1, dash: [3, 2]))
                                .foregroundStyle(theme.colors.border.color)
                        }
                    }
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("voice.pipeline.language")
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .background(Capsule().fill(theme.colors.elevatedCard.color))
        .overlay(
            Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }

    // MARK: - Minimal Breathable Idle Canvas (Empty State Only — No Fake Button Icon)

    private var minimalIdleCanvas: some View {
        VStack(spacing: 8) {
            Text(L("Ready whenever you are"))
                .font(.system(size: 17, weight: .semibold))
                .foregroundStyle(theme.colors.textPrimary.color)
            Text(L("Tap below to start recording"))
                .font(.system(size: 14, weight: .regular))
                .foregroundStyle(theme.colors.textSecondary.color)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity)
        .padding(.top, 140)
        .padding(.bottom, 48)
    }

    /// Readable multi-line card for the latest recording, with direct 1-tap Copy.
    private func latestNoteCard(_ item: HistoryEntry) -> some View {
        let previewText = item.result.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? item.title
            : item.result
        return VStack(alignment: .leading, spacing: 0) {
            HStack(spacing: 8) {
                Text(L("Latest"))
                    .font(.system(size: 12.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)

                let summaryCount = model.summaryCount(forRecordingID: item.id)
                if summaryCount == 1 {
                    VoxtBadge(L("Summary"))
                } else if summaryCount > 1 {
                    VoxtBadge(L("%d summaries", summaryCount))
                }

                Text(HistoryTimeFormat.rowSummary(date: item.date, seconds: item.seconds, language: model.settings.general.language))
                    .font(.system(size: 12, weight: .regular))
                    .foregroundStyle(theme.colors.textMuted.color)

                Spacer(minLength: 8)

                if primaryConnectedApp != nil {
                    Button {
                        VoxtHaptics.selection()
                        sendSheetEntry = item
                    } label: {
                        HStack(spacing: 4) {
                            Image(systemName: "paperplane")
                                .font(.system(size: 11, weight: .semibold))
                            Text(primaryConnectorButtonLabel)
                                .font(.system(size: 12.5, weight: .semibold))
                        }
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 5)
                        .background(Capsule().fill(theme.colors.control.color))
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("voice.latestSend")
                }

                Button {
                    Clipboard.copy(previewText)
                    VoxtHaptics.lightImpact()
                    copiedLatest = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.5))
                        copiedLatest = false
                    }
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: copiedLatest ? "checkmark" : "doc.on.doc")
                            .font(.system(size: 11, weight: .semibold))
                        Text(copiedLatest ? L("Copied") : L("Copy"))
                            .font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 11)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(theme.colors.control.color))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("voice.latestCopy")
            }
            .padding(.horizontal, 16)
            .padding(.top, 14)
            .padding(.bottom, 10)

            NavigationLink(value: AppModel.HistoryDeepLinkTarget.recording(item.id)) {
                VStack(alignment: .leading, spacing: 12) {
                    Text(previewText)
                        .font(.system(size: 15.5, weight: .regular))
                        .lineSpacing(4)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(9)
                        .truncationMode(.tail)
                        .multilineTextAlignment(.leading)
                        .frame(maxWidth: .infinity, alignment: .leading)

                    Divider()
                        .overlay(theme.colors.divider.color)

                    HStack {
                        Text(L("View details"))
                            .font(.system(size: 12.5, weight: .medium))
                            .foregroundStyle(theme.colors.textSecondary.color)
                        Spacer()
                        Image(systemName: "chevron.right")
                            .font(.system(size: 11, weight: .semibold))
                            .foregroundStyle(theme.colors.textMuted.color)
                    }
                }
                .padding(.horizontal, 16)
                .padding(.bottom, 14)
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityIdentifier("voice.latestRow")
        }
        .background(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 18, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
        .padding(.top, 8)
    }

    private var primaryConnectedApp: KotoMCPServerConfig? {
        model.connectedConnectors.first(where: { !$0.needsReconnect })
    }

    private var primaryConnectorButtonLabel: String {
        let healthy = model.connectedConnectors.filter { !$0.needsReconnect }
        if healthy.count == 1, let only = healthy.first {
            return model.localizedConnectorName(only)
        }
        return L("Send")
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
                            startVoiceTake()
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
                                startVoiceTake()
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
                if session.activeInputDevice != nil || session.availableInputs.count >= 2 {
                    voiceMicRouteBadge(rawDevice: session.activeInputDevice)
                }
            }
        case .idle:
            if session.availableInputs.count >= 2 {
                voiceMicRouteBadge(rawDevice: session.activeInputDevice)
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
                L("Polishing…"),
                textIdentifier: "voice.status",
                useGlass: true,
                leading: {
                    Image(systemName: "sparkles")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            )
        case .starting, .done, .failed:
            EmptyView()
        }
    }

    @ViewBuilder
    private func voiceMicRouteBadge(rawDevice: String?) -> some View {
        let selectedOption = session.preferredInputID.flatMap { id in
            session.availableInputs.first(where: { $0.id == id })
        }
        let displaySource = rawDevice ?? selectedOption?.name ?? ""
        let label: String = {
            if let rawDevice, !rawDevice.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                return AudioInputDisplay.shortLabel(for: rawDevice)
            }
            if let selectedOption {
                return AudioInputDisplay.shortLabel(for: selectedOption.name)
            }
            return L("Automatic")
        }()
        let symbol = displaySource.isEmpty ? "mic.fill" : AudioInputDisplay.symbolName(for: displaySource)
        let badgeBody = HStack(spacing: 4) {
            Image(systemName: symbol)
                .font(.system(size: 10.5, weight: .semibold))
            Text(label)
                .font(.system(size: 11.5, weight: .medium))
                .lineLimit(1)
            if session.availableInputs.count >= 2 {
                Image(systemName: "chevron.up.chevron.down")
                    .font(.system(size: 8.5, weight: .semibold))
                    .opacity(0.65)
            }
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

        if session.availableInputs.count >= 2 {
            Menu {
                Button {
                    VoxtHaptics.selection()
                    Task { await session.selectAudioInput(nil) }
                } label: {
                    if session.preferredInputID == nil {
                        Label(L("Automatic"), systemImage: "checkmark")
                    } else {
                        Text(L("Automatic"))
                    }
                }
                Divider()
                ForEach(session.availableInputs) { option in
                    Button {
                        VoxtHaptics.selection()
                        Task { await session.selectAudioInput(option.id) }
                    } label: {
                        if session.preferredInputID == option.id {
                            Label(AudioInputDisplay.shortLabel(for: option.name), systemImage: "checkmark")
                        } else {
                            Label(AudioInputDisplay.shortLabel(for: option.name), systemImage: AudioInputDisplay.symbolName(for: option.name))
                        }
                    }
                }
            } label: {
                badgeBody
            }
            .buttonStyle(.plain)
            .accessibilityLabel(L("Microphone"))
        } else if !label.isEmpty {
            badgeBody
        }
    }

    private var processingShortLabel: String {
        switch session.state {
        case .composing: return L("Polishing…")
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
            accessibilityLabel: processingShortLabel
        ) {
            // Non-destructive status indicator: accidental double-tap after stopping must not discard transcription.
        }
        .accessibilityIdentifier("voice.record")
        .allowsHitTesting(false)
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
            session.$availableInputs.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$preferredInputID.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$liveTranscript.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$liveSegments.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$liveNotes.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$meetingSummary.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$isGeneratingSummary.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$summaryError.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$latestCompletedDurationSeconds.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$speech.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$result.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$title.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$warning.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$warningField.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$turns.dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$feature.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
            session.$resultFeature.removeDuplicates().dropFirst().map { _ in () }.eraseToAnyPublisher(),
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
    var model: AppModel?
    let session: VoiceSession
    var onEditResult: (String, String) -> DictionarySuggestion?
    var onLearnSuggestion: (DictionarySuggestion) -> Void
    var onHandoff: (Feature) -> Void
    var onSend: (() -> Void)?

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
        model: AppModel? = nil,
        session: VoiceSession,
        onEditResult: @escaping (String, String) -> DictionarySuggestion? = { _, _ in nil },
        onLearnSuggestion: @escaping (DictionarySuggestion) -> Void = { _ in },
        onHandoff: @escaping (Feature) -> Void = { _ in },
        onSend: (() -> Void)? = nil
    ) {
        self.model = model
        self.session = session
        self.onEditResult = onEditResult
        self.onLearnSuggestion = onLearnSuggestion
        self.onHandoff = onHandoff
        self.onSend = onSend
        _sessionObserver = StateObject(wrappedValue: VoiceSessionStructureObserver(session: session))
    }

    private var shouldShowMeetingDualTab: Bool {
        guard !isEditingResult else { return false }
        if session.isGeneratingSummary { return true }
        return session.meetingSummary?.hasMeetingView == true
    }

    var body: some View {
        let _ = locale
        Group {
            if session.state == .done, session.showsResultForCurrentFeature {
                VoxtCard(surface: .elevated) {
                VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                    if shouldShowMeetingDualTab {
                        let meeting = session.meetingSummary ?? KotoMeetingSummary(title: session.title)
                        MeetingDualTabContent(
                            model: model,
                            meeting: meeting,
                            fallbackTranscript: session.result,
                            durationSeconds: session.latestCompletedDurationSeconds,
                            onHandoff: session.feature == .transcribe ? onHandoff : nil,
                            onGenerateSummary: { Task { await session.generateMeetingSummary() } },
                            onRegenerateSummary: { opts in
                                Task {
                                    await session.generateMeetingSummary(
                                        templateID: opts.templateID,
                                        instruction: opts.instruction,
                                        overrideSlotID: opts.overrideSlotID,
                                        overrideAccountID: opts.overrideAccountID,
                                        overrideModel: opts.overrideModel
                                    )
                                }
                            },
                            onSelectVersion: { id in session.selectSummaryVersion(id: id) },
                            onRenameSpeaker: { spk, name in session.renameSpeaker(speakerID: spk, displayName: name) },
                            onAskFollowUp: { q, history in try await session.askFollowUp(question: q, history: history) },
                            onSend: onSend,
                            onDeleteSummary: { session.deleteMeetingSummary() },
                            isGeneratingSummary: session.isGeneratingSummary,
                            summaryError: session.summaryError.isEmpty ? nil : session.summaryError
                        )
                        .id(session.currentEntryID)
                    } else {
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
                        VoxtNotice(tone: .warning, message: problem.keptMessage)
                    }
                    if !shouldShowMeetingDualTab {
                        if let receipts = session.meetingSummary?.sentReceipts, !receipts.isEmpty {
                            SentReceiptsRow(receipts: receipts)
                        }
                        resultActionBar
                    }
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
            HStack(spacing: VoxtSpacing.sp2) {
                ScrollView(.horizontal, showsIndicators: false) {
                    HStack(spacing: VoxtSpacing.sp2) {
                        VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
                            Clipboard.copy(session.result)
                        }
                        if session.feature == .transcribe, !(session.meetingSummary?.hasMeetingView ?? false) {
                            Button {
                                VoxtHaptics.selection()
                                Task { await session.generateMeetingSummary() }
                            } label: {
                                HStack(spacing: 5) {
                                    Image(systemName: "doc.text.magnifyingglass")
                                        .font(.system(size: 11.5, weight: .semibold))
                                    Text(L("Summarize"))
                                }
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .disabled(session.isGeneratingSummary)
                            .accessibilityIdentifier("voice.result.summarize")
                        }
                        editActionButton
                        if let onSend {
                            let label: String = {
                                let healthy = model?.connectedConnectors.filter { !$0.needsReconnect } ?? []
                                if healthy.count == 1, let only = healthy.first, let model {
                                    return model.localizedConnectorName(only)
                                }
                                return L("Send")
                            }()
                            Button {
                                onSend()
                            } label: {
                                HStack(spacing: 6) {
                                    Image(systemName: "paperplane")
                                        .font(.system(size: 12, weight: .semibold))
                                    Text(label)
                                }
                            }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                            .accessibilityIdentifier("voice.result.send")
                        } else {
                            shareActionButton
                        }
                    }
                }
                Menu {
                    ShareLink(item: session.result) {
                        Label(L("Share"), systemImage: "square.and.arrow.up")
                    }
                    if session.feature == .transcribe {
                        Button {
                            onHandoff(.translate)
                        } label: {
                            Label(L("Translate"), systemImage: "globe")
                        }
                        Button {
                            onHandoff(.rewrite)
                        } label: {
                            Label(L("Rewrite"), systemImage: "wand.and.stars")
                        }
                    }
                } label: {
                    Image(systemName: "ellipsis")
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .frame(width: 32, height: 32)
                        .background(Circle().fill(theme.colors.control.color))
                }
                .accessibilityLabel(L("More"))
                .accessibilityIdentifier("voice.result.more")
            }
        }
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
