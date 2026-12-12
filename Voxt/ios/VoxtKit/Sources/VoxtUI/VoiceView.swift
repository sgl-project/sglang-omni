import SwiftUI
import VoxtDesign
import VoxtKit

/// The Voice screen: clean monochrome canvas with elevated white/dark cards,
/// floating Liquid Glass mode pill (`Transcribe | Translate | Rewrite`),
/// and a balanced single-hand Liquid Glass voice pill — zero slogans, zero clutter.
struct VoiceView: View {
    @ObservedObject var model: AppModel
    @ObservedObject var session: VoiceSession
    var onOpenHistory: () -> Void = {}
    var onOpenSettings: () -> Void = {}

    @FocusState private var editing: Bool
    @Namespace private var stageNamespace
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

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

                    ResultCard(
                        session: session,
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
                        if !model.history.isEmpty {
                            recentNotesCard(Array(model.history.prefix(3)))
                        } else {
                            emptyTranscriptCard
                        }
                    }
                }
                .padding(.horizontal, 16)
                .padding(.top, 8)
                .padding(.bottom, 168)
            }
            .scrollDismissesKeyboard(.interactively)

            floatingVoiceStage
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
            }
        }
    }

    private var shouldShowLatestCard: Bool {
        session.feature == .transcribe && session.state == .idle && session.result.isEmpty
    }

    // MARK: - Latest / Empty Transcript Card

    private var emptyTranscriptCard: some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(L("Latest"))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.colors.textMuted.color)
                Spacer()
                Text(model.speechDisplayName)
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.colors.textMuted.color)
            }
            Text(L("Tap below to record a voice note."))
                .font(.system(size: 14.5, weight: .regular))
                .foregroundStyle(theme.colors.textSecondary.color)
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.vertical, 2)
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
    }

    /// Compact hairline-divided list of the latest 1–3 voice notes.
    private func recentNotesCard(_ items: [HistoryEntry]) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            HStack {
                Text(L("Latest"))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(theme.colors.textMuted.color)
                Spacer()
                Button(action: onOpenHistory) {
                    HStack(spacing: 3) {
                        Text(L("History"))
                            .font(.system(size: 11.5, weight: .medium))
                        Image(systemName: "chevron.right")
                            .font(.system(size: 9.5, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textSecondary.color)
                }
                .buttonStyle(.plain)
            }
            .padding(.horizontal, 14)
            .padding(.top, 10)
            .padding(.bottom, 8)

            ForEach(Array(items.enumerated()), id: \.element.id) { index, item in
                Divider()
                    .padding(.leading, 14)

                HStack(alignment: .top, spacing: 10) {
                    NavigationLink {
                        HistoryDetail(model: model, entry: item)
                    } label: {
                        VStack(alignment: .leading, spacing: 3) {
                            Text(item.title.isEmpty ? item.result : item.title)
                                .font(.system(size: 14.5, weight: index == 0 ? .medium : .regular))
                                .lineSpacing(2)
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .lineLimit(index == 0 ? 3 : 2)
                                .multilineTextAlignment(.leading)
                                .frame(maxWidth: .infinity, alignment: .leading)

                            HStack(spacing: 6) {
                                Text(item.feature.label)
                                    .font(.system(size: 11, weight: .medium))
                                    .foregroundStyle(theme.colors.textMuted.color)
                                Text(HistoryTimeFormat.rowSummary(date: item.date, seconds: item.seconds, chinese: showsChinese))
                                    .font(.system(size: 11, weight: .regular))
                                    .foregroundStyle(theme.colors.textMuted.color)
                                if model.hasAudio(for: item) {
                                    Image(systemName: "waveform")
                                        .font(.system(size: 10, weight: .medium))
                                        .foregroundStyle(theme.colors.textMuted.color)
                                }
                            }
                        }
                    }
                    .buttonStyle(.plain)

                    VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
                        Clipboard.copy(item.result)
                    }
                }
                .padding(.horizontal, 14)
                .padding(.vertical, 10)
            }
        }
        .background(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 14, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
    }

    // MARK: - Translate / Rewrite Composer

    private var composerSection: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            HStack(spacing: VoxtSpacing.sp2) {
                if session.feature == .translate {
                    Text(L("Speak, or type below, and Voxt translates it into %@.", model.languageName(model.settings.translate.targetLanguage)))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .frame(maxWidth: .infinity, alignment: .leading)

                    if !model.languages.isEmpty {
                        Menu {
                            ForEach(model.languages) { language in
                                Button {
                                    model.settings.translate.targetLanguage = language.code
                                } label: {
                                    if language.code == model.settings.translate.targetLanguage {
                                        Label(language.displayName(chinese: showsChinese), systemImage: "checkmark")
                                    } else {
                                        Text(language.displayName(chinese: showsChinese))
                                    }
                                }
                            }
                        } label: {
                            VoxtActionChip(
                                model.languageName(model.settings.translate.targetLanguage),
                                trailingSymbol: "chevron.down",
                                style: .outlined
                            )
                        }
                        .disabled(session.isBusy)
                    }
                } else {
                    Text(session.turns.isEmpty
                         ? L("Paste a text and say what to do with it, or just say what to write.")
                         : L("Say what to change in the answer."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }

            if session.feature == .translate || session.turns.isEmpty {
                VoxtTextArea(
                    text: $session.source,
                    placeholder: session.feature == .translate ? L("Text to translate (optional)") : L("Text to rewrite (optional)"),
                    isFocused: editing
                )
                .disabled(session.isBusy)
                .focused($editing)
                .accessibilityIdentifier("voice.source")
            }

            HStack(spacing: VoxtSpacing.sp2) {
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
                Spacer(minLength: 0)
                if session.feature == .rewrite && !session.turns.isEmpty {
                    Button(L("New conversation")) {
                        session.clearConversation()
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .disabled(session.isBusy)
                }
            }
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

                    if !session.isBusy {
                        VoxtSegmentedControl(
                            options: Feature.allCases.map {
                                VoxtSegmentOption(
                                    $0,
                                    title: $0.label,
                                    accessibilityIdentifier: "voice.feature.\($0.rawValue)"
                                )
                            },
                            selection: Binding(
                                get: { session.feature },
                                set: { feature in
                                    session.feature = feature
                                    model.settings.lastFeature = feature
                                    session.clearConversation()
                                }
                            ),
                            style: .glass,
                            isEnabled: !session.isBusy
                        )
                    }

                    VoxtGlassContainer(spacing: 12) {
                        switch session.state {
                        case .recording:
                            HStack(spacing: VoxtSpacing.sp3) {
                                VoxtCancelConfirmButton(
                                    cancelAccessibilityLabel: L("Cancel"),
                                    confirmTitle: L("Discard?"),
                                    height: 44
                                ) {
                                    session.cancel()
                                }
                                .voxtGlassID("voice.stage.cancel", in: stageNamespace)

                                VoxtVoiceCaptureCapsule(
                                    mode: .recording(levels: session.levels, level: session.level),
                                    width: 204,
                                    height: 54,
                                    accessibilityLabel: L("Stop recording")
                                ) {
                                    VoxtHaptics.mediumImpact()
                                    session.stop()
                                }
                                .accessibilityIdentifier("voice.record")

                                Color.clear.frame(width: 44, height: 44)
                            }

                        case .starting, .recognizing, .composing:
                            HStack(spacing: VoxtSpacing.sp3) {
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

                                VoxtVoiceCaptureCapsule(
                                    mode: .processing(label: processingShortLabel),
                                    width: 204,
                                    height: 54,
                                    accessibilityLabel: L("Cancel")
                                ) {
                                    session.cancel()
                                }
                                .accessibilityIdentifier("voice.record")

                                Color.clear.frame(width: 44, height: 44)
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
        case .transcribe: return L("Tap to speak")
        case .translate: return L("Speak to translate")
        case .rewrite: return L("Speak instruction")
        }
    }

    @ViewBuilder
    private var activeStatusPill: some View {
        switch session.state {
        case .recording:
            VoxtStatusPill(
                L("Listening… tap to stop"),
                textIdentifier: "voice.status",
                useGlass: true,
                leading: { VoxtRecordingDot() },
                trailing: { VoxtElapsedTimer(since: session.startedAt) }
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
}

/// The session's result: elevated monochrome card with copy confirmation,
/// share, workflow handoffs, and collapsible raw recognition text.
struct ResultCard: View {
    @ObservedObject var session: VoiceSession
    var onHandoff: (Feature) -> Void = { _ in }
    @Environment(\.locale) private var locale
    @Environment(\.voxtTheme) private var theme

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
                    Text(session.result)
                        .voxtText(.body)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .accessibilityIdentifier("voice.result")
                    if let problem = session.warningProblem {
                        VoxtNotice(tone: .warning, message: L("Kept as recognised: %@", problem.message))
                    }
                    HStack(spacing: VoxtSpacing.sp2) {
                        VoxtCopyButton(title: L("Copy"), copiedTitle: L("Copied")) {
                            Clipboard.copy(session.result)
                        }
                        ShareLink(item: session.result) { Label(L("Share"), systemImage: "square.and.arrow.up") }
                            .buttonStyle(.voxt(.subtle, size: .compact))
                        Spacer(minLength: 0)
                        if session.feature == .transcribe {
                            Button(L("Translate")) {
                                onHandoff(.translate)
                            }
                            .buttonStyle(.voxt(.ghost, size: .compact))

                            Button(L("Rewrite")) {
                                onHandoff(.rewrite)
                            }
                            .buttonStyle(.voxt(.ghost, size: .compact))
                        }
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
}
