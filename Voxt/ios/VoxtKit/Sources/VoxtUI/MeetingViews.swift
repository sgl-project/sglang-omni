import KotoSessionKit
import SwiftUI
import VoxtDesign
import VoxtKit

/// Active tab inside a meeting ResultCard or HistoryDetail.
enum MeetingDetailTab: String, Hashable, Sendable {
    case summary
    case transcript
}

/// Strict monochrome speaker pill using `VoxtDesign` neutral grey contrast hierarchy
/// (zero hue): rank 1 = inverted ink fill, rank 2 = subtle control fill, rank 3+ = hairline outline.
struct MonochromeSpeakerBadge: View {
    let label: String
    let rank: Int
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        let style = rank <= 1 ? 1 : (rank == 2 ? 2 : 3)
        Text(label)
            .font(.system(size: 11, weight: .semibold))
            .monospacedDigit()
            .foregroundStyle(style == 1 ? theme.colors.onInk.color : (style == 2 ? theme.colors.textPrimary.color : theme.colors.textSecondary.color))
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .fill(style == 1 ? theme.colors.ink.color : (style == 2 ? theme.colors.control.color : theme.colors.elevatedCard.color))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6, style: .continuous)
                    .strokeBorder(
                        style == 3 ? theme.colors.borderFocused.color : Color.clear,
                        lineWidth: style == 3 ? 1 : 0
                    )
            )
    }
}

/// Adaptive 2-tier live streaming transcript canvas during recording (ZERO live LLM polishing):
/// - Tier 1 (Finalized): 100% ink, immutable rows, single-speaker paragraphs or multi-speaker badges.
/// - Tier 2 (Volatile Tail): quarantined at bottom in muted ink with subtle breathing cursor.
/// - Smart auto-scroll pin: scrolling up unlocks and shows a floating `↓ Live` pill.
struct LiveSpeakerPreviewCard: View {
    let text: String
    let segments: [KotoSpeakerSegment]
    var startedAt: Date? = nil
    var isPaused: Bool = false
    var pausedSeconds: TimeInterval = 0
    var elapsedSeconds: TimeInterval = 0
    var inputDevice: String? = nil
    var engineLabel: String = ""
    var isProcessing: Bool = false
    var onUseRaw: (() -> Void)? = nil

    @State private var isPinnedToBottom = true
    @Environment(\.voxtTheme) private var theme

    private var finalizedSegments: [KotoSpeakerSegment] {
        segments.filter(\.isFinal)
    }

    private var volatileSegment: KotoSpeakerSegment? {
        segments.last(where: { !$0.isFinal })
    }

    private var frozenSeconds: TimeInterval {
        pausedSeconds > 0 ? pausedSeconds : elapsedSeconds
    }

    var body: some View {
        let showSpeakers = KotoAdaptiveTimeline.shouldShowSpeakerBadges(for: segments)
        let speakerCount = KotoAdaptiveTimeline.distinctSpeakerIDs(in: segments).count
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 6) {
                if isProcessing {
                    ProgressView()
                        .controlSize(.mini)
                        .tint(theme.colors.textSecondary.color)
                } else if isPaused {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                } else {
                    VoxtRecordingDot()
                }
                Text(isProcessing ? L("Transcript") : L("Live preview"))
                    .font(.system(size: 11.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textSecondary.color)
                if showSpeakers {
                    Text(L("%d speakers", speakerCount))
                        .font(.system(size: 11, weight: .medium))
                        .monospacedDigit()
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(theme.colors.control.color))
                        .accessibilityIdentifier("voice.live.speakerCount")
                }
                Spacer()
                if let onUseRaw {
                    Button {
                        VoxtHaptics.lightImpact()
                        onUseRaw()
                    } label: {
                        Text(L("Use raw"))
                            .font(.system(size: 12, weight: .semibold))
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.horizontal, 10)
                            .padding(.vertical, 4)
                            .background(Capsule().fill(theme.colors.control.color))
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("voice.preview.useRaw")
                } else if !isProcessing, !isPaused, let startedAt {
                    VoxtElapsedTimer(since: startedAt)
                } else if !isProcessing, frozenSeconds > 0 {
                    let clamped = max(0, Int(frozenSeconds.rounded()))
                    Text(String(format: "%d:%02d", clamped / 60, clamped % 60))
                        .font(.system(size: 11.5, weight: .semibold, design: .rounded))
                        .monospacedDigit()
                        .foregroundStyle(theme.colors.textMuted.color)
                }
            }

            if !engineLabel.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                Text(verbatim: engineLabel)
                    .voxtText(.caption)
                    .foregroundStyle(theme.colors.textMuted.color)
                    .lineLimit(1)
            }

            ScrollViewReader { proxy in
                ZStack(alignment: .bottom) {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: showSpeakers ? 12 : 8) {
                            if showSpeakers {
                                ForEach(finalizedSegments) { seg in
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack(spacing: 8) {
                                            MonochromeSpeakerBadge(
                                                label: KotoSpeakerNormalizer.shortBadge(seg.speaker),
                                                rank: KotoSpeakerNormalizer.rank(seg.speaker)
                                            )
                                            Text(seg.formattedTimestamp)
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textMuted.color)
                                        }
                                        Text(seg.displayText)
                                            .font(.system(size: 15, weight: .regular))
                                            .lineSpacing(3.5)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .lineLimit(nil)
                                            .fixedSize(horizontal: false, vertical: true)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                    }
                                    .id(seg.id)
                                }
                                if let tail = volatileSegment, !tail.displayText.isEmpty {
                                    VStack(alignment: .leading, spacing: 4) {
                                        HStack(spacing: 8) {
                                            MonochromeSpeakerBadge(
                                                label: KotoSpeakerNormalizer.shortBadge(tail.speaker),
                                                rank: KotoSpeakerNormalizer.rank(tail.speaker)
                                            )
                                            Text(tail.formattedTimestamp)
                                                .voxtText(.caption)
                                                .foregroundStyle(theme.colors.textMuted.color)
                                        }
                                        Text(tail.displayText)
                                            .font(.system(size: 15, weight: .regular))
                                            .lineSpacing(3.5)
                                            .foregroundStyle(theme.colors.textSecondary.color.opacity(0.75))
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                    }
                                    .id("live-volatile-tail")
                                }
                            } else {
                                if !finalizedSegments.isEmpty {
                                    ForEach(finalizedSegments) { seg in
                                        Text(seg.displayText)
                                            .font(.system(size: 15.5, weight: .regular))
                                            .lineSpacing(4)
                                            .foregroundStyle(theme.colors.textPrimary.color)
                                            .lineLimit(nil)
                                            .fixedSize(horizontal: false, vertical: true)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .id(seg.id)
                                    }
                                    if let tail = volatileSegment, !tail.displayText.isEmpty {
                                        Text(tail.displayText)
                                            .font(.system(size: 15.5, weight: .regular))
                                            .lineSpacing(4)
                                            .foregroundStyle(theme.colors.textSecondary.color.opacity(0.75))
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                            .id("live-volatile-tail")
                                    }
                                } else {
                                    Text(LiveTranscriptWindow.tailDisplay(text, maxChars: 600))
                                        .font(.system(size: 15.5, weight: .regular))
                                        .lineSpacing(4)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                        .frame(maxWidth: .infinity, alignment: .leading)
                                }
                            }
                            Color.clear
                                .frame(height: 1)
                                .id("live-bottom-anchor")
                                .onAppear { isPinnedToBottom = true }
                                .onDisappear { isPinnedToBottom = false }
                        }
                    }
                    .frame(minHeight: 120, maxHeight: 340)
                    .onChange(of: segments.count) { _, _ in
                        if isPinnedToBottom {
                            withAnimation(.easeOut(duration: 0.18)) {
                                proxy.scrollTo("live-bottom-anchor", anchor: .bottom)
                            }
                        }
                    }
                    .onChange(of: text) { _, _ in
                        if isPinnedToBottom {
                            proxy.scrollTo("live-bottom-anchor", anchor: .bottom)
                        }
                    }

                    if !isPinnedToBottom {
                        Button {
                            isPinnedToBottom = true
                            withAnimation(.easeOut(duration: 0.2)) {
                                proxy.scrollTo("live-bottom-anchor", anchor: .bottom)
                            }
                        } label: {
                            HStack(spacing: 4) {
                                Image(systemName: "arrow.down")
                                    .font(.system(size: 10.5, weight: .bold))
                                Text(L("Jump to live"))
                                    .font(.system(size: 11.5, weight: .semibold))
                            }
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(theme.colors.control.color))
                            .overlay(
                                Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                            )
                        }
                        .buttonStyle(.plain)
                        .padding(.bottom, 4)
                    }
                }
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 12)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
        .accessibilityIdentifier("voice.liveTranscript")
    }
}

/// Intentional calm ambient capture card shown when recording with a batch-only ASR engine
/// (e.g. OpenAI multipart, MOSS, Zhipu, MiniMax, Whisper) instead of an empty blank screen.
struct BatchAmbientCaptureCard: View {
    let session: VoiceSession
    let engineLabel: String
    let inputDevice: String?
    let isPaused: Bool
    let pausedByInterruption: Bool

    @State private var level: Double = 0
    @Environment(\.voxtTheme) private var theme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        let meta = engineLabel.trimmingCharacters(in: .whitespacesAndNewlines)

        VStack(alignment: .leading, spacing: 12) {
            HStack(spacing: 8) {
                if isPaused {
                    Image(systemName: "pause.fill")
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                } else {
                    VoxtRecordingDot()
                }
                Text(isPaused
                     ? (pausedByInterruption ? L("Paused by interruption") : L("Paused"))
                     : L("Recording audio"))
                    .font(.system(size: 13.5, weight: .semibold))
                    .foregroundStyle(theme.colors.textPrimary.color)
                Spacer()
                if !meta.isEmpty {
                    Text(verbatim: meta)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(theme.colors.control.color))
                }
            }

            HStack(spacing: 4) {
                ForEach(0..<18, id: \.self) { idx in
                    let factor = sin(Double(idx + 1) * 0.65) * 0.45 + 0.55
                    let h = (isPaused || reduceMotion) ? 4.0 : max(4.0, min(26.0, 4.0 + level * 26.0 * factor))
                    let scaleY = h / 26.0
                    Capsule()
                        .fill(theme.colors.ink.color.opacity(isPaused ? 0.22 : 0.72))
                        .frame(width: 3, height: 26)
                        .scaleEffect(x: 1.0, y: scaleY, anchor: .center)
                }
            }
            .frame(height: 28, alignment: .center)
            .frame(maxWidth: .infinity)
            .animation(reduceMotion ? nil : .easeOut(duration: 0.08), value: level)

            Text(L("Transcribes when you stop"))
                .voxtText(.caption)
                .foregroundStyle(theme.colors.textSecondary.color)
                .frame(maxWidth: .infinity, alignment: .center)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 14)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
        .onReceive(session.$level) { next in
            level = Double(next)
        }
        .accessibilityIdentifier("voice.batchAmbientCard")
    }
}

/// Compact live bookmark and quick-note bar shown under the live capture card during recording.
struct LiveCaptureNotesBar: View {
    let notes: [KotoSessionNote]
    let onAddBookmark: () -> Void
    let onAddNote: (String) -> Void

    @State private var showingNoteComposer = false
    @State private var noteDraft = ""
    @FocusState private var noteFocused: Bool
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack(spacing: 8) {
                Button {
                    VoxtHaptics.lightImpact()
                    onAddBookmark()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "bookmark")
                            .font(.system(size: 11.5, weight: .semibold))
                        Text(notes.filter { $0.kind == .bookmark }.isEmpty
                             ? L("Mark moment")
                             : "\(L("Mark moment")) (\(notes.filter { $0.kind == .bookmark }.count))")
                            .font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(Capsule().fill(theme.colors.elevatedCard.color))
                    .overlay(
                        Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                    )
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("voice.live.bookmark")

                Button {
                    VoxtHaptics.selection()
                    withAnimation(.easeInOut(duration: 0.16)) {
                        showingNoteComposer.toggle()
                    }
                    if showingNoteComposer {
                        noteFocused = true
                    }
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "square.and.pencil")
                            .font(.system(size: 11.5, weight: .semibold))
                        Text(L("Add note"))
                            .font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(Capsule().fill(theme.colors.elevatedCard.color))
                    .overlay(
                        Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                    )
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("voice.live.addNote")

                Spacer(minLength: 0)
            }

            if showingNoteComposer {
                HStack(spacing: 8) {
                    TextField(L("Jot a quick note…"), text: $noteDraft)
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .focused($noteFocused)
                        .submitLabel(.done)
                        .onSubmit { commitNote() }
                        .padding(.horizontal, 12)
                        .padding(.vertical, 8)
                        .background(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .fill(theme.colors.elevatedCard.color)
                        )
                        .overlay(
                            RoundedRectangle(cornerRadius: 12, style: .continuous)
                                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                        )
                        .accessibilityIdentifier("voice.live.noteInput")

                    Button(L("Save")) {
                        commitNote()
                    }
                    .buttonStyle(.voxt(.primary, size: .compact))
                    .disabled(noteDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .accessibilityIdentifier("voice.live.saveNote")
                }
            }

            if !notes.isEmpty {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(notes.suffix(3)) { note in
                        HStack(spacing: 6) {
                            Image(systemName: note.kind == .bookmark ? "bookmark.fill" : "note.text")
                                .font(.system(size: 10.5, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                            Text(note.formattedTimestamp)
                                .font(.system(size: 11, weight: .medium, design: .monospaced))
                                .foregroundStyle(theme.colors.textMuted.color)
                            Text(note.text.isEmpty ? L("Marked moment") : note.text)
                                .font(.system(size: 12, weight: .regular))
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                            Spacer(minLength: 0)
                        }
                    }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 8)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(theme.colors.elevatedCard.color)
                )
                .overlay(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                )
            }
        }
    }

    private func commitNote() {
        let trimmed = noteDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        VoxtHaptics.success()
        onAddNote(trimmed)
        noteDraft = ""
        showingNoteComposer = false
        noteFocused = false
    }
}

/// Built-in summary template choices matched to Go `internal/meeting/summary_options.go`.
enum SummaryTemplateOption: String, CaseIterable, Identifiable {
    case `default` = "default"
    case executive = "executive"
    case detailed = "detailed"
    case oneOnOne = "one_on_one"
    case actions = "actions"

    var id: String { rawValue }

    var label: String {
        switch self {
        case .default: return L("Default")
        case .executive: return L("Executive")
        case .detailed: return L("Detailed")
        case .oneOnOne: return L("1:1")
        case .actions: return L("Action list")
        }
    }
}

/// Compact sheet to regenerate a summary with a different template, configured language model,
/// or optional steering instruction without overwriting previous versions.
struct SummaryRegenerateSheet: View {
    @ObservedObject var model: AppModel
    var initialTemplateID: String = "default"
    let onConfirm: (AppModel.SummaryRegenerateOptions) -> Void

    @State private var template: SummaryTemplateOption
    @State private var instruction = ""
    @State private var overrideSelection: LanguageModelSelection? = nil
    @State private var saveAsDefaultSummaryModel = false
    @State private var showingModelPicker = false
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    init(
        model: AppModel,
        initialTemplateID: String = "default",
        onConfirm: @escaping (AppModel.SummaryRegenerateOptions) -> Void
    ) {
        self.model = model
        self.initialTemplateID = initialTemplateID
        self.onConfirm = onConfirm
        _template = State(initialValue: SummaryTemplateOption(rawValue: initialTemplateID) ?? .default)
    }

    private var modelOverrideLabel: String {
        guard case .remote(let accountID, let modelID)? = overrideSelection else {
            return L("Default summary model")
        }
        if !modelID.isEmpty { return modelID }
        if let account = model.configuredLanguageAccounts.first(where: { $0.id == accountID }) {
            return model.accountDisplayName(account)
        }
        return accountID
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 8) {
                            ForEach(SummaryTemplateOption.allCases) { option in
                                let active = template == option
                                Button {
                                    VoxtHaptics.selection()
                                    template = option
                                } label: {
                                    Text(option.label)
                                        .font(.system(size: 13, weight: active ? .semibold : .medium))
                                        .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textPrimary.color)
                                        .padding(.horizontal, 12)
                                        .padding(.vertical, 7)
                                        .background(Capsule().fill(active ? theme.colors.ink.color : theme.colors.control.color))
                                }
                                .buttonStyle(.plain)
                                .accessibilityIdentifier("meeting.regenerate.template.\(option.rawValue)")
                            }
                        }
                        .padding(.vertical, 2)
                    }
                    .listRowInsets(EdgeInsets(top: 6, leading: 12, bottom: 6, trailing: 12))
                } header: {
                    VoxtSectionHeader(L("Template"))
                        .textCase(nil)
                }

                Section {
                    Button {
                        VoxtHaptics.selection()
                        showingModelPicker = true
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            Text(L("Language model"))
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                            Spacer()
                            Text(modelOverrideLabel)
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .lineLimit(1)
                            Image(systemName: "chevron.up.chevron.down")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("meeting.regenerate.model")

                    if overrideSelection != nil {
                        Toggle(L("Set as default summary model"), isOn: $saveAsDefaultSummaryModel)
                            .voxtText(.callout)
                            .accessibilityIdentifier("meeting.regenerate.saveDefault")
                    }
                } header: {
                    VoxtSectionHeader(L("Model"))
                        .textCase(nil)
                }

                Section {
                    TextField(L("Optional steering instruction…"), text: $instruction, axis: .vertical)
                        .lineLimit(2...4)
                        .voxtText(.body)
                        .accessibilityIdentifier("meeting.regenerate.instruction")
                } header: {
                    VoxtSectionHeader(L("Focus"))
                        .textCase(nil)
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Regenerate summary"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Regenerate")) {
                        var opts = AppModel.SummaryRegenerateOptions(
                            templateID: template.rawValue,
                            instruction: instruction.trimmingCharacters(in: .whitespacesAndNewlines)
                        )
                        if case .remote(let accountID, let modelID)? = overrideSelection,
                           let account = model.configuredLanguageAccounts.first(where: { $0.id == accountID }),
                           let slotID = model.llmSlotID(for: account) {
                            opts.overrideAccountID = account.id
                            opts.overrideSlotID = slotID
                            opts.overrideModel = modelID
                            if saveAsDefaultSummaryModel {
                                model.setSummaryLLMOverride(.remote(accountID: account.id, modelID: modelID))
                            }
                        }
                        dismiss()
                        onConfirm(opts)
                    }
                    .fontWeight(.semibold)
                    .accessibilityIdentifier("meeting.regenerate.confirm")
                }
            }
            .sheet(isPresented: $showingModelPicker) {
                ActiveLanguagePickerSheet(
                    model: model,
                    title: L("Summary model"),
                    allowOff: false,
                    allowInheritDefault: true,
                    isInheritedSelected: overrideSelection == nil,
                    onSelectInheritDefault: {
                        overrideSelection = nil
                    },
                    onSelect: { selection in
                        overrideSelection = selection
                    }
                )
                .voxtThemed()
            }
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
    }
}

/// Compact sheet for binding a human-confirmed display name to a diarized speaker ID.
private struct SpeakerRenameSheet: View {
    let speakerID: String
    let currentLabel: String
    let onSave: (String) -> Void

    @State private var draftName: String
    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme

    init(speakerID: String, currentLabel: String, onSave: @escaping (String) -> Void) {
        self.speakerID = speakerID
        self.currentLabel = currentLabel
        self.onSave = onSave
        _draftName = State(initialValue: currentLabel)
    }

    var body: some View {
        NavigationStack {
            Form {
                Section {
                    TextField(L("Speaker name"), text: $draftName)
                        .voxtText(.body)
                        .accessibilityIdentifier("meeting.speaker.nameInput")
                } header: {
                    VoxtSectionHeader(KotoSpeakerNormalizer.shortBadge(speakerID))
                        .textCase(nil)
                } footer: {
                    Text(L("Updates every turn for this speaker."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
            .voxtGroupedSurface()
            .navigationTitle(L("Rename speaker"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Cancel")) { dismiss() }
                }
                ToolbarItem(placement: .confirmationAction) {
                    Button(L("Save")) {
                        let clean = draftName.trimmingCharacters(in: .whitespacesAndNewlines)
                        guard !clean.isEmpty else { return }
                        dismiss()
                        onSave(clean)
                    }
                    .fontWeight(.semibold)
                    .disabled(draftName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .accessibilityIdentifier("meeting.speaker.save")
                }
            }
        }
        .presentationDetents([.height(230)])
        .presentationDragIndicator(.visible)
    }
}

private struct RenameTarget: Identifiable {
    let speakerID: String
    let currentLabel: String
    var id: String { speakerID }
}

private struct FollowUpTurn: Identifiable, Equatable {
    let id = UUID()
    let question: String
    let answer: String
    let model: String?
}

/// Shared dual-tab **Summary | Transcript** content used by both `ResultCard` and `HistoryDetail`
/// whenever `meeting.hasMeetingView == true` or summary generation is active.
struct MeetingDualTabContent: View {
    var model: AppModel?
    let meeting: KotoMeetingSummary
    let fallbackTranscript: String
    let durationSeconds: Double
    var onHandoff: ((Feature) -> Void)?
    var onGenerateSummary: (() -> Void)?
    var onRegenerateSummary: ((AppModel.SummaryRegenerateOptions) -> Void)?
    var onSelectVersion: ((String) -> Void)?
    var onRenameSpeaker: ((String, String) -> Void)?
    var onAskFollowUp: ((String, [MeetingFollowUpMessage]) async throws -> MeetingFollowUpResult)?
    var onSend: (() -> Void)?
    var onDeleteSummary: (() -> Void)?
    var isGeneratingSummary: Bool = false
    var summaryError: String? = nil

    @State private var selectedTab: MeetingDetailTab
    private struct RegenerateSheetContext: Identifiable {
        let id = UUID()
        let model: AppModel
        let onConfirm: (AppModel.SummaryRegenerateOptions) -> Void
    }

    @State private var regenerateSheetContext: RegenerateSheetContext? = nil
    @State private var renameTarget: RenameTarget? = nil
    @State private var followUpDraft = ""
    @State private var followUpTurns: [FollowUpTurn] = []
    @State private var askingFollowUp = false
    @State private var followUpError: String? = nil
    @State private var pendingFollowUpQuestion: String? = nil
    @State private var followUpTask: Task<Void, Never>? = nil
    @State private var followUpTaskID: UUID? = nil
    @FocusState private var isFollowUpFocused: Bool
    @Environment(\.voxtTheme) private var theme

    init(
        model: AppModel? = nil,
        meeting: KotoMeetingSummary,
        fallbackTranscript: String,
        durationSeconds: Double,
        onHandoff: ((Feature) -> Void)? = nil,
        onGenerateSummary: (() -> Void)? = nil,
        onRegenerateSummary: ((AppModel.SummaryRegenerateOptions) -> Void)? = nil,
        onSelectVersion: ((String) -> Void)? = nil,
        onRenameSpeaker: ((String, String) -> Void)? = nil,
        onAskFollowUp: ((String, [MeetingFollowUpMessage]) async throws -> MeetingFollowUpResult)? = nil,
        onSend: (() -> Void)? = nil,
        onDeleteSummary: (() -> Void)? = nil,
        isGeneratingSummary: Bool = false,
        summaryError: String? = nil
    ) {
        self.model = model
        self.meeting = meeting
        self.fallbackTranscript = fallbackTranscript
        self.durationSeconds = durationSeconds
        self.onHandoff = onHandoff
        self.onGenerateSummary = onGenerateSummary
        self.onRegenerateSummary = onRegenerateSummary
        self.onSelectVersion = onSelectVersion
        self.onRenameSpeaker = onRenameSpeaker
        self.onAskFollowUp = onAskFollowUp
        self.onSend = onSend
        self.onDeleteSummary = onDeleteSummary
        self.isGeneratingSummary = isGeneratingSummary
        self.summaryError = summaryError
        let hasSummaryText = meeting.hasSummaryContent || isGeneratingSummary
        _selectedTab = State(initialValue: hasSummaryText ? .summary : .transcript)
    }

    private var hasSummaryContent: Bool {
        meeting.hasSummaryContent
    }

    private var activeVersion: KotoSummaryVersion? {
        if let activeID = meeting.activeVersionID {
            return meeting.versions.first(where: { $0.id == activeID })
        }
        return meeting.versions.last
    }

    private var hasStaleSpeakerNames: Bool {
        guard hasSummaryContent, let generatedAt = meeting.generatedAt else { return false }
        let generatedMs = Int64(generatedAt.timeIntervalSince1970 * 1000)
        return meeting.roster.bindings.values.contains { $0.confirmed && $0.updatedAtMs > generatedMs }
    }

    private var transcriptCopyText: String {
        if !meeting.segments.isEmpty {
            let formatted = KotoAdaptiveTimeline.plainTranscript(meeting.segments, roster: meeting.roster)
            if !formatted.isEmpty { return formatted }
        }
        return fallbackTranscript
    }

    private var summaryCopyText: String {
        let md = meeting.markdownSummary()
        return md.isEmpty ? fallbackTranscript : md
    }

    var body: some View {
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            VoxtSegmentedControl(
                options: [
                    VoxtSegmentOption(.summary, title: L("Summary"), accessibilityIdentifier: "meeting.tab.summary"),
                    VoxtSegmentOption(.transcript, title: L("Transcript"), accessibilityIdentifier: "meeting.tab.transcript"),
                ],
                selection: $selectedTab,
                style: .pill
            )

            if selectedTab == .summary {
                summarySection
            } else {
                transcriptSection
            }
        }
        .sheet(item: $regenerateSheetContext) { context in
            SummaryRegenerateSheet(
                model: context.model,
                initialTemplateID: activeVersion?.templateID ?? "default",
                onConfirm: context.onConfirm
            )
            .voxtThemed()
        }
        .sheet(item: $renameTarget) { target in
            SpeakerRenameSheet(speakerID: target.speakerID, currentLabel: target.currentLabel) { newName in
                onRenameSpeaker?(target.speakerID, newName)
            }
            .voxtThemed()
        }
        .onChange(of: isGeneratingSummary) { _, generating in
            if generating {
                selectedTab = .summary
            }
        }
        .onChange(of: hasSummaryContent) { oldHasContent, hasContent in
            if hasContent && !oldHasContent {
                selectedTab = .summary
            } else if !hasContent && !isGeneratingSummary {
                selectedTab = .transcript
            }
        }
        .onChange(of: followUpDraft) { _, newValue in
            if !newValue.isEmpty && followUpError != nil {
                followUpError = nil
            }
        }
        .onDisappear {
            followUpTask?.cancel()
            followUpTask = nil
            followUpTaskID = nil
            askingFollowUp = false
            pendingFollowUpQuestion = nil
        }
    }

    @ViewBuilder
    private var summarySection: some View {
        if !hasSummaryContent && !isGeneratingSummary {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp2) {
                if let err = summaryError, !err.isEmpty {
                    VoxtNotice(tone: .error, message: VoxtErrorDisplay.message(for: err))
                }
                if let onGenerateSummary {
                    Button {
                        onGenerateSummary()
                    } label: {
                        Label(L("Generate summary"), systemImage: "doc.text.magnifyingglass")
                    }
                    .buttonStyle(.voxt(.secondary, size: .compact))
                    .accessibilityIdentifier("meeting.generateSummary")
                }
            }
        } else {
            VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
                if isGeneratingSummary {
                    HStack(spacing: VoxtSpacing.sp2) {
                        ProgressView()
                            .tint(theme.colors.ink.color)
                            .controlSize(.small)
                        Text(L("Generating summary…"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                    .accessibilityIdentifier("meeting.summary.streaming")
                }

                if let err = summaryError, !err.isEmpty {
                    VoxtNotice(tone: .error, message: VoxtErrorDisplay.message(for: err))
                }

                if hasStaleSpeakerNames, !isGeneratingSummary, let onGenerateSummary {
                    HStack(spacing: 8) {
                        Text(L("Speaker names updated"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        Spacer()
                        Button(L("Refresh summary")) {
                            onGenerateSummary()
                        }
                        .font(.system(size: 12, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .padding(.horizontal, 10)
                        .padding(.vertical, 4)
                        .background(Capsule().fill(theme.colors.control.color))
                        .buttonStyle(.plain)
                        .accessibilityIdentifier("meeting.refreshSummary")
                    }
                    .padding(.horizontal, 10)
                    .padding(.vertical, 7)
                    .background(
                        RoundedRectangle(cornerRadius: 10, style: .continuous)
                            .fill(theme.colors.control.color.opacity(0.6))
                    )
                }

                if meeting.versions.count > 1, let onSelectVersion {
                    ScrollView(.horizontal, showsIndicators: false) {
                        HStack(spacing: 6) {
                            ForEach(meeting.versions) { ver in
                                let isActive = (meeting.activeVersionID ?? meeting.versions.last?.id) == ver.id
                                Button {
                                    VoxtHaptics.selection()
                                    onSelectVersion(ver.id)
                                } label: {
                                    Text(verbatim: "v\(ver.version)")
                                        .font(.system(size: 11.5, weight: isActive ? .semibold : .medium, design: .monospaced))
                                        .foregroundStyle(isActive ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                                        .padding(.horizontal, 9)
                                        .padding(.vertical, 4)
                                        .background(Capsule().fill(isActive ? theme.colors.ink.color : theme.colors.control.color))
                                }
                                .buttonStyle(.plain)
                                .accessibilityIdentifier("meeting.version.v\(ver.version)")
                            }
                        }
                    }
                }

                if !meeting.title.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    Text(meeting.title)
                        .voxtText(.cardTitle)
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                }

                if durationSeconds > 0 || meeting.speakerCount >= 2 || !(activeVersion?.modelLabel.isEmpty ?? true) {
                    HStack(spacing: 10) {
                        if durationSeconds > 0 {
                            Text(KotoTimelineFormat.timestamp(ms: Int64(durationSeconds * 1000)))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                        if meeting.speakerCount >= 2 {
                            Text(L("%d speakers", meeting.speakerCount))
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                        if let label = activeVersion?.modelLabel, !label.isEmpty {
                            Text(verbatim: label)
                                .voxtText(.caption)
                                .foregroundStyle(theme.colors.textMuted.color)
                                .lineLimit(1)
                        }
                    }
                }

                if !meeting.body.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(L("Summary"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        Text(meeting.body)
                            .voxtText(.body)
                            .foregroundStyle(theme.colors.textPrimary.color)
                            .lineLimit(nil)
                            .fixedSize(horizontal: false, vertical: true)
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .accessibilityIdentifier("meeting.summary.body")
                    }
                }

                if !meeting.takeaways.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 8) {
                        Text(L("Key takeaways"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        ForEach(Array(meeting.takeaways.enumerated()), id: \.offset) { _, point in
                            HStack(alignment: .top, spacing: 8) {
                                Circle()
                                    .fill(theme.colors.textSecondary.color)
                                    .frame(width: 4.5, height: 4.5)
                                    .padding(.top, 7)
                                Text(point)
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                    .lineLimit(nil)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                    }
                }

                if !meeting.todos.isEmpty {
                    Divider()
                    VStack(alignment: .leading, spacing: 8) {
                        Text(L("Action items"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textSecondary.color)
                        ForEach(Array(meeting.todos.enumerated()), id: \.offset) { _, todo in
                            HStack(alignment: .top, spacing: 8) {
                                Image(systemName: "square")
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .padding(.top, 3)
                                Text(todo)
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                    .lineLimit(nil)
                                    .fixedSize(horizontal: false, vertical: true)
                                    .textSelection(.enabled)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                    }
                }

                SentReceiptsRow(receipts: meeting.sentReceipts)

                if hasSummaryContent && !isGeneratingSummary {
                    Divider()
                    HStack(spacing: VoxtSpacing.sp2) {
                        ScrollView(.horizontal, showsIndicators: false) {
                            HStack(spacing: VoxtSpacing.sp2) {
                                VoxtCopyButton(title: L("Copy summary"), copiedTitle: L("Copied")) {
                                    Clipboard.copy(summaryCopyText)
                                }
                                if let model, let onRegenerateSummary {
                                    Button {
                                        VoxtHaptics.selection()
                                        regenerateSheetContext = RegenerateSheetContext(
                                            model: model,
                                            onConfirm: onRegenerateSummary
                                        )
                                    } label: {
                                        HStack(spacing: 5) {
                                            Image(systemName: "arrow.clockwise")
                                                .font(.system(size: 11.5, weight: .semibold))
                                            Text(L("Regenerate"))
                                        }
                                    }
                                    .buttonStyle(.voxt(.subtle, size: .compact))
                                    .accessibilityIdentifier("meeting.regenerate")
                                }
                                if let onSend {
                                    Button {
                                        onSend()
                                    } label: {
                                        HStack(spacing: 6) {
                                            Image(systemName: "paperplane")
                                                .font(.system(size: 12, weight: .semibold))
                                            Text(L("Send"))
                                        }
                                    }
                                    .buttonStyle(.voxt(.subtle, size: .compact))
                                    .accessibilityIdentifier("meeting.send")
                                } else {
                                    ShareLink(item: summaryCopyText) {
                                        HStack(spacing: 6) {
                                            Image(systemName: "square.and.arrow.up")
                                                .font(.system(size: 12, weight: .semibold))
                                            Text(L("Share"))
                                        }
                                    }
                                    .buttonStyle(.voxt(.subtle, size: .compact))
                                }
                            }
                        }
                        Menu {
                            ShareLink(item: summaryCopyText) {
                                Label(L("Share"), systemImage: "square.and.arrow.up")
                            }
                            if let onHandoff {
                                Button { onHandoff(.translate) } label: {
                                    Label(L("Translate"), systemImage: "globe")
                                }
                                Button { onHandoff(.rewrite) } label: {
                                    Label(L("Rewrite"), systemImage: "wand.and.stars")
                                }
                            }
                            if let onDeleteSummary {
                                Divider()
                                Button(role: .destructive) {
                                    VoxtHaptics.lightImpact()
                                    onDeleteSummary()
                                } label: {
                                    Label(L("Delete summary"), systemImage: "trash")
                                }
                                .accessibilityIdentifier("meeting.deleteSummary")
                            }
                        } label: {
                            Image(systemName: "ellipsis")
                                .font(.system(size: 13, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                                .frame(width: 34, height: 34)
                                .background(Circle().fill(theme.colors.control.color))
                                .frame(minWidth: 44, minHeight: 44)
                                .contentShape(Rectangle())
                        }
                    }

                    if onAskFollowUp != nil {
                        followUpSection
                    }
                }
            }
        }
    }

    @ViewBuilder
    private var followUpSection: some View {
        Divider()
        VStack(alignment: .leading, spacing: 10) {
            Text(L("Follow-up"))
                .voxtText(.caption)
                .foregroundStyle(theme.colors.textSecondary.color)

            ForEach(followUpTurns) { turn in
                VStack(alignment: .leading, spacing: 6) {
                    Text(turn.question)
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                    Text(turn.answer)
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .padding(.horizontal, 11)
                .padding(.vertical, 9)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(theme.colors.control.color.opacity(0.6))
                )
            }

            if let pending = pendingFollowUpQuestion, askingFollowUp {
                VStack(alignment: .leading, spacing: 6) {
                    Text(pending)
                        .font(.system(size: 13.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(nil)
                        .fixedSize(horizontal: false, vertical: true)
                    HStack(spacing: 7) {
                        ProgressView()
                            .tint(theme.colors.textSecondary.color)
                            .controlSize(.small)
                        Text(L("Thinking…"))
                            .voxtText(.callout)
                            .foregroundStyle(theme.colors.textSecondary.color)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.horizontal, 11)
                .padding(.vertical, 9)
                .background(
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .fill(theme.colors.control.color.opacity(0.6))
                )
                .accessibilityIdentifier("meeting.followup.pending")
            }

            if let followUpError, !followUpError.isEmpty {
                VoxtNotice(tone: .error, message: followUpError)
            }

            HStack(spacing: 8) {
                TextField(L("Ask about this recording…"), text: $followUpDraft, axis: .vertical)
                    .lineLimit(1...4)
                    .focused($isFollowUpFocused)
                    .voxtText(.callout)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .disabled(askingFollowUp)
                    .submitLabel(.send)
                    .onSubmit { sendFollowUp() }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 10)
                    .background(
                        RoundedRectangle(cornerRadius: 12, style: .continuous)
                            .fill(theme.colors.control.color)
                    )
                    .accessibilityIdentifier("meeting.followup.input")

                if askingFollowUp {
                    Button {
                        followUpTask?.cancel()
                        followUpTask = nil
                        followUpTaskID = nil
                        if let pending = pendingFollowUpQuestion, followUpDraft.isEmpty {
                            followUpDraft = pending
                        }
                        pendingFollowUpQuestion = nil
                        askingFollowUp = false
                    } label: {
                        Image(systemName: "stop.fill")
                            .font(.system(size: 12, weight: .bold))
                            .foregroundStyle(theme.colors.onInk.color)
                            .frame(width: 34, height: 34)
                            .background(Circle().fill(theme.colors.ink.color))
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel(L("Stop"))
                    .accessibilityIdentifier("meeting.followup.stop")
                } else {
                    let empty = followUpDraft.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                    Button {
                        sendFollowUp()
                    } label: {
                        Image(systemName: "arrow.up")
                            .font(.system(size: 13, weight: .bold))
                            .foregroundStyle(theme.colors.onInk.color)
                            .frame(width: 34, height: 34)
                            .background(Circle().fill(theme.colors.ink.color.opacity(empty ? 0.35 : 1.0)))
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .disabled(empty)
                    .accessibilityLabel(L("Ask"))
                    .accessibilityIdentifier("meeting.followup.send")
                }
            }
        }
    }

    private func sendFollowUp() {
        guard let onAskFollowUp, !askingFollowUp else { return }
        let q = followUpDraft.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !q.isEmpty else { return }
        askingFollowUp = true
        pendingFollowUpQuestion = q
        followUpError = nil
        let history = followUpTurns.flatMap { turn in
            [
                MeetingFollowUpMessage(role: "user", content: turn.question),
                MeetingFollowUpMessage(role: "assistant", content: turn.answer),
            ]
        }
        isFollowUpFocused = false
        let token = UUID()
        followUpTaskID = token
        followUpDraft = ""
        followUpTask = Task {
            defer {
                if followUpTaskID == token {
                    askingFollowUp = false
                    pendingFollowUpQuestion = nil
                    followUpTask = nil
                    followUpTaskID = nil
                }
            }
            do {
                let res = try await onAskFollowUp(q, history)
                guard !Task.isCancelled, followUpTaskID == token else { return }
                followUpTurns.append(FollowUpTurn(question: q, answer: res.answer, model: res.model))
            } catch is CancellationError {
                return
            } catch {
                guard !Task.isCancelled, followUpTaskID == token else { return }
                followUpError = VoxtErrorDisplay.message(for: error)
                followUpDraft = q
            }
        }
    }

    @ViewBuilder
    private var transcriptSection: some View {
        let showSpeakers = KotoAdaptiveTimeline.shouldShowSpeakerBadges(for: meeting.segments)
        VStack(alignment: .leading, spacing: VoxtSpacing.sp3) {
            if !meeting.notes.isEmpty {
                VStack(alignment: .leading, spacing: 6) {
                    Text(L("Marks and notes"))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                    ForEach(meeting.notes) { note in
                        HStack(spacing: 6) {
                            Image(systemName: note.kind == .bookmark ? "bookmark.fill" : "note.text")
                                .font(.system(size: 11, weight: .semibold))
                                .foregroundStyle(theme.colors.textSecondary.color)
                            Text(note.formattedTimestamp)
                                .font(.system(size: 11.5, weight: .medium, design: .monospaced))
                                .foregroundStyle(theme.colors.textMuted.color)
                            Text(note.text.isEmpty ? L("Marked moment") : note.text)
                                .voxtText(.callout)
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(
                    RoundedRectangle(cornerRadius: 10, style: .continuous)
                        .fill(theme.colors.control.color.opacity(0.6))
                )
            }

            if showSpeakers {
                HStack {
                    Text(L("%d speakers", meeting.speakerCount))
                        .voxtText(.caption)
                        .foregroundStyle(theme.colors.textSecondary.color)
                    if onRenameSpeaker != nil {
                        Spacer()
                        Text(L("Tap a speaker label to rename"))
                            .voxtText(.caption)
                            .foregroundStyle(theme.colors.textMuted.color)
                    }
                }
            }
            if !meeting.segments.isEmpty && showSpeakers {
                VStack(alignment: .leading, spacing: 12) {
                    ForEach(meeting.segments) { seg in
                        VStack(alignment: .leading, spacing: 4) {
                            HStack(spacing: 8) {
                                let label = meeting.roster.displayLabel(for: seg.speaker)
                                if onRenameSpeaker != nil {
                                    Button {
                                        VoxtHaptics.selection()
                                        renameTarget = RenameTarget(speakerID: seg.speaker, currentLabel: label)
                                    } label: {
                                        MonochromeSpeakerBadge(
                                            label: label,
                                            rank: KotoSpeakerNormalizer.rank(seg.speaker)
                                        )
                                    }
                                    .buttonStyle(.plain)
                                } else {
                                    MonochromeSpeakerBadge(
                                        label: label,
                                        rank: KotoSpeakerNormalizer.rank(seg.speaker)
                                    )
                                }
                                Text(seg.formattedTimestamp)
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textMuted.color)
                            }
                            Text(seg.displayText)
                                .voxtText(.body)
                                .foregroundStyle(theme.colors.textPrimary.color)
                                .lineLimit(nil)
                                .fixedSize(horizontal: false, vertical: true)
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                    }
                }
            } else {
                Text(transcriptCopyText)
                    .voxtText(.body)
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .lineLimit(nil)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }

            SentReceiptsRow(receipts: meeting.sentReceipts)

            Divider()
            HStack(spacing: VoxtSpacing.sp2) {
                VoxtCopyButton(title: L("Copy transcript"), copiedTitle: L("Copied")) {
                    Clipboard.copy(transcriptCopyText)
                }
                if let onSend {
                    Button {
                        onSend()
                    } label: {
                        HStack(spacing: 6) {
                            Image(systemName: "paperplane")
                                .font(.system(size: 12, weight: .semibold))
                            Text(L("Send"))
                        }
                    }
                    .buttonStyle(.voxt(.subtle, size: .compact))
                    .accessibilityIdentifier("meeting.transcript.send")
                }
                ShareLink(item: transcriptCopyText) {
                    HStack(spacing: 6) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 12, weight: .semibold))
                        Text(L("Share"))
                    }
                }
                .buttonStyle(.voxt(.subtle, size: .compact))
            }
        }
    }
}
