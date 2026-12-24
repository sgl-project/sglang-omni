import CoreImage
import CoreImage.CIFilterBuiltins
import SwiftUI
#if os(macOS)
import AppKit
#endif
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Compact, editorial monochrome insights card on the idle Voice screen showing real
/// speaking milestones + 1-tap sharing (poster PNG with QR code or plain text).
struct VoiceInsightsCard: View {
    let entries: [HistoryEntry]
    let language: String
    let insights: VoiceInsights
    let compact: Bool
    @Environment(\.voxtTheme) private var theme
    @State private var showShareSheet = false

    init(entries: [HistoryEntry], language: String, insights: VoiceInsights? = nil, compact: Bool = false) {
        self.entries = entries
        self.language = language
        self.insights = insights ?? VoiceInsights.summarize(entries)
        self.compact = compact
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                HStack(spacing: 6) {
                    Image(systemName: "waveform.path.ecg")
                        .font(.system(size: 11.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                    Text(L("Your voice snapshot"))
                        .font(.system(size: 12.5, weight: .semibold))
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
                Spacer()
                Button {
                    VoxtHaptics.lightImpact()
                    showShareSheet = true
                } label: {
                    HStack(spacing: 4) {
                        Image(systemName: "square.and.arrow.up")
                            .font(.system(size: 11.5, weight: .semibold))
                        Text(L("Share"))
                            .font(.system(size: 12.5, weight: .semibold))
                    }
                    .foregroundStyle(theme.colors.textPrimary.color)
                    .padding(.horizontal, 10)
                    .padding(.vertical, 5)
                    .background(Capsule().fill(theme.colors.groupedCanvas.color))
                }
                .buttonStyle(.plain)
            }

            HStack(alignment: .lastTextBaseline, spacing: 18) {
                statBlock(
                    value: Self.formattedWordCount(insights.totalWordsOrChars, language: language),
                    label: L("Words spoken")
                )
                statBlock(
                    value: Self.formattedDuration(insights.totalSeconds, language: language),
                    label: L("Speaking time")
                )
                if insights.estimatedMinutesSaved >= 1 {
                    statBlock(
                        value: Self.formattedMinutesSaved(insights.estimatedMinutesSaved, language: language),
                        label: L("Time saved")
                    )
                } else {
                    statBlock(
                        value: "\(insights.totalSessions)",
                        label: L("Sessions")
                    )
                }
            }

            if !compact {
                let highlights = highlightStrings
                if !highlights.isEmpty {
                    VStack(alignment: .leading, spacing: 6) {
                        ForEach(highlights, id: \.self) { item in
                            HStack(spacing: 6) {
                                Circle()
                                    .fill(theme.colors.textMuted.color)
                                    .frame(width: 4, height: 4)
                                Text(item)
                                    .font(.system(size: 12, weight: .medium))
                                    .foregroundStyle(theme.colors.textSecondary.color)
                                    .lineLimit(1)
                                    .minimumScaleFactor(0.88)
                            }
                        }
                    }
                    .padding(.top, 2)
                }
            }
        }
        .padding(compact ? 14 : 16)
        .background(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .fill(theme.colors.elevatedCard.color)
        )
        .overlay(
            RoundedRectangle(cornerRadius: 16, style: .continuous)
                .strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
        )
        .contentShape(RoundedRectangle(cornerRadius: 16, style: .continuous))
        .onTapGesture {
            guard compact else { return }
            VoxtHaptics.lightImpact()
            showShareSheet = true
        }
        .sheet(isPresented: $showShareSheet) {
            VoiceInsightsShareSheet(
                insights: insights,
                highlights: highlightStrings,
                durationText: Self.formattedDuration(insights.totalSeconds, language: language),
                wordsText: Self.formattedWordCount(insights.totalWordsOrChars, language: language),
                savedText: insights.estimatedMinutesSaved >= 1
                    ? Self.formattedMinutesSaved(insights.estimatedMinutesSaved, language: language)
                    : nil,
                shareSummaryText: plainShareText
            )
            .voxtThemed()
        }
    }

    private func statBlock(value: String, label: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value)
                .font(.system(size: 20, weight: .semibold, design: .rounded).monospacedDigit())
                .foregroundStyle(theme.colors.textPrimary.color)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(label)
                .font(.system(size: 11.5, weight: .medium))
                .foregroundStyle(theme.colors.textMuted.color)
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private var highlightStrings: [String] {
        var out: [String] = []
        if let mult = insights.speedMultiplier {
            out.append(L("%.1fx faster than mobile typing", mult))
        }
        if insights.noisyRescues > 0 {
            out.append(L("Clear pickup in noisy places %d times", insights.noisyRescues))
        }
        if insights.whisperSessions > 0 {
            out.append(L("Soft whisper captured %d times", insights.whisperSessions))
        }
        if insights.longestSeconds >= 15 {
            out.append(L("Longest continuous thought: %d s", Int(insights.longestSeconds.rounded())))
        }
        return Array(out.prefix(3))
    }

    private var plainShareText: String {
        var lines: [String] = [
            L("My Voxt voice snapshot: %@ words in %@", Self.formattedNumber(insights.totalWordsOrChars), Self.formattedDuration(insights.totalSeconds, language: language)),
        ]
        if insights.estimatedMinutesSaved >= 1 {
            lines.append(L("Estimated typing time saved: %@", Self.formattedMinutesSaved(insights.estimatedMinutesSaved, language: language)))
        }
        for h in highlightStrings {
            lines.append("• " + h)
        }
        lines.append(VoiceInsights.shareWebsiteURL.absoluteString)
        return lines.joined(separator: "\n")
    }

    private static let numberFormatterLock = NSLock()
    nonisolated(unsafe) private static let decimalNumberFormatter: NumberFormatter = {
        let fmt = NumberFormatter()
        fmt.numberStyle = .decimal
        return fmt
    }()

    static func formattedNumber(_ n: Int) -> String {
        numberFormatterLock.withLock {
            decimalNumberFormatter.string(from: NSNumber(value: n)) ?? "\(n)"
        }
    }

    /// Formats total spoken words/characters with an explicit unit in CJK locales (`22,179 字`)
    /// while staying clean under `"Words spoken"` in English (`22,179`).
    static func formattedWordCount(_ n: Int, language: String) -> String {
        let num = formattedNumber(n)
        return L("%@", language: language, num)
    }

    /// Unifies speaking-time and saved-time duration units: `< 60 min` stays in minutes (`42 分钟`),
    /// `>= 60 min` switches to hours + minutes (`7 小时 36 分` / `7 h 36 m`).
    static func formattedMinutesSaved(_ minutes: Int, language: String) -> String {
        let total = max(0, minutes)
        if total < 60 {
            return L("%d min", language: language, total)
        }
        let hrs = total / 60
        let remMins = total % 60
        if remMins > 0 {
            return L("%d h %d m", language: language, hrs, remMins)
        }
        return L("%d h", language: language, hrs)
    }

    static func formattedDuration(_ seconds: Double, language: String) -> String {
        let total = max(0, Int(seconds.rounded()))
        if total < 60 {
            return L("%d s", language: language, total)
        }
        let mins = total / 60
        let rem = total % 60
        if mins < 60 {
            return rem > 0
                ? L("%d m %d s", language: language, mins, rem)
                : L("%d min", language: language, mins)
        }
        let hrs = mins / 60
        let remMins = mins % 60
        return remMins > 0
            ? L("%d h %d m", language: language, hrs, remMins)
            : L("%d h", language: language, hrs)
    }
}

/// Share sheet offering both a monochrome QR-coded poster image (PNG) and plain text.
private struct VoiceInsightsShareSheet: View {
    let insights: VoiceInsights
    let highlights: [String]
    let durationText: String
    let wordsText: String
    let savedText: String?
    let shareSummaryText: String

    @Environment(\.dismiss) private var dismiss
    @Environment(\.voxtTheme) private var theme
    @State private var posterURL: URL?

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(spacing: 18) {
                    posterCard
                        .clipShape(RoundedRectangle(cornerRadius: 22, style: .continuous))
                        .shadow(color: .black.opacity(0.18), radius: 18, y: 8)

                    VStack(spacing: 10) {
                        if let posterURL {
                            ShareLink(item: posterURL) {
                                Label(L("Share poster image"), systemImage: "photo")
                                    .frame(maxWidth: .infinity)
                            }
                            .buttonStyle(.voxt(.primary, fullWidth: true))
                        }

                        ShareLink(item: shareSummaryText) {
                            Label(L("Share as text"), systemImage: "doc.plaintext")
                                .frame(maxWidth: .infinity)
                        }
                        .buttonStyle(.voxt(.secondary, fullWidth: true))
                    }
                }
                .padding(20)
                .voxtReadableColumn(maxWidth: 460)
            }
            .background(theme.colors.groupedCanvas.color.ignoresSafeArea())
            .navigationTitle(L("Share voice snapshot"))
            .inlineTitle()
            .toolbar {
                ToolbarItem(placement: .cancellationAction) {
                    Button(L("Done")) { dismiss() }
                }
            }
            .task {
                posterURL = renderPosterPNG()
            }
        }
    }

    private var posterCard: some View {
        VoiceInsightsPosterCard(
            wordsText: wordsText,
            durationText: durationText,
            savedText: savedText,
            sessions: insights.totalSessions,
            highlights: highlights
        )
    }

    @MainActor
    private func renderPosterPNG() -> URL? {
        let renderer = ImageRenderer(content: posterCard.frame(width: 360))
        renderer.scale = 3.0
        #if os(iOS)
        guard let image = renderer.uiImage, let data = image.pngData() else { return nil }
        #else
        guard let cg = renderer.cgImage else { return nil }
        let rep = NSBitmapImageRep(cgImage: cg)
        guard let data = rep.representation(using: .png, properties: [:]) else { return nil }
        #endif
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-voice-snapshot.png")
        do {
            try data.write(to: url, options: .atomic)
            return url
        } catch {
            return nil
        }
    }
}

/// Editorial monochrome share poster with crisp QR code pointing to `voxt-mobile.jingtao.io`.
struct VoiceInsightsPosterCard: View {
    let wordsText: String
    let durationText: String
    let savedText: String?
    let sessions: Int
    let highlights: [String]

    var body: some View {
        VStack(alignment: .leading, spacing: 20) {
            HStack {
                Text(verbatim: "VOXT")
                    .font(.system(size: 13, weight: .bold, design: .rounded))
                    .tracking(2.2)
                    .foregroundStyle(.white)
                Spacer()
                Text(L("Voice Snapshot"))
                    .font(.system(size: 11.5, weight: .medium))
                    .foregroundStyle(.white.opacity(0.6))
            }

            VStack(alignment: .leading, spacing: 4) {
                Text(wordsText)
                    .font(.system(size: 46, weight: .bold, design: .rounded).monospacedDigit())
                    .foregroundStyle(.white)
                    .lineLimit(1)
                    .minimumScaleFactor(0.6)
                Text(L("Words spoken with Voxt"))
                    .font(.system(size: 14, weight: .medium))
                    .foregroundStyle(.white.opacity(0.72))
            }

            HStack(spacing: 14) {
                posterMetric(value: durationText, label: L("Speaking time"))
                if let savedText {
                    posterMetric(value: savedText, label: L("Time saved"))
                }
                posterMetric(value: "\(sessions)", label: L("Sessions"))
            }

            if !highlights.isEmpty {
                VStack(alignment: .leading, spacing: 8) {
                    ForEach(highlights, id: \.self) { line in
                        HStack(spacing: 8) {
                            Image(systemName: "sparkle")
                                .font(.system(size: 10, weight: .semibold))
                                .foregroundStyle(.white.opacity(0.85))
                            Text(line)
                                .font(.system(size: 13, weight: .medium))
                                .foregroundStyle(.white.opacity(0.9))
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .padding(14)
                .frame(maxWidth: .infinity, alignment: .leading)
                .background(
                    RoundedRectangle(cornerRadius: 14, style: .continuous)
                        .fill(.white.opacity(0.08))
                )
            }

            Divider()
                .overlay(.white.opacity(0.16))

            HStack(spacing: 14) {
                VStack(alignment: .leading, spacing: 4) {
                    Text(L("Speak naturally. Ready to send."))
                        .font(.system(size: 13, weight: .semibold))
                        .foregroundStyle(.white)
                    Text(VoiceInsights.shareWebsiteDisplay)
                        .font(.system(size: 12, weight: .medium, design: .monospaced))
                        .foregroundStyle(.white.opacity(0.68))
                }
                Spacer()
                if let qr = QRCodeImage.make(for: VoiceInsights.shareWebsiteURL.absoluteString) {
                    qr
                        .interpolation(.none)
                        .resizable()
                        .scaledToFit()
                        .frame(width: 64, height: 64)
                        .padding(6)
                        .background(RoundedRectangle(cornerRadius: 10, style: .continuous).fill(.white))
                }
            }
        }
        .padding(24)
        .background(
            LinearGradient(
                colors: [Color(white: 0.08), Color(white: 0.14)],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
        )
    }

    private func posterMetric(value: String, label: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(value)
                .font(.system(size: 17, weight: .semibold, design: .rounded).monospacedDigit())
                .foregroundStyle(.white)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(label)
                .font(.system(size: 11, weight: .medium))
                .foregroundStyle(.white.opacity(0.6))
                .lineLimit(1)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private enum QRCodeImage {
    private static let context = CIContext()

    static func make(for string: String) -> Image? {
        let filter = CIFilter.qrCodeGenerator()
        filter.message = Data(string.utf8)
        filter.correctionLevel = "M"
        guard let output = filter.outputImage else { return nil }
        let scaled = output.transformed(by: CGAffineTransform(scaleX: 8, y: 8))
        guard let cg = context.createCGImage(scaled, from: scaled.extent) else { return nil }
        #if os(iOS)
        return Image(uiImage: UIImage(cgImage: cg))
        #else
        return Image(nsImage: NSImage(cgImage: cg, size: NSSize(width: cg.width, height: cg.height)))
        #endif
    }
}
