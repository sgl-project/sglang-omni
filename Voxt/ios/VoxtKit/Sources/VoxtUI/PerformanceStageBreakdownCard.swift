import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Unified pure-value presentation model powering both single-entry History detail cards
/// and aggregated Performance & Diagnostics summary cards with zero structural divergence.
struct PerformanceStageBreakdownPresentation: Equatable {
    struct FooterChip: Equatable, Identifiable {
        let id: String
        let prefix: String?
        let value: String
    }

    let headerLabel: String
    let totalMs: Int
    let badgeText: String?
    let breakdown: PerformanceStageBreakdown
    let footerChips: [FooterChip]

    /// Single-entry History detail factory.
    init(metrics: HistoryPerformanceMetrics) {
        self.headerLabel = L("Total")
        self.totalMs = max(0, metrics.totalMs)
        self.badgeText = metrics.path
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .flatMap { $0.isEmpty ? nil : Self.localizedPathLabel($0) }

        if let existing = metrics.breakdown {
            self.breakdown = existing
        } else {
            let inferredKind: PerformancePathKind = {
                let engine = (metrics.speechEngine ?? "").lowercased()
                if engine.contains("qwen3-asr") || engine.contains("apple speech") || engine.contains("ane") {
                    return .local
                }
                return .remote
            }()
            self.breakdown = PerformanceStageBreakdown(
                pathKind: inferredKind,
                dspEngine: metrics.dspMs != nil ? (inferredKind == .local ? "go_rnnoise" : "swift_hpf_norm") : nil,
                dspMs: metrics.dspMs,
                asrMs: metrics.asrMs,
                llmMs: metrics.llmMs,
                tokPerSec: metrics.tokPerSec,
                rtf: metrics.rtf
            )
        }

        var chips: [FooterChip] = []
        if let engine = metrics.speechEngine?.trimmingCharacters(in: .whitespacesAndNewlines), !engine.isEmpty {
            chips.append(FooterChip(id: "asr:\(engine)", prefix: "ASR", value: engine))
        }
        let llmName: String? = {
            if let model = metrics.llmModel?.trimmingCharacters(in: .whitespacesAndNewlines), !model.isEmpty {
                return model
            }
            if let provider = metrics.llmProvider?.trimmingCharacters(in: .whitespacesAndNewlines), !provider.isEmpty {
                return provider
            }
            return nil
        }()
        if let llmName {
            chips.append(FooterChip(id: "llm:\(llmName)", prefix: "LLM", value: llmName))
        }
        if metrics.headStart == "hit" {
            chips.append(FooterChip(id: "tag:headstart", prefix: nil, value: L("Head start")))
        }
        if let tps = metrics.tokPerSec, tps > 0 {
            chips.append(FooterChip(id: "tag:tps", prefix: nil, value: String(format: "%.1f tok/s", tps)))
        }
        if let rtf = metrics.rtf, rtf > 0 {
            chips.append(FooterChip(id: "tag:rtf", prefix: nil, value: String(format: "RTF %.2f", rtf)))
        }
        if let chunks = metrics.chunks, chunks > 1 {
            chips.append(FooterChip(id: "tag:chunks", prefix: nil, value: L("%d chunks", chunks)))
        }
        if self.breakdown.asrColdLoad == true {
            chips.append(FooterChip(id: "tag:coldload", prefix: nil, value: L("Cold load")))
        }
        self.footerChips = chips
    }

    /// Aggregated Performance & Diagnostics window summary factory.
    init(aggregated: PerformanceAggregatedBreakdown) {
        self.headerLabel = Self.localizedStatLabel(aggregated.statMode)
        self.totalMs = max(0, aggregated.totalMs)
        self.badgeText = aggregated.pathKind == .remote
            ? L("Remote (%d)", aggregated.runCount)
            : L("On-device (%d)", aggregated.runCount)
        self.breakdown = aggregated.breakdown

        var chips: [FooterChip] = []
        if let avg = aggregated.avgTotalMs {
            chips.append(FooterChip(id: "agg:avg", prefix: L("Avg"), value: HistoryPerformanceFormatter.formatDuration(ms: avg)))
        }
        if aggregated.errorCount > 0 {
            chips.append(FooterChip(
                id: "agg:errors",
                prefix: nil,
                value: String(format: L("%.1f%% errors"), aggregated.errorRate * 100.0)
            ))
        }
        if aggregated.coldLoadCount > 0 {
            chips.append(FooterChip(id: "agg:cold", prefix: nil, value: L("%d cold loads", aggregated.coldLoadCount)))
        }
        if let tps = aggregated.avgTokPerSec, tps > 0 {
            chips.append(FooterChip(id: "agg:tps", prefix: nil, value: String(format: "%.1f tok/s", tps)))
        }
        self.footerChips = chips
    }

    private static func localizedStatLabel(_ mode: PerformanceStatMode) -> String {
        switch mode {
        case .avg:
            return L("Avg")
        case .percentile(50):
            return L("Typical P50")
        case .percentile(95):
            return L("Slow P95")
        case .percentile(let p):
            return "P\(min(max(p, 50), 99))"
        }
    }

    private static func localizedPathLabel(_ raw: String) -> String {
        switch raw {
        case "keyboard_direct": return L("In-keyboard")
        case "stream": return L("Streaming")
        case "batch": return L("Standard")
        case "rerun", "retry": return L("Retry")
        case "llm_rerun": return L("Re-clean")
        case "use_raw": return L("Raw")
        default: return raw
        }
    }
}

/// Single pure-monochrome timing breakdown card shared identically between
/// `HistoryDetail` (single run) and `DeveloperTelemetryView` (window summary).
struct PerformanceStageBreakdownCard: View {
    let presentation: PerformanceStageBreakdownPresentation
    @State private var expandedASR = false
    @State private var expandedLLM = false
    @Environment(\.voxtTheme) private var theme

    private var breakdown: PerformanceStageBreakdown { presentation.breakdown }

    private var stageSum: Int {
        max(1, (breakdown.dspMs ?? 0) + (breakdown.asrMs ?? 0) + (breakdown.llmMs ?? 0))
    }

    private var peakMs: Int {
        max(breakdown.dspMs ?? 0, max(breakdown.asrMs ?? 0, breakdown.llmMs ?? 0))
    }

    private var dspSubtitle: String? {
        guard breakdown.dspMs != nil else { return nil }
        switch breakdown.dspEngine {
        case "swift_hpf_norm":
            return L("100Hz high-pass + gain norm (Swift)")
        case "go_rnnoise":
            return L("RNNoise denoise (Go local)")
        default:
            return nil
        }
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .firstTextBaseline) {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text(presentation.headerLabel)
                        .font(.system(size: 12, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                    Text(HistoryPerformanceFormatter.formatDuration(ms: presentation.totalMs))
                        .font(.system(size: 21, weight: .bold, design: .monospaced))
                        .foregroundStyle(theme.colors.ink.color)
                        .monospacedDigit()
                }
                Spacer(minLength: 8)
                if let badge = presentation.badgeText, !badge.isEmpty {
                    Text(badge)
                        .font(.system(size: 11, weight: .medium))
                        .foregroundStyle(theme.colors.textSecondary.color)
                        .padding(.horizontal, 9)
                        .padding(.vertical, 3)
                        .background(Capsule().fill(theme.colors.control.color))
                }
            }

            VStack(spacing: 10) {
                stageRow(
                    label: "DSP",
                    subtitle: dspSubtitle,
                    ms: breakdown.dspMs,
                    emptyText: L("Off"),
                    subStages: [],
                    isExpanded: false,
                    onToggle: nil
                )

                stageRow(
                    label: "ASR",
                    subtitle: nil,
                    ms: breakdown.asrMs,
                    emptyText: L("Off"),
                    subStages: breakdown.asrSubStages,
                    isExpanded: expandedASR,
                    onToggle: breakdown.asrSubStages.isEmpty ? nil : {
                        withAnimation(.easeInOut(duration: 0.16)) { expandedASR.toggle() }
                    }
                )

                stageRow(
                    label: "LLM",
                    subtitle: nil,
                    ms: breakdown.llmMs,
                    emptyText: L("Off"),
                    subStages: breakdown.llmSubStages,
                    isExpanded: expandedLLM,
                    onToggle: breakdown.llmSubStages.isEmpty ? nil : {
                        withAnimation(.easeInOut(duration: 0.16)) { expandedLLM.toggle() }
                    }
                )
            }

            if !presentation.footerChips.isEmpty {
                Divider()
                    .overlay(theme.colors.divider.color)

                WrappingChipsRow(chips: presentation.footerChips)
            }
        }
        .padding(.vertical, 4)
    }

    @ViewBuilder
    private func stageRow(
        label: String,
        subtitle: String?,
        ms: Int?,
        emptyText: String,
        subStages: [PerformanceSubStageMetric],
        isExpanded: Bool,
        onToggle: (() -> Void)?
    ) -> some View {
        let value = ms ?? 0
        let ratio = ms != nil ? CGFloat(max(0, value)) / CGFloat(stageSum) : 0
        let isPeak = value > 0 && value == peakMs
        let pctText = ms != nil ? "\(Int((ratio * 100).rounded()))%" : ""

        VStack(alignment: .leading, spacing: 6) {
            let rowContent = VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 10) {
                    HStack(spacing: 4) {
                        Text(label)
                            .font(.system(size: 11.5, weight: .semibold))
                            .foregroundStyle(isPeak ? theme.colors.ink.color : theme.colors.textSecondary.color)
                            .lineLimit(1)
                        if onToggle != nil {
                            Image(systemName: isExpanded ? "chevron.down" : "chevron.right")
                                .font(.system(size: 9, weight: .semibold))
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                    }
                    .frame(width: 46, alignment: .leading)

                    GeometryReader { geo in
                        let trackW = max(geo.size.width, 1)
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(theme.colors.control.color)
                            if value > 0 {
                                Capsule()
                                    .fill(isPeak ? theme.colors.ink.color : theme.colors.textSecondary.color.opacity(0.45))
                                    .frame(width: min(trackW, max(6, trackW * ratio)))
                            }
                        }
                    }
                    .frame(height: 6)

                    Text(ms.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? emptyText)
                        .font(.system(size: 13, weight: isPeak ? .bold : .medium, design: .monospaced))
                        .foregroundStyle(ms == nil ? theme.colors.textMuted.color : (isPeak ? theme.colors.ink.color : theme.colors.textPrimary.color))
                        .monospacedDigit()
                        .frame(width: 54, alignment: .trailing)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)

                    Text(pctText)
                        .font(.system(size: 11, weight: isPeak ? .semibold : .medium, design: .monospaced))
                        .foregroundStyle(isPeak ? theme.colors.textSecondary.color : theme.colors.textMuted.color)
                        .monospacedDigit()
                        .frame(width: 34, alignment: .trailing)
                        .lineLimit(1)
                }

                if let subtitle, !subtitle.isEmpty {
                    Text(subtitle)
                        .font(.system(size: 10.5))
                        .foregroundStyle(theme.colors.textMuted.color)
                        .padding(.leading, 56)
                }
            }

            if let onToggle {
                Button(action: onToggle) {
                    rowContent
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("performance.stage.\(label.lowercased())")
            } else {
                rowContent
            }

            if isExpanded, !subStages.isEmpty {
                subStageWaterfall(subStages)
                    .padding(.leading, 14)
                    .padding(.top, 2)
            }
        }
    }

    private func subStageWaterfall(_ subStages: [PerformanceSubStageMetric]) -> some View {
        let subSum = max(1, subStages.reduce(0) { $0 + $1.ms })
        let subPeak = subStages.map(\.ms).max() ?? 0
        return VStack(spacing: 6) {
            ForEach(subStages) { item in
                let isDominant = item.ms > 0 && item.ms == subPeak
                let ratio = CGFloat(max(0, item.ms)) / CGFloat(subSum)
                HStack(spacing: 8) {
                    Text(Self.localizedSubStageTitle(item.kind))
                        .font(.system(size: 11, weight: isDominant ? .semibold : .regular))
                        .foregroundStyle(isDominant ? theme.colors.textPrimary.color : theme.colors.textSecondary.color)
                        .frame(width: 96, alignment: .leading)
                        .lineLimit(1)
                        .minimumScaleFactor(0.85)

                    GeometryReader { geo in
                        let trackW = max(geo.size.width, 1)
                        ZStack(alignment: .leading) {
                            Capsule()
                                .fill(theme.colors.control.color)
                            if item.ms > 0 {
                                Capsule()
                                    .fill(isDominant ? theme.colors.ink.color.opacity(0.85) : theme.colors.textSecondary.color.opacity(0.35))
                                    .frame(width: min(trackW, max(4, trackW * ratio)))
                            }
                        }
                    }
                    .frame(height: 4)

                    Text(Self.subStageValueText(item))
                        .font(.system(size: 11, weight: isDominant ? .semibold : .regular, design: .monospaced))
                        .foregroundStyle(isDominant ? theme.colors.textPrimary.color : theme.colors.textSecondary.color)
                        .monospacedDigit()
                        .frame(width: 60, alignment: .trailing)
                        .lineLimit(1)
                        .minimumScaleFactor(0.8)
                }
            }
        }
    }

    private static func subStageValueText(_ item: PerformanceSubStageMetric) -> String {
        if item.ms == 0, item.state == "reused" {
            return L("Reused")
        }
        if item.ms == 0, item.state == "warm" {
            return L("Warm")
        }
        return HistoryPerformanceFormatter.formatDuration(ms: item.ms)
    }

    private static func localizedSubStageTitle(_ kind: PerformanceSubStageKind) -> String {
        switch kind {
        case .encode: return L("Encode")
        case .asrConnect, .llmConnect: return L("Connect")
        case .asrUpload: return L("Upload")
        case .asrServerWait: return L("Server wait")
        case .asrReceive: return L("Receive")
        case .asrLoad: return L("Load model")
        case .asrAcousticEncode: return L("Acoustic encode")
        case .asrPrefill, .llmPrefill: return L("Prefill")
        case .asrDecode, .llmDecode: return L("Decode")
        case .llmFirstToken: return L("First token")
        case .llmStream: return L("Stream")
        case .llmSwapLoad: return L("Swap load")
        }
    }
}

private struct WrappingChipsRow: View {
    let chips: [PerformanceStageBreakdownPresentation.FooterChip]
    @Environment(\.voxtTheme) private var theme

    var body: some View {
        ChipFlowLayout(horizontalSpacing: 6, verticalSpacing: 6) {
            ForEach(chips) { chip in
                HStack(spacing: 5) {
                    if let prefix = chip.prefix, !prefix.isEmpty {
                        Text(prefix)
                            .font(.system(size: 10, weight: .semibold))
                            .foregroundStyle(theme.colors.textMuted.color)
                    }
                    Text(verbatim: chip.value)
                        .font(.system(size: 11, weight: .medium, design: .monospaced))
                        .foregroundStyle(theme.colors.textPrimary.color)
                        .lineLimit(1)
                }
                .padding(.horizontal, 9)
                .padding(.vertical, 4)
                .background(Capsule().fill(theme.colors.control.color))
                .overlay(
                    Capsule().strokeBorder(theme.colors.divider.color, lineWidth: VoxtBorder.hairline)
                )
            }
        }
    }
}

private struct ChipFlowLayout: Layout {
    let horizontalSpacing: CGFloat
    let verticalSpacing: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? .greatestFiniteMagnitude
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        var totalWidth: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > 0, x + size.width > maxWidth {
                x = 0
                y += rowHeight + verticalSpacing
                rowHeight = 0
            }
            rowHeight = max(rowHeight, size.height)
            x += size.width + horizontalSpacing
            totalWidth = max(totalWidth, x - horizontalSpacing)
        }
        return CGSize(width: min(maxWidth, totalWidth), height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0

        for subview in subviews {
            let size = subview.sizeThatFits(.unspecified)
            if x > bounds.minX, x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + verticalSpacing
                rowHeight = 0
            }
            subview.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            rowHeight = max(rowHeight, size.height)
            x += size.width + horizontalSpacing
        }
    }
}
