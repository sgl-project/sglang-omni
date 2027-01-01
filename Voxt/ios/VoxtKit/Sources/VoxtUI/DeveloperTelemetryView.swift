import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Minimal monochrome Performance & Diagnostics view driven by a single source of truth
/// (`windowRuns`, `selectedWindow`, `selectedStat`). Full per-run traces stay on-device
/// and export via the parent Diagnostics settings screen (`performance_metrics.json`).
struct DeveloperTelemetryView: View {
    @ObservedObject var model: AppModel
    @State private var selectedWindow: TelemetryTimeWindow = .hour24
    @State private var selectedStat: PerformanceStatMode = .percentile(50)
    @State private var windowRuns: [DiagnosticsStore.TelemetryRun] = []
    @Environment(\.dismiss) private var dismiss
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.voxtTheme) private var theme

    enum EnergySummaryKind: Equatable {
        case energyMJ
        case unpluggedBatteryDrain
    }

    static func energySummaryRow(
        for data: TelemetrySummary,
        localize: ((String) -> String)? = nil,
        localizeAvgMJ: ((Int) -> String)? = nil
    ) -> (kind: EnergySummaryKind, title: String, value: String)? {
        if data.energySampleCount > 0 {
            var value = data.totalEnergyMJ >= 1000
                ? String(format: "%.1f J", Double(data.totalEnergyMJ) / 1000.0)
                : "\(data.totalEnergyMJ) mJ"
            if let avg = data.avgEnergyMJ {
                value += localizeAvgMJ?(avg) ?? L(" (avg %d mJ / run)", avg)
            }
            return (.energyMJ, localize?("Energy") ?? L("Energy"), value)
        }
        if data.totalUnpluggedBatteryDrainPct > 0 {
            let v = data.totalUnpluggedBatteryDrainPct
            let formatted = abs(v - v.rounded()) < 0.05
                ? String(format: "%.0f%%", v)
                : String(format: "%.1f%%", v)
            return (.unpluggedBatteryDrain, localize?("Unplugged battery drain") ?? L("Unplugged battery drain"), formatted)
        }
        return nil
    }

    static let displayWindows: [TelemetryTimeWindow] = [.hour1, .hour24, .day3, .day7]
    private static let displayStats: [PerformanceStatMode] = [.percentile(50), .percentile(95)]

    var body: some View {
        let data = TelemetryAnalytics.summarize(runs: windowRuns, window: selectedWindow)
        let breakdownCards: [PerformanceAggregatedBreakdown] = [PerformancePathKind.remote, .local]
            .compactMap {
                TelemetryAnalytics.aggregateBreakdown(
                    runs: windowRuns,
                    window: selectedWindow,
                    pathKind: $0,
                    stat: selectedStat
                )
            }
            .sorted { $0.runCount > $1.runCount }
        let sortedProviders = data.providerBreakdown.sorted {
            let lhs = providerLatency($0) ?? -1
            let rhs = providerLatency($1) ?? -1
            if lhs != rhs { return lhs > rhs }
            return $0.count > $1.count
        }
        let severeThermalCount = (data.thermalCounts["serious"] ?? 0) + (data.thermalCounts["critical"] ?? 0)

        Form {
            Section {
                windowPicker
                    .listRowInsets(EdgeInsets(top: 6, leading: 12, bottom: 6, trailing: 12))
                    .listRowBackground(Color.clear)
            }

            if data.totalRuns == 0 {
                Section {
                    VoxtEmptyState(
                        symbol: "chart.bar",
                        title: L("No dictations recorded in this window."),
                        message: L("Stats stay strictly on this iPhone and never upload. Finish a dictation to see stage latency, request failures, and peak memory.")
                    )
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 12)
                    .listRowBackground(Color.clear)
                }
            } else {
                Section {
                    VoxtSettingRow(title: L("Total runs"), value: "\(data.totalRuns)")
                    VoxtSettingRow(
                        title: L("Typical / Slow tail"),
                        value: latencyPair(p50: data.p50TotalMs, p95: data.p95TotalMs)
                    )
                    VoxtSettingRow(
                        title: L("Request failures"),
                        value: String(format: "%.1f%% (%d)", data.errorRate * 100.0, data.errorCount)
                    )
                    if let maxPeak = data.maxPeakMB, maxPeak > 0 {
                        VoxtSettingRow(title: L("Peak RAM"), value: String(format: "%.0f MB", maxPeak))
                    }
                    if let energyRow = Self.energySummaryRow(
                        for: data,
                        localize: { L($0) },
                        localizeAvgMJ: { L(" (avg %d mJ / run)", $0) }
                    ) {
                        VoxtSettingRow(title: energyRow.title, value: energyRow.value)
                            .accessibilityIdentifier("performance.energyRow")
                    }
                    if data.coldLoadCount > 0 {
                        VoxtSettingRow(title: L("Cold loads"), value: "\(data.coldLoadCount)")
                    }
                    if severeThermalCount > 0 {
                        VoxtSettingRow(title: L("Thermal warning"), value: "\(severeThermalCount)")
                    }
                } header: {
                    VoxtSectionHeader(L("Summary"))
                        .textCase(nil)
                }

                if !breakdownCards.isEmpty {
                    Section {
                        statPicker
                            .listRowInsets(EdgeInsets(top: 6, leading: 12, bottom: 6, trailing: 12))

                        ForEach(breakdownCards, id: \.pathKind) { aggregated in
                            PerformanceStageBreakdownCard(
                                presentation: PerformanceStageBreakdownPresentation(aggregated: aggregated)
                            )
                        }
                    } header: {
                        VoxtSectionHeader(L("Stage breakdown"))
                            .textCase(nil)
                    }
                }

                if !sortedProviders.isEmpty {
                    Section {
                        ForEach(sortedProviders) { row in
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text(verbatim: row.provider)
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    VoxtBadge(row.role == "speech" ? L("Speech") : L("Language"))
                                    Spacer()
                                    Text(providerLatency(row).map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "-")
                                        .font(.system(size: 13, weight: .semibold, design: .monospaced))
                                        .foregroundStyle(theme.colors.ink.color)
                                        .monospacedDigit()
                                }
                                Text(providerDetail(count: row.count, errorRate: row.errorRate))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            .padding(.vertical, 2)
                        }
                    } header: {
                        VoxtSectionHeader(L("By provider and API"))
                            .textCase(nil)
                    }
                }

                Section {
                    Button {
                        dismiss()
                    } label: {
                        HStack(spacing: VoxtSpacing.sp2) {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(L("Go to export settings"))
                                    .voxtText(.body)
                                    .foregroundStyle(theme.colors.textPrimary.color)
                                Text(L("Choose time range and privacy options before exporting"))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            Spacer()
                            Image(systemName: "chevron.right")
                                .font(.system(size: 12, weight: .semibold))
                                .foregroundStyle(theme.colors.textMuted.color)
                        }
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .accessibilityIdentifier("performance.openExportSettings")
                } footer: {
                    Text(L("Full P50 to P99 metrics and raw per-run breakdowns stay on this iPhone and export inside diagnostics ZIP as performance_metrics.json."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Performance & diagnostics"))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear { reload() }
        .onChange(of: selectedWindow) { _, _ in reload() }
        .onChange(of: scenePhase) { _, phase in
            if phase == .active { reload() }
        }
        .onChange(of: model.historyTotalCount) { _, _ in reload() }
        .refreshable { reload() }
    }

    private var windowPicker: some View {
        HStack(spacing: VoxtSpacing.sp2) {
            ForEach(Self.displayWindows) { window in
                let active = selectedWindow == window
                Button {
                    withAnimation(.easeInOut(duration: 0.15)) { selectedWindow = window }
                } label: {
                    Text(windowLabel(window))
                        .font(.system(size: 13, weight: active ? .semibold : .medium))
                        .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(Capsule().fill(active ? theme.colors.ink.color : theme.colors.control.color))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier("performance.window.\(window.rawValue)")
            }
        }
    }

    private var statPicker: some View {
        HStack(spacing: VoxtSpacing.sp2) {
            ForEach(Self.displayStats, id: \.self) { mode in
                let active = selectedStat == mode
                let isP95 = mode == .percentile(95)
                Button {
                    withAnimation(.easeInOut(duration: 0.15)) { selectedStat = mode }
                } label: {
                    Text(isP95 ? L("Slow P95") : L("Typical P50"))
                        .font(.system(size: 13, weight: active ? .semibold : .medium))
                        .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                        .frame(maxWidth: .infinity)
                        .padding(.vertical, 7)
                        .background(Capsule().fill(active ? theme.colors.ink.color : theme.colors.control.color))
                }
                .buttonStyle(.plain)
                .accessibilityIdentifier(isP95 ? "performance.stat.p95" : "performance.stat.p50")
            }
        }
    }

    private func windowLabel(_ window: TelemetryTimeWindow) -> String {
        switch window {
        case .hour1: return L("1h")
        case .hour24: return L("24h")
        case .day3: return L("3d")
        case .day7: return L("7d")
        default: return window.rawValue
        }
    }

    private func reload() {
        model.ingestPendingKeyboardHistory()
        windowRuns = model.telemetryRuns(for: selectedWindow)
    }

    private func providerLatency(_ row: TelemetryProviderMetrics) -> Int? {
        selectedStat == .percentile(95) ? row.p95Ms : row.p50Ms
    }

    private func latencyPair(p50: Int?, p95: Int?) -> String {
        let left = p50.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "-"
        let right = p95.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "-"
        return "\(left) / \(right)"
    }

    private func providerDetail(count: Int, errorRate: Double) -> String {
        [
            L("%d runs", count),
            String(format: L("%.1f%% errors"), errorRate * 100.0),
        ].joined(separator: ", ")
    }
}
