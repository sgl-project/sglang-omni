import SwiftUI
import VoxtBridge
import VoxtDesign
import VoxtKit

/// Monochrome iPhone-Battery-style Developer Options analytics view summarizing latency,
/// error rates, battery drain, peak memory, and thermal states across selectable time windows.
struct DeveloperTelemetryView: View {
    @ObservedObject var model: AppModel
    @State private var selectedWindow: TelemetryTimeWindow = .hour24
    @State private var selectedMetric: ChartMetric = .latency
    @State private var summary: TelemetrySummary?
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.voxtTheme) private var theme

    private enum ChartMetric: String, CaseIterable, Identifiable {
        case latency
        case errors
        case battery
        var id: String { rawValue }
    }

    static let displayWindows: [TelemetryTimeWindow] = [.hour1, .hour24, .day3, .day7]

    var body: some View {
        let data = summary ?? TelemetryAnalytics.summarize(runs: [], window: selectedWindow)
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
                    Picker(L("Metric"), selection: $selectedMetric) {
                        Text(L("Latency")).tag(ChartMetric.latency)
                        Text(L("Failures")).tag(ChartMetric.errors)
                        Text(L("Battery")).tag(ChartMetric.battery)
                    }
                    .pickerStyle(.segmented)

                    chartCard(for: data)
                        .padding(.vertical, 4)
                } header: {
                    VoxtSectionHeader(L("Time window"))
                        .textCase(nil)
                } footer: {
                    Text(L("Battery drain counts unplugged runs only. Raw stats stay on this iPhone and export inside diagnostics ZIP as performance_metrics.json."))
                        .voxtText(.footnote)
                        .foregroundStyle(theme.colors.textSecondary.color)
                }

                Section {
                    VoxtSettingRow(title: L("Total runs"), value: "\(data.totalRuns)")
                    VoxtSettingRow(title: L("Avg / P95 latency"), value: latencyPair(avg: data.avgTotalMs, p95: data.p95TotalMs))
                    VoxtSettingRow(title: L("Request failures"), value: String(format: "%.1f%% (%d)", data.errorRate * 100.0, data.errorCount))
                    VoxtSettingRow(title: L("Unplugged battery drain"), value: String(format: "%.1f%%", data.totalUnpluggedBatteryDrainPct))
                    if let avgLoad = data.avgModelLoadMs {
                        VoxtSettingRow(title: L("Model load"), value: "\(avgLoad) ms (\(data.coldLoadCount))")
                    }
                    if let maxPeak = data.maxPeakMB {
                        VoxtSettingRow(title: L("Peak RAM"), value: String(format: "%.0f MB", maxPeak))
                    }
                } header: {
                    VoxtSectionHeader(L("Summary"))
                        .textCase(nil)
                }

                if !data.stageBreakdown.isEmpty {
                    Section {
                        ForEach(data.stageBreakdown) { row in
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text(stageTitle(row.stage))
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    Spacer()
                                    Text(latencyPair(avg: row.avgMs, p95: row.p95Ms))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Text(breakdownDetail(count: row.count, errorRate: row.errorRate, batteryDrain: row.batteryDrainPct, peakMB: row.avgPeakMB))
                                    .voxtText(.caption)
                                    .foregroundStyle(theme.colors.textSecondary.color)
                            }
                            .padding(.vertical, 2)
                        }
                    } header: {
                        VoxtSectionHeader(L("By stage"))
                            .textCase(nil)
                    }
                }

                if !data.providerBreakdown.isEmpty {
                    Section {
                        ForEach(data.providerBreakdown) { row in
                            VStack(alignment: .leading, spacing: 3) {
                                HStack {
                                    Text(verbatim: row.provider)
                                        .voxtText(.body)
                                        .foregroundStyle(theme.colors.textPrimary.color)
                                    VoxtBadge(row.role == "speech" ? L("Speech") : L("Language"))
                                    Spacer()
                                    Text(latencyPair(avg: row.avgMs, p95: row.p95Ms))
                                        .voxtText(.caption)
                                        .foregroundStyle(theme.colors.textSecondary.color)
                                }
                                Text(breakdownDetail(count: row.count, errorRate: row.errorRate, batteryDrain: row.batteryDrainPct, peakMB: row.avgPeakMB))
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

                if !data.thermalCounts.isEmpty {
                    Section {
                        ForEach(data.thermalCounts.keys.sorted(), id: \.self) { key in
                            VoxtSettingRow(title: key.capitalized, value: "\(data.thermalCounts[key] ?? 0)")
                        }
                    } header: {
                        VoxtSectionHeader(L("Thermal states"))
                            .textCase(nil)
                    }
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

    private func windowLabel(_ window: TelemetryTimeWindow) -> String {
        switch window {
        case .hour1: return L("1h")
        case .hour24: return L("24h")
        case .day3: return L("3d")
        case .day7: return L("7d")
        default: return window.rawValue
        }
    }

    @ViewBuilder
    private func chartCard(for data: TelemetrySummary) -> some View {
        let values: [Double] = data.buckets.map { bucket in
            switch selectedMetric {
            case .latency: return Double(bucket.avgLatencyMs ?? 0)
            case .errors: return Double(bucket.errorCount)
            case .battery: return bucket.batteryDrainPct
            }
        }
        let maxValue = max(values.max() ?? 0, 1)
        if data.totalRuns == 0 {
            Text(L("No runs recorded in this window."))
                .voxtText(.caption)
                .foregroundStyle(theme.colors.textSecondary.color)
                .frame(maxWidth: .infinity, minHeight: 96, alignment: .center)
        } else {
            VStack(spacing: 6) {
                HStack(alignment: .bottom, spacing: 4) {
                    ForEach(Array(data.buckets.enumerated()), id: \.offset) { idx, _ in
                        let v = values[idx]
                        let frac = max(v > 0 ? 0.08 : 0.02, v / maxValue)
                        RoundedRectangle(cornerRadius: 2.5, style: .continuous)
                            .fill(v > 0 ? theme.colors.ink.color : theme.colors.control.color)
                            .frame(maxWidth: .infinity)
                            .frame(height: 88 * frac)
                    }
                }
                .frame(height: 92, alignment: .bottom)

                HStack {
                    Text(verbatim: data.buckets.first?.label ?? "")
                        .font(.system(size: 10.5))
                        .foregroundStyle(theme.colors.textMuted.color)
                    Spacer()
                    Text(verbatim: data.buckets.last?.label ?? "")
                        .font(.system(size: 10.5))
                        .foregroundStyle(theme.colors.textMuted.color)
                }
            }
        }
    }

    private func reload() {
        model.ingestPendingKeyboardHistory()
        summary = model.telemetrySummary(for: selectedWindow)
    }

    private func latencyPair(avg: Int?, p95: Int?) -> String {
        guard let avg else { return "-" }
        if let p95 {
            return "\(avg) ms / \(p95) ms"
        }
        return "\(avg) ms"
    }

    private func breakdownDetail(count: Int, errorRate: Double, batteryDrain: Double, peakMB: Double?) -> String {
        var parts = [
            L("%d runs", count),
            String(format: L("%.1f%% errors"), errorRate * 100.0),
        ]
        if batteryDrain > 0 {
            parts.append(String(format: "%.1f%%", batteryDrain))
        }
        if let peakMB {
            parts.append(String(format: "%.0f MB", peakMB))
        }
        return parts.joined(separator: ", ")
    }

    private func stageTitle(_ stage: String) -> String {
        switch stage {
        case "dsp": return L("Audio DSP")
        case "asr": return L("Speech recognition")
        case "llm": return L("Language model")
        case "ane_compile": return L("ANE compile")
        case "model_load": return L("Model load")
        case "memory_warning": return L("Memory warning")
        case "model_unload": return L("Model unload")
        case "bg_jetsam": return L("Background Jetsam")
        case "utterance": return L("Total utterance")
        default: return stage
        }
    }
}
