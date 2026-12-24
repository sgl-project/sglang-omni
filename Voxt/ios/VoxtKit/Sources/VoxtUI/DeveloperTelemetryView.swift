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
    @State private var exporting = false
    @State private var exportedURL: URL?
    @State private var showShareSheet = false
    @State private var confirmClear = false
    @Environment(\.voxtTheme) private var theme

    private enum ChartMetric: String, CaseIterable, Identifiable {
        case latency
        case errors
        case battery
        var id: String { rawValue }
    }

    var body: some View {
        let data = summary ?? TelemetryAnalytics.summarize(runs: [], window: selectedWindow)
        Form {
            Section {
                windowPicker
                    .listRowInsets(EdgeInsets(top: 6, leading: 12, bottom: 6, trailing: 12))
                    .listRowBackground(Color.clear)

                Picker(L("Metric"), selection: $selectedMetric) {
                    Text(L("Latency")).tag(ChartMetric.latency)
                    Text(L("Errors")).tag(ChartMetric.errors)
                    Text(L("Battery")).tag(ChartMetric.battery)
                }
                .pickerStyle(.segmented)

                chartCard(for: data)
                    .padding(.vertical, 4)
            } header: {
                VoxtSectionHeader(L("Time window"))
                    .textCase(nil)
            } footer: {
                Text(L("Battery drain counts unplugged runs only. Underlying runs are exported inside diagnostics ZIP as telemetry_metrics.json."))
                    .voxtText(.footnote)
                    .foregroundStyle(theme.colors.textSecondary.color)
            }

            Section {
                VoxtSettingRow(title: L("Total runs"), value: "\(data.totalRuns)")
                VoxtSettingRow(title: L("Avg / P95 latency"), value: latencyPair(avg: data.avgTotalMs, p95: data.p95TotalMs))
                VoxtSettingRow(title: L("Error rate"), value: String(format: "%.1f%% (%d)", data.errorRate * 100.0, data.errorCount))
                VoxtSettingRow(title: L("Unplugged battery drain"), value: String(format: "%.1f%%", data.totalUnpluggedBatteryDrainPct))
                if let maxPeak = data.maxPeakMB {
                    VoxtSettingRow(title: L("Peak RAM"), value: String(format: "%.0f MB", maxPeak))
                }
            } header: {
                VoxtSectionHeader(L("Summary"))
                    .textCase(nil)
            }

            Section {
                if data.stageBreakdown.isEmpty {
                    Text(L("No telemetry runs recorded in this window."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                } else {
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
                }
            } header: {
                VoxtSectionHeader(L("By stage"))
                    .textCase(nil)
            }

            Section {
                if data.providerBreakdown.isEmpty {
                    Text(L("No telemetry runs recorded in this window."))
                        .voxtText(.callout)
                        .foregroundStyle(theme.colors.textSecondary.color)
                } else {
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
                }
            } header: {
                VoxtSectionHeader(L("By provider and API"))
                    .textCase(nil)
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

            Section {
                Button {
                    guard !exporting else { return }
                    exporting = true
                    Task {
                        let url = await model.exportDiagnosticBundle(timeRange: .all, anonymize: true)
                        exporting = false
                        if let url {
                            exportedURL = url
                            showShareSheet = true
                        }
                    }
                } label: {
                    HStack {
                        Text(exporting ? L("Preparing export…") : L("Export diagnostics (.zip)"))
                        Spacer()
                        if exporting {
                            ProgressView().controlSize(.small)
                        }
                    }
                }
                .disabled(exporting)

                Button(L("Clear telemetry history"), role: .destructive) {
                    confirmClear = true
                }
            }
        }
        .voxtGroupedSurface()
        .navigationTitle(L("Telemetry & Performance"))
        .inlineTitle()
        .hideTabBarOnPush()
        .onAppear { reload() }
        .onChange(of: selectedWindow) { _, _ in reload() }
        .confirmationDialog(L("Clear telemetry history?"), isPresented: $confirmClear, titleVisibility: .visible) {
            Button(L("Clear telemetry history"), role: .destructive) {
                model.clearTelemetryRuns()
                reload()
            }
            Button(L("Cancel"), role: .cancel) {}
        }
        .sheet(isPresented: $showShareSheet) {
            if let exportedURL {
                #if os(iOS)
                LibraryShareSheet(url: exportedURL) {
                    showShareSheet = false
                }
                #else
                EmptyView()
                #endif
            }
        }
    }

    private var windowPicker: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: VoxtSpacing.sp2) {
                ForEach(TelemetryTimeWindow.allCases) { window in
                    let active = selectedWindow == window
                    Button {
                        withAnimation(.easeInOut(duration: 0.15)) { selectedWindow = window }
                    } label: {
                        Text(verbatim: window.rawValue)
                            .font(.system(size: 12.5, weight: active ? .semibold : .medium))
                            .foregroundStyle(active ? theme.colors.onInk.color : theme.colors.textSecondary.color)
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(Capsule().fill(active ? theme.colors.ink.color : theme.colors.control.color))
                    }
                    .buttonStyle(.plain)
                }
            }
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
            Text(L("No telemetry runs recorded in this window."))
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
        case "utterance": return L("Total utterance")
        default: return stage
        }
    }
}
