import Foundation
import VoxtBridge
#if canImport(UIKit)
import UIKit
#endif
#if canImport(Darwin)
import Darwin
#endif

/// Selectable rolling lookback windows for Developer Options telemetry analytics.
public enum TelemetryTimeWindow: String, CaseIterable, Codable, Sendable, Identifiable {
    case hour1 = "1h"
    case hour3 = "3h"
    case hour6 = "6h"
    case hour12 = "12h"
    case hour24 = "24h"
    case day3 = "3d"
    case day5 = "5d"
    case day7 = "7d"

    public var id: String { rawValue }

    public var durationSeconds: TimeInterval {
        switch self {
        case .hour1: return 3_600
        case .hour3: return 10_800
        case .hour6: return 21_600
        case .hour12: return 43_200
        case .hour24: return 86_400
        case .day3: return 259_200
        case .day5: return 432_000
        case .day7: return 604_800
        }
    }

    public var bucketCount: Int {
        switch self {
        case .hour1, .hour3, .hour6, .hour12: return 12
        case .hour24: return 24
        case .day3: return 3
        case .day5: return 5
        case .day7: return 7
        }
    }

    public func cutoffDate(from now: Date = Date()) -> Date {
        now.addingTimeInterval(-durationSeconds)
    }
}

public struct TelemetryStageMetrics: Codable, Equatable, Sendable, Identifiable {
    public var id: String { stage }
    public let stage: String
    public let count: Int
    public let errorCount: Int
    public let errorRate: Double
    public let avgMs: Int?
    public let p95Ms: Int?
    public let batteryDrainPct: Double
    public let avgPeakMB: Double?
}

public struct TelemetryProviderMetrics: Codable, Equatable, Sendable, Identifiable {
    public var id: String { "\(role)::\(provider)" }
    public let role: String
    public let provider: String
    public let count: Int
    public let errorCount: Int
    public let errorRate: Double
    public let avgMs: Int?
    public let p95Ms: Int?
    public let batteryDrainPct: Double
    public let avgPeakMB: Double?
}

public struct TelemetryTimeBucket: Codable, Equatable, Sendable, Identifiable {
    public var id: Int { index }
    public let index: Int
    public let label: String
    public let start: Date
    public let end: Date
    public let runCount: Int
    public let errorCount: Int
    public let avgLatencyMs: Int?
    public let batteryDrainPct: Double
}

public struct TelemetrySummary: Codable, Equatable, Sendable {
    public let window: TelemetryTimeWindow
    public let generatedAt: Date
    public let totalRuns: Int
    public let successCount: Int
    public let errorCount: Int
    public let errorRate: Double
    public let avgTotalMs: Int?
    public let p50TotalMs: Int?
    public let p95TotalMs: Int?
    public let avgDspMs: Int?
    public let avgAsrMs: Int?
    public let avgLlmMs: Int?
    public let totalUnpluggedBatteryDrainPct: Double
    public let maxPeakMB: Double?
    public let thermalCounts: [String: Int]
    public let avgModelLoadMs: Int?
    public let coldLoadCount: Int
    public let utteranceGapCounts: [String: Int]
    public let stageBreakdown: [TelemetryStageMetrics]
    public let providerBreakdown: [TelemetryProviderMetrics]
    public let buckets: [TelemetryTimeBucket]
}

public struct TelemetryExportPayload: Codable, Equatable, Sendable {
    public let generatedAt: Date
    public let summary24h: TelemetrySummary
    public let summary7d: TelemetrySummary
    public let runs: [DiagnosticsStore.TelemetryRun]
}

/// Pure, deterministic telemetry aggregation engine powering both Developer Options
/// analytics and `telemetry_metrics.json` inside diagnostics ZIP exports.
public enum TelemetryAnalytics {
    public static func summarize(
        runs: [DiagnosticsStore.TelemetryRun],
        window: TelemetryTimeWindow,
        now: Date = Date()
    ) -> TelemetrySummary {
        let cutoff = window.cutoffDate(from: now)
        let scoped = runs.filter { $0.timestamp >= cutoff && $0.timestamp <= now.addingTimeInterval(60) }
        let totalRuns = scoped.count
        let errorCount = scoped.filter { !$0.success }.count
        let successCount = totalRuns - errorCount
        let errorRate = totalRuns > 0 ? Double(errorCount) / Double(totalRuns) : 0

        let totalDurations = scoped.compactMap(\.totalMs).filter { $0 >= 0 }
        let dspDurations = scoped.compactMap(\.dspMs).filter { $0 >= 0 }
        let asrDurations = scoped.compactMap(\.asrMs).filter { $0 >= 0 }
        let llmDurations = scoped.compactMap(\.llmMs).filter { $0 >= 0 }

        let totalDrain = scoped.reduce(0.0) { $0 + unpluggedDrain(for: $1) }
        let maxPeak = scoped.compactMap(\.peakResidentMB).max()

        var thermalCounts: [String: Int] = [:]
        for run in scoped {
            thermalCounts[run.thermalState, default: 0] += 1
        }

        let loadDurations = scoped.compactMap(\.modelLoadMs).filter { $0 >= 0 }
        let coldLoadCount = scoped.filter(\.wasColdLoad).count
        let utteranceTimestamps = scoped
            .filter { $0.stage == "utterance" }
            .map(\.timestamp)
            .sorted()
        var utteranceGapCounts: [String: Int] = [:]
        if utteranceTimestamps.count >= 2 {
            for idx in 1..<utteranceTimestamps.count {
                let gap = utteranceTimestamps[idx].timeIntervalSince(utteranceTimestamps[idx - 1])
                guard gap >= 0 else { continue }
                let bucket: String
                if gap < 30 {
                    bucket = "<30s"
                } else if gap < 60 {
                    bucket = "30-60s"
                } else if gap < 300 {
                    bucket = "1-5m"
                } else if gap < 600 {
                    bucket = "5-10m"
                } else {
                    bucket = ">10m"
                }
                utteranceGapCounts[bucket, default: 0] += 1
            }
        }

        // Per-stage breakdown
        var stageBreakdown: [TelemetryStageMetrics] = []
        let utteranceRuns = scoped.filter { $0.stage == "utterance" }
        if !utteranceRuns.isEmpty {
            let dspOnly = utteranceRuns.filter { $0.dspMs != nil }
            if !dspOnly.isEmpty {
                stageBreakdown.append(TelemetryStageMetrics(
                    stage: "dsp",
                    count: dspOnly.count,
                    errorCount: 0,
                    errorRate: 0,
                    avgMs: averageInt(dspOnly.compactMap(\.dspMs)),
                    p95Ms: percentile(dspOnly.compactMap(\.dspMs), p: 0.95),
                    batteryDrainPct: 0,
                    avgPeakMB: nil
                ))
            }
            let asrOnly = utteranceRuns.filter { $0.asrMs != nil }
            if !asrOnly.isEmpty {
                stageBreakdown.append(TelemetryStageMetrics(
                    stage: "asr",
                    count: asrOnly.count,
                    errorCount: asrOnly.filter { !$0.success && $0.errorCategory == "asr" }.count,
                    errorRate: Double(asrOnly.filter { !$0.success && $0.errorCategory == "asr" }.count) / Double(asrOnly.count),
                    avgMs: averageInt(asrOnly.compactMap(\.asrMs)),
                    p95Ms: percentile(asrOnly.compactMap(\.asrMs), p: 0.95),
                    batteryDrainPct: 0,
                    avgPeakMB: averageDouble(asrOnly.compactMap(\.peakResidentMB))
                ))
            }
            let llmOnly = utteranceRuns.filter { $0.llmMs != nil }
            if !llmOnly.isEmpty {
                stageBreakdown.append(TelemetryStageMetrics(
                    stage: "llm",
                    count: llmOnly.count,
                    errorCount: llmOnly.filter { !$0.success && $0.errorCategory == "llm" }.count,
                    errorRate: Double(llmOnly.filter { !$0.success && $0.errorCategory == "llm" }.count) / Double(llmOnly.count),
                    avgMs: averageInt(llmOnly.compactMap(\.llmMs)),
                    p95Ms: percentile(llmOnly.compactMap(\.llmMs), p: 0.95),
                    batteryDrainPct: 0,
                    avgPeakMB: averageDouble(llmOnly.compactMap(\.peakResidentMB))
                ))
            }
            stageBreakdown.append(TelemetryStageMetrics(
                stage: "utterance",
                count: utteranceRuns.count,
                errorCount: utteranceRuns.filter { !$0.success }.count,
                errorRate: Double(utteranceRuns.filter { !$0.success }.count) / Double(utteranceRuns.count),
                avgMs: averageInt(utteranceRuns.compactMap(\.totalMs)),
                p95Ms: percentile(utteranceRuns.compactMap(\.totalMs), p: 0.95),
                batteryDrainPct: utteranceRuns.reduce(0.0) { $0 + unpluggedDrain(for: $1) },
                avgPeakMB: averageDouble(utteranceRuns.compactMap(\.peakResidentMB))
            ))
        }

        let groupedOtherStages = Dictionary(grouping: scoped.filter { $0.stage != "utterance" }, by: \.stage)
        for stage in groupedOtherStages.keys.sorted() {
            let group = groupedOtherStages[stage] ?? []
            let errs = group.filter { !$0.success }.count
            stageBreakdown.append(TelemetryStageMetrics(
                stage: stage,
                count: group.count,
                errorCount: errs,
                errorRate: group.isEmpty ? 0 : Double(errs) / Double(group.count),
                avgMs: averageInt(group.compactMap(\.totalMs)),
                p95Ms: percentile(group.compactMap(\.totalMs), p: 0.95),
                batteryDrainPct: group.reduce(0.0) { $0 + unpluggedDrain(for: $1) },
                avgPeakMB: averageDouble(group.compactMap(\.peakResidentMB))
            ))
        }

        // Per-provider & API breakdown (Speech + Language)
        var providerBreakdown: [TelemetryProviderMetrics] = []
        let bySpeech = Dictionary(grouping: scoped.filter { !$0.speechProvider.isEmpty }, by: \.speechProvider)
        for provider in bySpeech.keys.sorted() {
            let group = bySpeech[provider] ?? []
            let errs = group.filter { !$0.success }.count
            let durs = group.compactMap { $0.asrMs ?? $0.totalMs }.filter { $0 >= 0 }
            providerBreakdown.append(TelemetryProviderMetrics(
                role: "speech",
                provider: provider,
                count: group.count,
                errorCount: errs,
                errorRate: group.isEmpty ? 0 : Double(errs) / Double(group.count),
                avgMs: averageInt(durs),
                p95Ms: percentile(durs, p: 0.95),
                batteryDrainPct: group.reduce(0.0) { $0 + unpluggedDrain(for: $1) },
                avgPeakMB: averageDouble(group.compactMap(\.peakResidentMB))
            ))
        }

        let byLLM = Dictionary(grouping: scoped.filter { !$0.llmProvider.isEmpty }, by: \.llmProvider)
        for provider in byLLM.keys.sorted() {
            let group = byLLM[provider] ?? []
            let errs = group.filter { !$0.success && $0.errorCategory == "llm" }.count
            let durs = group.compactMap(\.llmMs).filter { $0 >= 0 }
            providerBreakdown.append(TelemetryProviderMetrics(
                role: "language",
                provider: provider,
                count: group.count,
                errorCount: errs,
                errorRate: group.isEmpty ? 0 : Double(errs) / Double(group.count),
                avgMs: averageInt(durs),
                p95Ms: percentile(durs, p: 0.95),
                batteryDrainPct: group.reduce(0.0) { $0 + unpluggedDrain(for: $1) },
                avgPeakMB: averageDouble(group.compactMap(\.peakResidentMB))
            ))
        }

        providerBreakdown.sort {
            if $0.count != $1.count { return $0.count > $1.count }
            return $0.id < $1.id
        }

        // Fixed time-series buckets (12 for 1h..12h, 24 for 24h, 3/5/7 for days)
        let bucketCount = window.bucketCount
        let bucketSpan = window.durationSeconds / Double(bucketCount)
        let hourFmt = DateFormatter()
        hourFmt.dateFormat = window == .hour1 || window == .hour3 ? "HH:mm" : (window == .day3 || window == .day5 || window == .day7 ? "M/d" : "HH")

        var buckets: [TelemetryTimeBucket] = []
        buckets.reserveCapacity(bucketCount)
        for i in 0..<bucketCount {
            let start = cutoff.addingTimeInterval(Double(i) * bucketSpan)
            let end = start.addingTimeInterval(bucketSpan)
            let inBucket = scoped.filter { run in
                if i == bucketCount - 1 {
                    return run.timestamp >= start && run.timestamp <= end.addingTimeInterval(60)
                }
                return run.timestamp >= start && run.timestamp < end
            }
            buckets.append(TelemetryTimeBucket(
                index: i,
                label: hourFmt.string(from: start),
                start: start,
                end: end,
                runCount: inBucket.count,
                errorCount: inBucket.filter { !$0.success }.count,
                avgLatencyMs: averageInt(inBucket.compactMap(\.totalMs)),
                batteryDrainPct: inBucket.reduce(0.0) { $0 + unpluggedDrain(for: $1) }
            ))
        }

        return TelemetrySummary(
            window: window,
            generatedAt: now,
            totalRuns: totalRuns,
            successCount: successCount,
            errorCount: errorCount,
            errorRate: errorRate,
            avgTotalMs: averageInt(totalDurations),
            p50TotalMs: percentile(totalDurations, p: 0.50),
            p95TotalMs: percentile(totalDurations, p: 0.95),
            avgDspMs: averageInt(dspDurations),
            avgAsrMs: averageInt(asrDurations),
            avgLlmMs: averageInt(llmDurations),
            totalUnpluggedBatteryDrainPct: totalDrain,
            maxPeakMB: maxPeak,
            thermalCounts: thermalCounts,
            avgModelLoadMs: averageInt(loadDurations),
            coldLoadCount: coldLoadCount,
            utteranceGapCounts: utteranceGapCounts,
            stageBreakdown: stageBreakdown,
            providerBreakdown: providerBreakdown,
            buckets: buckets
        )
    }

    public static func makeExportPayload(
        runs: [DiagnosticsStore.TelemetryRun],
        now: Date = Date()
    ) -> TelemetryExportPayload {
        TelemetryExportPayload(
            generatedAt: now,
            summary24h: summarize(runs: runs, window: .hour24, now: now),
            summary7d: summarize(runs: runs, window: .day7, now: now),
            runs: runs
        )
    }

    public static func unpluggedDrain(for run: DiagnosticsStore.TelemetryRun) -> Double {
        guard !run.batteryCharging else { return 0 }
        if let delta = run.batteryDeltaPct {
            return delta > 0 ? delta : 0
        }
        if let before = run.batteryBeforePct, let after = run.batteryAfterPct {
            return Double(max(0, before - after))
        }
        return 0
    }

    private static func averageInt(_ values: [Int]) -> Int? {
        guard !values.isEmpty else { return nil }
        let sum = values.reduce(0, +)
        return Int((Double(sum) / Double(values.count)).rounded())
    }

    private static func averageDouble(_ values: [Double]) -> Double? {
        guard !values.isEmpty else { return nil }
        return values.reduce(0, +) / Double(values.count)
    }

    private static func percentile(_ values: [Int], p: Double) -> Int? {
        guard !values.isEmpty else { return nil }
        let sorted = values.sorted()
        let clamped = min(max(p, 0), 1)
        let idx = Int((clamped * Double(sorted.count - 1)).rounded())
        return sorted[idx]
    }

    @MainActor
    public static func currentBatterySample() -> (percent: Int?, charging: Bool) {
        #if os(iOS)
        let device = UIDevice.current
        let wasEnabled = device.isBatteryMonitoringEnabled
        if !wasEnabled {
            device.isBatteryMonitoringEnabled = true
        }
        defer {
            if !wasEnabled {
                device.isBatteryMonitoringEnabled = false
            }
        }
        let level = device.batteryLevel
        let pct = level >= 0 ? Int((level * 100.0).rounded()) : nil
        let charging = device.batteryState == .charging || device.batteryState == .full
        return (pct, charging)
        #else
        return (nil, false)
        #endif
    }

    public static func currentResidentMB() -> Double? {
        #if canImport(Darwin)
        var info = task_vm_info_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &info) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return Double(info.phys_footprint) / 1_048_576.0
        #else
        return nil
        #endif
    }

    public static func currentThermalState() -> String {
        switch ProcessInfo.processInfo.thermalState {
        case .nominal: return "nominal"
        case .fair: return "fair"
        case .serious: return "serious"
        case .critical: return "critical"
        @unknown default: return "unknown"
        }
    }

    public static func recordInterruptedBackgroundRun(_ snap: VoxtCrashRecorder.BackgroundResidencySnapshot) {
        DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
            timestamp: snap.savedAt,
            source: "app",
            stage: "bg_jetsam",
            speechProvider: snap.loadedModels.isEmpty ? "background" : snap.loadedModels,
            success: false,
            errorCategory: "bg_jetsam",
            residentMB: snap.residentMB,
            peakResidentMB: snap.residentMB,
            thermalState: currentThermalState(),
            memoryMode: snap.memoryMode,
            idleUnloadSec: snap.idleUnloadSec,
            detail: snap.loadedModels
        ))
    }

    public static func captureBackgroundResidency(
        dictationActive: Bool,
        loadedModels: [String],
        memoryMode: String,
        idleUnloadSec: Int?
    ) {
        VoxtCrashRecorder.shared.markBackgroundResidency(
            dictationActive: dictationActive,
            loadedModels: loadedModels.joined(separator: ","),
            residentMB: currentResidentMB() ?? 0,
            memoryMode: memoryMode,
            idleUnloadSec: idleUnloadSec
        )
    }

    public static func recordPendingKeyboardRun(_ item: PendingKeyboardHistoryItem, failedError: String? = nil) {
        guard let totalMs = item.totalMs else { return }
        DiagnosticsLog.shared.recordTelemetryRun(DiagnosticsStore.TelemetryRun(
            id: item.id,
            timestamp: item.date,
            source: "keyboard_direct",
            stage: "utterance",
            speechProvider: item.speechProvider ?? "",
            llmProvider: item.llmProvider ?? "",
            audioDurationMs: Int((item.seconds * 1000.0).rounded()),
            totalMs: totalMs,
            dspMs: item.dspMs,
            asrMs: item.asrMs,
            llmMs: item.llmMs,
            success: failedError == nil,
            errorCategory: failedError == nil ? nil : (item.errorCategory ?? "asr"),
            batteryBeforePct: item.batteryBeforePct,
            batteryAfterPct: item.batteryAfterPct,
            batteryDeltaPct: item.batteryDeltaPct,
            batteryCharging: item.batteryCharging ?? false,
            residentMB: item.residentMB,
            peakResidentMB: item.peakResidentMB,
            thermalState: item.thermalState ?? "nominal",
            memoryMode: item.memoryMode ?? "remote",
            detail: failedError.map { String($0.prefix(120)) }
        ))
    }
}
