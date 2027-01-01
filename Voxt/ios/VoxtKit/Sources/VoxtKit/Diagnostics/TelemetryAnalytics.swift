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
    public let p50Ms: Int?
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
    public let totalEnergyMJ: Int
    public let avgEnergyMJ: Int?
    public let energySampleCount: Int
    public let maxPeakMB: Double?
    public let thermalCounts: [String: Int]
    public let avgModelLoadMs: Int?
    public let coldLoadCount: Int
    public let utteranceGapCounts: [String: Int]
    public let stageBreakdown: [TelemetryStageMetrics]
    public let providerBreakdown: [TelemetryProviderMetrics]
    public let buckets: [TelemetryTimeBucket]

    public init(
        window: TelemetryTimeWindow,
        generatedAt: Date,
        totalRuns: Int,
        successCount: Int,
        errorCount: Int,
        errorRate: Double,
        avgTotalMs: Int?,
        p50TotalMs: Int?,
        p95TotalMs: Int?,
        avgDspMs: Int?,
        avgAsrMs: Int?,
        avgLlmMs: Int?,
        totalUnpluggedBatteryDrainPct: Double,
        totalEnergyMJ: Int = 0,
        avgEnergyMJ: Int? = nil,
        energySampleCount: Int = 0,
        maxPeakMB: Double?,
        thermalCounts: [String: Int],
        avgModelLoadMs: Int?,
        coldLoadCount: Int,
        utteranceGapCounts: [String: Int],
        stageBreakdown: [TelemetryStageMetrics],
        providerBreakdown: [TelemetryProviderMetrics],
        buckets: [TelemetryTimeBucket]
    ) {
        self.window = window
        self.generatedAt = generatedAt
        self.totalRuns = totalRuns
        self.successCount = successCount
        self.errorCount = errorCount
        self.errorRate = errorRate
        self.avgTotalMs = avgTotalMs
        self.p50TotalMs = p50TotalMs
        self.p95TotalMs = p95TotalMs
        self.avgDspMs = avgDspMs
        self.avgAsrMs = avgAsrMs
        self.avgLlmMs = avgLlmMs
        self.totalUnpluggedBatteryDrainPct = totalUnpluggedBatteryDrainPct
        self.totalEnergyMJ = totalEnergyMJ
        self.avgEnergyMJ = avgEnergyMJ
        self.energySampleCount = energySampleCount
        self.maxPeakMB = maxPeakMB
        self.thermalCounts = thermalCounts
        self.avgModelLoadMs = avgModelLoadMs
        self.coldLoadCount = coldLoadCount
        self.utteranceGapCounts = utteranceGapCounts
        self.stageBreakdown = stageBreakdown
        self.providerBreakdown = providerBreakdown
        self.buckets = buckets
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        window = try c.decode(TelemetryTimeWindow.self, forKey: .window)
        generatedAt = try c.decode(Date.self, forKey: .generatedAt)
        totalRuns = try c.decode(Int.self, forKey: .totalRuns)
        successCount = try c.decode(Int.self, forKey: .successCount)
        errorCount = try c.decode(Int.self, forKey: .errorCount)
        errorRate = try c.decode(Double.self, forKey: .errorRate)
        avgTotalMs = try c.decodeIfPresent(Int.self, forKey: .avgTotalMs)
        p50TotalMs = try c.decodeIfPresent(Int.self, forKey: .p50TotalMs)
        p95TotalMs = try c.decodeIfPresent(Int.self, forKey: .p95TotalMs)
        avgDspMs = try c.decodeIfPresent(Int.self, forKey: .avgDspMs)
        avgAsrMs = try c.decodeIfPresent(Int.self, forKey: .avgAsrMs)
        avgLlmMs = try c.decodeIfPresent(Int.self, forKey: .avgLlmMs)
        totalUnpluggedBatteryDrainPct = try c.decodeIfPresent(Double.self, forKey: .totalUnpluggedBatteryDrainPct) ?? 0
        totalEnergyMJ = try c.decodeIfPresent(Int.self, forKey: .totalEnergyMJ) ?? 0
        avgEnergyMJ = try c.decodeIfPresent(Int.self, forKey: .avgEnergyMJ)
        energySampleCount = try c.decodeIfPresent(Int.self, forKey: .energySampleCount) ?? 0
        maxPeakMB = try c.decodeIfPresent(Double.self, forKey: .maxPeakMB)
        thermalCounts = try c.decodeIfPresent([String: Int].self, forKey: .thermalCounts) ?? [:]
        avgModelLoadMs = try c.decodeIfPresent(Int.self, forKey: .avgModelLoadMs)
        coldLoadCount = try c.decodeIfPresent(Int.self, forKey: .coldLoadCount) ?? 0
        utteranceGapCounts = try c.decodeIfPresent([String: Int].self, forKey: .utteranceGapCounts) ?? [:]
        stageBreakdown = try c.decodeIfPresent([TelemetryStageMetrics].self, forKey: .stageBreakdown) ?? []
        providerBreakdown = try c.decodeIfPresent([TelemetryProviderMetrics].self, forKey: .providerBreakdown) ?? []
        buckets = try c.decodeIfPresent([TelemetryTimeBucket].self, forKey: .buckets) ?? []
    }
}

public struct TelemetryExportPayload: Codable, Equatable, Sendable {
    public let generatedAt: Date
    public let summary24h: TelemetrySummary
    public let summary7d: TelemetrySummary
    public let runs: [DiagnosticsStore.TelemetryRun]
}

/// Aggregated timing breakdown sharing the exact `PerformanceStageBreakdown` schema
/// used by single-entry History cards so both screens render one unified component.
public struct PerformanceAggregatedBreakdown: Equatable, Sendable {
    public let pathKind: PerformancePathKind
    public let statMode: PerformanceStatMode
    public let totalMs: Int
    public let breakdown: PerformanceStageBreakdown
    public let runCount: Int
    public let errorCount: Int
    public let errorRate: Double
    public let avgTotalMs: Int?
    public let p99TotalMs: Int?
    public let connectionReuseRate: Double?
    public let coldLoadCount: Int
    public let swapLoadCount: Int
    public let avgTokPerSec: Double?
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
        let energySamples = scoped.compactMap(\.energyMJ).filter { $0 >= 0 }
        let totalEnergyMJ = energySamples.reduce(0, +)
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
                p50Ms: percentile(durs, p: 0.50),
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
                p50Ms: percentile(durs, p: 0.50),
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
            totalEnergyMJ: totalEnergyMJ,
            avgEnergyMJ: averageInt(energySamples),
            energySampleCount: energySamples.count,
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

    public static func currentEnergyMJ() -> Int? {
        #if canImport(Darwin) && arch(arm64)
        var p = task_power_info_v2_data_t()
        var n = mach_msg_type_number_t(MemoryLayout<task_power_info_v2_data_t>.size / MemoryLayout<natural_t>.size)
        let kr = withUnsafeMutablePointer(to: &p) {
            $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) {
                task_info(mach_task_self_, task_flavor_t(TASK_POWER_INFO_V2), $0, &n)
            }
        }
        guard kr == KERN_SUCCESS else { return nil }
        return Int(p.task_energy / 1_000_000)
        #else
        return nil
        #endif
    }

    public static func energyDeltaMJ(start: Int?, end: Int?) -> Int? {
        guard let start, let end else { return nil }
        return max(0, end - start)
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
            detail: failedError.map { String($0.prefix(120)) },
            energyMJ: item.energyMJ,
            breakdown: item.breakdown
        ))
    }

    public static func inferredPathKind(for run: DiagnosticsStore.TelemetryRun) -> PerformancePathKind {
        if let kind = run.breakdown?.pathKind {
            return kind
        }
        let lower = run.speechProvider.lowercased()
        if lower.contains("qwen3-asr") || lower.contains("apple speech") || lower.contains("ane") || run.memoryMode == "turns" || run.memoryMode == "together" || run.memoryMode == "single_asr" {
            return .local
        }
        return .remote
    }

    private static func aggregateMetric(_ values: [Int], mode: PerformanceStatMode) -> Int? {
        guard !values.isEmpty else { return nil }
        switch mode {
        case .avg:
            return averageInt(values)
        case .percentile(let raw):
            let p = Double(min(max(raw, 50), 99)) / 100.0
            let sorted = values.sorted()
            if sorted.count == 1 { return sorted[0] }
            let pos = p * Double(sorted.count - 1)
            let lo = Int(floor(pos))
            let hi = Int(ceil(pos))
            if lo == hi { return sorted[lo] }
            let frac = pos - Double(lo)
            let interp = Double(sorted[lo]) + frac * Double(sorted[hi] - sorted[lo])
            return Int(interp.rounded())
        }
    }

    /// Aggregates a time window's utterance runs into the shared `PerformanceStageBreakdown`
    /// structure for either `.remote` or `.local` paths under any `PerformanceStatMode`.
    public static func aggregateBreakdown(
        runs: [DiagnosticsStore.TelemetryRun],
        window: TelemetryTimeWindow,
        pathKind: PerformancePathKind,
        stat: PerformanceStatMode,
        now: Date = Date()
    ) -> PerformanceAggregatedBreakdown? {
        let cutoff = window.cutoffDate(from: now)
        let scoped = runs.filter {
            $0.stage == "utterance"
                && $0.timestamp >= cutoff
                && $0.timestamp <= now.addingTimeInterval(60)
                && inferredPathKind(for: $0) == pathKind
        }
        guard !scoped.isEmpty else { return nil }

        let runCount = scoped.count
        let errorCount = scoped.filter { !$0.success }.count
        let errorRate = Double(errorCount) / Double(runCount)

        let totalValues = scoped.compactMap(\.totalMs).filter { $0 >= 0 }
        let dspValues = scoped.compactMap { $0.breakdown?.dspMs ?? $0.dspMs }.filter { $0 >= 0 }
        let asrValues = scoped.compactMap { $0.breakdown?.asrMs ?? $0.asrMs }.filter { $0 >= 0 }
        let llmValues = scoped.compactMap { $0.breakdown?.llmMs ?? $0.llmMs }.filter { $0 >= 0 }

        func aggregateSubStages(
            from extract: (PerformanceStageBreakdown) -> [PerformanceSubStageMetric],
            order: [PerformanceSubStageKind]
        ) -> [PerformanceSubStageMetric] {
            var buckets: [PerformanceSubStageKind: [Int]] = [:]
            var reusedCount: [PerformanceSubStageKind: Int] = [:]
            var warmCount: [PerformanceSubStageKind: Int] = [:]
            for run in scoped {
                guard let bd = run.breakdown else { continue }
                for sub in extract(bd) {
                    buckets[sub.kind, default: []].append(sub.ms)
                    if sub.state == "reused" { reusedCount[sub.kind, default: 0] += 1 }
                    if sub.state == "warm" { warmCount[sub.kind, default: 0] += 1 }
                }
            }
            // Graceful fallback for legacy local runs that have modelLoadMs without breakdown JSON.
            if pathKind == .local, buckets[.asrLoad] == nil {
                let legacyLoads = scoped.compactMap(\.modelLoadMs).filter { $0 >= 0 }
                if !legacyLoads.isEmpty {
                    buckets[.asrLoad] = legacyLoads
                }
            }
            var result: [PerformanceSubStageMetric] = []
            for kind in order {
                guard let vals = buckets[kind], let value = aggregateMetric(vals, mode: stat) else { continue }
                let state: String?
                if value == 0 && (reusedCount[kind] ?? 0) == vals.count {
                    state = "reused"
                } else if value == 0 && (warmCount[kind] ?? 0) == vals.count {
                    state = "warm"
                } else {
                    state = nil
                }
                result.append(PerformanceSubStageMetric(kind: kind, ms: value, state: state))
            }
            return result
        }

        let asrOrder = pathKind == .remote ? PerformanceSubStageKind.remoteASROrder : PerformanceSubStageKind.localASROrder
        let llmOrder = pathKind == .remote ? PerformanceSubStageKind.remoteLLMOrder : PerformanceSubStageKind.localLLMOrder
        let asrSubs = aggregateSubStages(from: \.asrSubStages, order: asrOrder)
        let llmSubs = aggregateSubStages(from: \.llmSubStages, order: llmOrder)

        let dspEngine: String? = {
            let engines = scoped.compactMap { $0.breakdown?.dspEngine }
            if engines.contains("swift_hpf_norm") && !engines.contains("go_rnnoise") { return "swift_hpf_norm" }
            if engines.contains("go_rnnoise") { return "go_rnnoise" }
            return engines.first
        }()

        let reuseFlags: [Bool] = scoped.flatMap { run -> [Bool] in
            var out: [Bool] = []
            if let a = run.breakdown?.asrConnectionReused { out.append(a) }
            if let l = run.breakdown?.llmConnectionReused { out.append(l) }
            return out
        }
        let reuseRate: Double? = reuseFlags.isEmpty ? nil : Double(reuseFlags.filter { $0 }.count) / Double(reuseFlags.count)
        let coldLoadCount = scoped.filter { $0.breakdown?.asrColdLoad == true || $0.wasColdLoad }.count
        let swapLoadCount = scoped.filter { $0.breakdown?.llmSwapLoad == true }.count
        let tpsValues = scoped.compactMap { $0.breakdown?.tokPerSec }.filter { $0 > 0 }
        let avgTps = averageDouble(tpsValues)

        let aggDSP = aggregateMetric(dspValues, mode: stat)
        let aggASR = aggregateMetric(asrValues, mode: stat)
        let aggLLM = aggregateMetric(llmValues, mode: stat)
        let aggTotal = aggregateMetric(totalValues, mode: stat) ?? ((aggDSP ?? 0) + (aggASR ?? 0) + (aggLLM ?? 0))

        let breakdown = PerformanceStageBreakdown(
            pathKind: pathKind,
            dspEngine: dspEngine,
            dspMs: aggDSP,
            asrMs: aggASR,
            llmMs: aggLLM,
            asrSubStages: asrSubs,
            llmSubStages: llmSubs,
            tokPerSec: avgTps
        )
        return PerformanceAggregatedBreakdown(
            pathKind: pathKind,
            statMode: stat,
            totalMs: aggTotal,
            breakdown: breakdown,
            runCount: runCount,
            errorCount: errorCount,
            errorRate: errorRate,
            avgTotalMs: averageInt(totalValues),
            p99TotalMs: aggregateMetric(totalValues, mode: .percentile(99)),
            connectionReuseRate: reuseRate,
            coldLoadCount: coldLoadCount,
            swapLoadCount: swapLoadCount,
            avgTokPerSec: avgTps
        )
    }
}
