import Foundation
import SwiftUI
import Testing
@testable import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite struct TelemetryAnalyticsTests {
    @Test func diagnosticsStorePersistsTelemetryAndFiltersByWindow() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-telemetry-store-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let store = try DiagnosticsStore(url: dir.appendingPathComponent("diag.sqlite"))
        let now = Date()

        let recent = DiagnosticsStore.TelemetryRun(
            timestamp: now.addingTimeInterval(-600),
            stage: "utterance",
            speechProvider: "Qwen3-ASR 1.7B",
            llmProvider: "Qwen3-4B",
            audioDurationMs: 4200,
            totalMs: 1200,
            dspMs: 80,
            asrMs: 620,
            llmMs: 500,
            success: true,
            batteryBeforePct: 80,
            batteryAfterPct: 79,
            batteryDeltaPct: 1.0,
            batteryCharging: false,
            residentMB: 1850,
            peakResidentMB: 2150,
            thermalState: "fair"
        )
        let old8Days = DiagnosticsStore.TelemetryRun(
            timestamp: now.addingTimeInterval(-8 * 86_400),
            stage: "utterance",
            speechProvider: "Apple Speech",
            llmProvider: "OpenAI",
            totalMs: 900,
            success: true
        )
        store.recordTelemetryRun(old8Days)
        store.recordTelemetryRun(recent)

        let lastHour = store.queryTelemetryRuns(since: TelemetryTimeWindow.hour1.cutoffDate(from: now))
        #expect(lastHour.count == 1)
        #expect(lastHour[0].speechProvider == "Qwen3-ASR 1.7B")
        #expect(lastHour[0].peakResidentMB == 2150)

        let all = store.queryTelemetryRuns()
        #expect(all.count == 2)

        store.clearTelemetryRuns()
        #expect(store.queryTelemetryRuns().isEmpty)
    }

    @Test func summarizeComputesExactLatencyErrorsProvidersAndUnpluggedBatteryDrain() {
        let now = Date()
        let runs: [DiagnosticsStore.TelemetryRun] = [
            .init(
                timestamp: now.addingTimeInterval(-1200),
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                llmProvider: "Qwen3-4B",
                totalMs: 1000,
                dspMs: 100,
                asrMs: 500,
                llmMs: 400,
                success: true,
                batteryDeltaPct: 1.0,
                batteryCharging: false,
                peakResidentMB: 2200,
                thermalState: "nominal"
            ),
            .init(
                timestamp: now.addingTimeInterval(-600),
                stage: "utterance",
                speechProvider: "Qwen3-ASR 1.7B",
                llmProvider: "OpenAI",
                totalMs: 2000,
                dspMs: 120,
                asrMs: 600,
                llmMs: 1280,
                success: false,
                errorCategory: "llm",
                batteryDeltaPct: 3.0,
                batteryCharging: true, // charging must NOT count as drain
                peakResidentMB: 2400,
                thermalState: "fair"
            ),
            .init(
                timestamp: now.addingTimeInterval(-300),
                stage: "ane_compile",
                speechProvider: "Qwen3-ASR 1.7B",
                totalMs: 32_000,
                success: true,
                batteryDeltaPct: 2.0,
                batteryCharging: false,
                peakResidentMB: 2600,
                thermalState: "serious"
            ),
            .init(
                timestamp: now.addingTimeInterval(-2 * 86_400),
                stage: "utterance",
                speechProvider: "Apple Speech",
                llmProvider: "OpenAI",
                totalMs: 600,
                success: true,
                batteryDeltaPct: 0.5,
                batteryCharging: false,
                thermalState: "nominal"
            ),
        ]

        let h1 = TelemetryAnalytics.summarize(runs: runs, window: .hour1, now: now)
        #expect(h1.totalRuns == 3)
        #expect(h1.errorCount == 1)
        #expect(abs(h1.errorRate - (1.0 / 3.0)) < 0.001)
        #expect(h1.totalUnpluggedBatteryDrainPct == 3.0) // 1.0 + 2.0, excludes charging 3.0
        #expect(h1.maxPeakMB == 2600)
        #expect(h1.buckets.count == 12)
        #expect(h1.providerBreakdown.contains(where: { $0.role == "speech" && $0.provider == "Qwen3-ASR 1.7B" && $0.count == 3 }))
        #expect(h1.providerBreakdown.contains(where: { $0.role == "language" && $0.provider == "OpenAI" && $0.errorCount == 1 }))
        #expect(h1.stageBreakdown.contains(where: { $0.stage == "ane_compile" && $0.batteryDrainPct == 2.0 }))

        for window in TelemetryTimeWindow.allCases {
            let s = TelemetryAnalytics.summarize(runs: runs, window: window, now: now)
            #expect(s.buckets.count == window.bucketCount)
        }

        let d7 = TelemetryAnalytics.summarize(runs: runs, window: .day7, now: now)
        #expect(d7.totalRuns == 4)
        #expect(d7.totalUnpluggedBatteryDrainPct == 3.5)
    }

    @Test func exportBundleIncludesTelemetryMetricsJSON() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-telemetry-zip-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }
        let log = DiagnosticsLog(audioComparisonDir: dir.appendingPathComponent("audio"), databaseURL: dir.appendingPathComponent("diag.sqlite"))
        var cfg = DiagnosticsConfig()
        cfg.enabled = true
        log.setConfig(cfg)
        log.recordTelemetryRun(.init(
            stage: "utterance",
            speechProvider: "Apple Speech",
            llmProvider: "OpenAI",
            totalMs: 750,
            dspMs: 50,
            asrMs: 300,
            llmMs: 400,
            success: true,
            batteryDeltaPct: 0.5,
            batteryCharging: false,
            peakResidentMB: 180,
            thermalState: "nominal"
        ))

        let zipURL = try log.exportBundle(
            appVersion: "1.0.0 (140)",
            osVersion: "iOS 27.0",
            speechSummary: "Apple Speech",
            llmSummary: "OpenAI",
            preferZip: true,
            to: dir.appendingPathComponent("out")
        )
        let data = try Data(contentsOf: zipURL)
        #expect(data.range(of: Data("telemetry_metrics.json".utf8)) != nil, "Exported diagnostics ZIP must include telemetry_metrics.json")
    }
}
