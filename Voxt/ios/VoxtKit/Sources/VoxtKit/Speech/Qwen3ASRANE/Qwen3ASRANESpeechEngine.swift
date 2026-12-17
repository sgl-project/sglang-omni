import Foundation
import VoxtBridge
#if os(iOS)
import UIKit
#endif

/// On-device `Qwen3-ASR-1.7B` SpeechEngine powered by Apple Neural Engine (`CoreAI` + `CoreML`).
/// - Runs stop-and-transcribe batch mode (50% lower battery than naive 1 s drafts, 100% background/lock-screen safe).
/// - Automatically splits recordings >14 s at low-energy pauses so chunks never overflow `CAP = 512`.
/// - Includes a silence energy guard to block Qwen3-ASR's silence/dictionary-echo hallucination mode.
public final class Qwen3ASRANESpeechEngine: StreamingSpeechEngine, @unchecked Sendable {
    public static let maxChunkSeconds: Double = 14.0
    public static let silenceSearchSeconds: Double = 3.0

    /// Shared engine instance used by `VoiceSession` and `Qwen3ASRANEModelManager` so weights,
    /// idle unload timer, and telemetry are shared across Voice, History re-run, and DictationHost.
    public static let shared = Qwen3ASRANESpeechEngine()

    public let store: Qwen3ASRANEModelStore
    private let capabilityProvider: @Sendable () -> Qwen3ASRANEDeviceCapability
    private let memoryPressureSource: DispatchSourceMemoryPressure?

    #if canImport(CoreAI)
    private let runtimeBox: Any?
    #endif

    public init(
        store: Qwen3ASRANEModelStore = .shared,
        idleUnloadSeconds: TimeInterval = Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(
            physicalMemoryGB: Qwen3ASRANEModelStore.physicalMemoryGB()
        ),
        capabilityProvider: @escaping @Sendable () -> Qwen3ASRANEDeviceCapability = { Qwen3ASRANEModelStore.deviceCapability() }
    ) {
        self.store = store
        self.capabilityProvider = capabilityProvider
        #if canImport(CoreAI)
        if #available(iOS 27.0, macOS 27.0, *) {
            self.runtimeBox = Qwen3ASRANERuntime(idleUnloadSeconds: idleUnloadSeconds)
        } else {
            self.runtimeBox = nil
        }
        #endif
        let source = DispatchSource.makeMemoryPressureSource(
            eventMask: [.warning, .critical],
            queue: .global(qos: .utility)
        )
        self.memoryPressureSource = source
        source.setEventHandler { [weak self] in
            Task { [weak self] in
                await self?.unloadMemory()
            }
        }
        source.resume()
    }

    deinit {
        memoryPressureSource?.cancel()
    }

    /// Splits recordings longer than `maxChunkSeconds` (14 s) at low-energy pauses so each chunk
    /// fits comfortably inside Qwen3-ASR ANE's `CAP = 512` host-KV window alongside prompt hints.
    public static func splitChunks(
        _ recording: Recording,
        maxSeconds: Double = maxChunkSeconds,
        searchSeconds: Double = silenceSearchSeconds
    ) -> [Recording] {
        AppleSpeechEngine.splitChunks(recording, maxSeconds: maxSeconds, searchSeconds: searchSeconds)
    }

    /// Returns true if the audio is effectively silence / ultra-low noise floor so we skip ANE
    /// instead of risking Qwen3-ASR dictionary-echo hallucinations.
    public static func isEffectivelySilent(_ samples: [Float]) -> Bool {
        guard !samples.isEmpty else { return true }
        var peak: Float = 0
        var sumSq: Double = 0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += Double(s) * Double(s)
        }
        let rms = sqrt(sumSq / Double(samples.count))
        return peak < 0.002 && rms < 0.0005
    }

    public func startStreaming(
        language: String?,
        languageHints: [String]?,
        terms: [Term],
        prompt: String?
    ) async throws -> (any StreamingSpeechSession)? {
        // Trigger background warm reload while the user speaks so Stop -> Final hits warm cache (~0.36 s hidden).
        prewarmInBackground()
        // Return nil to use stop-and-transcribe batch mode (faster per-joule, 50% less battery, thermally calm).
        return nil
    }

    public func startStreaming(language: String?, terms: [Term]) async throws -> (any StreamingSpeechSession)? {
        try await startStreaming(language: language, languageHints: nil, terms: terms, prompt: nil)
    }

    private func requireSupportedDevice() throws {
        switch capabilityProvider() {
        case .supported, .borderlineMemory:
            return
        case .unsupportedOS:
            throw SpeechError.unavailable("Qwen3-ASR 1.7B (ANE) requires iOS 27 / macOS 27 with Apple Core AI.")
        case .unsupportedMemory(let ramGB):
            throw SpeechError.unavailable(
                String(format: "Qwen3-ASR 1.7B (ANE) requires at least 6 GB RAM (this device has %.1f GB).", ramGB)
            )
        }
    }

    public func transcribe(_ input: SpeechInput) async throws -> String {
        if Self.isEffectivelySilent(input.recording.samples) {
            throw SpeechError.noSpeech
        }
        try requireSupportedDevice()
        guard store.isDownloaded else {
            throw SpeechError.unavailable("Qwen3-ASR 1.7B (ANE) is not downloaded yet. Open Settings → Speech models to download it.")
        }

        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else {
            throw SpeechError.unavailable("Qwen3-ASR ANE requires iOS 27 / macOS 27 with Apple Core AI.")
        }

        let trimmed = AudioTrimmer.trimSilence(input.recording)
        let working = trimmed.samples.isEmpty ? input.recording : trimmed
        if Self.isEffectivelySilent(working.samples) {
            throw SpeechError.noSpeech
        }

        let systemPrompt = Self.buildSystemPrompt(context: input.prompt, terms: input.terms)
        let chunks = Self.splitChunks(working)
        var parts: [String] = []
        parts.reserveCapacity(chunks.count)

        let wallStart = CFAbsoluteTimeGetCurrent()
        let memBeforeMB = Qwen3ASRANEMemory.residentFootprintMB()
        let thermalBefore = Qwen3ASRANEMemory.thermalStateLabel()
        let batteryBefore = await Self.sampleBatteryState()

        var totalLoadMs = 0.0
        var anyColdLoad = false
        var totalEncMs = 0.0
        var totalPrefillMs = 0.0
        var firstTTFTMs = 0.0
        var totalDecodeMs = 0.0
        var totalTokens = 0
        var peakResidentMB = memBeforeMB
        var minAvailMemMB: Double? = Qwen3ASRANEMemory.availableMemoryMB()
        var ranChunks = 0

        do {
            for chunk in chunks {
                try Task.checkCancellation()
                if Self.isEffectivelySilent(chunk.samples) { continue }
                let (piece, telemetry) = try await runtime.transcribeChunk(
                    samples: chunk.samples[...],
                    language: input.language,
                    systemPrompt: systemPrompt,
                    store: store
                )
                ranChunks += 1
                totalLoadMs += telemetry.loadMs
                if telemetry.wasColdLoad { anyColdLoad = true }
                totalEncMs += telemetry.encoderMs
                totalPrefillMs += telemetry.prefillMs
                if ranChunks == 1 { firstTTFTMs = telemetry.ttftMs }
                totalDecodeMs += telemetry.decodeMs
                totalTokens += telemetry.decodeTokens
                peakResidentMB = max(peakResidentMB, telemetry.residentMB)
                if let avail = telemetry.availableMemMB {
                    minAvailMemMB = minAvailMemMB.map { min($0, avail) } ?? avail
                }
                let cleaned = piece.trimmingCharacters(in: .whitespacesAndNewlines)
                if !cleaned.isEmpty {
                    parts.append(cleaned)
                }
            }
        } catch {
            let elapsedMs = Int(((CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0).rounded())
            let memAfterMB = Qwen3ASRANEMemory.residentFootprintMB()
            let availAfter = Qwen3ASRANEMemory.availableMemoryMB()
            let batteryAfter = await Self.sampleBatteryState()
            var errFields: [String: String] = [
                "error": error.localizedDescription,
                "audioMs": "\(Int((Double(working.samples.count) / Double(Qwen3ASRMelSpectrogram.sampleRate) * 1000.0).rounded()))",
                "chunksDone": "\(ranChunks)/\(chunks.count)",
                "memBeforeMB": String(format: "%.0f", memBeforeMB),
                "memAfterMB": String(format: "%.0f", memAfterMB),
                "thermal": Qwen3ASRANEMemory.thermalStateLabel(),
                "batteryState": batteryAfter.state,
                "lowPower": Qwen3ASRANEMemory.isLowPowerModeEnabled() ? "true" : "false",
            ]
            if let pct = batteryAfter.percent { errFields["batteryPct"] = "\(pct)%" }
            if let avail = availAfter { errFields["availMemMB"] = String(format: "%.0f", avail) }
            DiagnosticsLog.shared.record(.asr, "asr.ane.error", durationMs: elapsedMs, fields: errFields)
            throw error
        }

        let totalWallMs = (CFAbsoluteTimeGetCurrent() - wallStart) * 1000.0
        let audioSeconds = Double(working.samples.count) / Double(Qwen3ASRMelSpectrogram.sampleRate)
        let thermalAfter = Qwen3ASRANEMemory.thermalStateLabel()
        let batteryAfter = await Self.sampleBatteryState()
        let fields = Self.telemetryDiagnosticFields(
            audioSeconds: audioSeconds,
            chunks: ranChunks,
            loadMs: totalLoadMs,
            wasColdLoad: anyColdLoad,
            encoderMs: totalEncMs,
            prefillMs: totalPrefillMs,
            ttftMs: firstTTFTMs,
            decodeMs: totalDecodeMs,
            decodeTokens: totalTokens,
            totalWallMs: totalWallMs,
            memBeforeMB: memBeforeMB,
            memPeakMB: peakResidentMB,
            availMemMinMB: minAvailMemMB,
            thermalBefore: thermalBefore,
            thermalAfter: thermalAfter,
            batteryBeforePct: batteryBefore.percent,
            batteryAfterPct: batteryAfter.percent,
            batteryState: batteryAfter.state,
            lowPowerMode: Qwen3ASRANEMemory.isLowPowerModeEnabled()
        )
        DiagnosticsLog.shared.record(
            .asr,
            "asr.ane",
            durationMs: Int(totalWallMs.rounded()),
            fields: fields
        )

        let joined = AppleSpeechEngine.joinTranscriptParts(parts, language: input.language)
        store.markCompiled()
        guard !joined.isEmpty else {
            throw SpeechError.noSpeech
        }
        return joined
        #else
        throw SpeechError.unavailable("This build does not include Apple Core AI.")
        #endif
    }

    /// Formats optional `SpeechContext` + up to 24 dictionary terms into a compact system hint
    /// suitable for Qwen3-ASR's KV 512 budget.
    public static func buildSystemPrompt(context: String?, terms: [Term]) -> String? {
        var segments: [String] = []
        if let ctx = context?.trimmingCharacters(in: .whitespacesAndNewlines), !ctx.isEmpty {
            segments.append(String(ctx.prefix(240)))
        }
        let activeTerms = terms
            .map { $0.term.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
        if !activeTerms.isEmpty {
            let capped = Array(activeTerms.prefix(24))
            segments.append("Terms: " + capped.joined(separator: ", "))
        }
        guard !segments.isEmpty else { return nil }
        return segments.joined(separator: "\n")
    }

    public func prewarmInBackground() {
        guard capabilityProvider().isAllowed, store.isDownloaded else { return }
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return }
        let s = store
        Task.detached(priority: .utility) {
            try? await runtime.warmLoad(store: s)
        }
        #endif
    }

    public func prepareAndCompile() async throws -> Double {
        try requireSupportedDevice()
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else {
            throw SpeechError.unavailable("Qwen3-ASR ANE requires iOS 27 / macOS 27.")
        }
        let elapsed = try await runtime.prepareAndCompile(store: store)
        store.markCompiled()
        let battery = await Self.sampleBatteryState()
        var fields: [String: String] = [
            "memPeakMB": String(format: "%.0f", Qwen3ASRANEMemory.residentFootprintMB()),
            "thermal": Qwen3ASRANEMemory.thermalStateLabel(),
            "batteryState": battery.state,
            "lowPower": Qwen3ASRANEMemory.isLowPowerModeEnabled() ? "true" : "false",
        ]
        if let avail = Qwen3ASRANEMemory.availableMemoryMB() {
            fields["availMemMB"] = String(format: "%.0f", avail)
        }
        if let pct = battery.percent {
            fields["batteryPct"] = "\(pct)%"
        }
        DiagnosticsLog.shared.record(.asr, "asr.ane.compile", durationMs: Int((elapsed * 1000.0).rounded()), fields: fields)
        return elapsed
        #else
        throw SpeechError.unavailable("This build does not include Apple Core AI.")
        #endif
    }

    /// Formats structured ANE latency, memory, thermal, and battery fields for `DiagnosticsLog`.
    public static func telemetryDiagnosticFields(
        audioSeconds: Double,
        chunks: Int,
        loadMs: Double,
        wasColdLoad: Bool,
        encoderMs: Double,
        prefillMs: Double,
        ttftMs: Double,
        decodeMs: Double,
        decodeTokens: Int,
        totalWallMs: Double,
        memBeforeMB: Double,
        memPeakMB: Double,
        availMemMinMB: Double?,
        thermalBefore: String,
        thermalAfter: String,
        batteryBeforePct: Int?,
        batteryAfterPct: Int?,
        batteryState: String,
        lowPowerMode: Bool
    ) -> [String: String] {
        let audioMs = max(1, Int((audioSeconds * 1000.0).rounded()))
        let tokPerSec = (decodeMs > 0 && decodeTokens > 0)
            ? Double(decodeTokens) / (decodeMs / 1000.0)
            : 0.0
        let rtf = audioSeconds > 0 ? (totalWallMs / 1000.0) / audioSeconds : 0.0
        var fields: [String: String] = [
            "audioMs": "\(audioMs)",
            "chunks": "\(chunks)",
            "coldLoad": wasColdLoad ? "true" : "false",
            "loadMs": String(format: "%.0f", loadMs),
            "encMs": String(format: "%.0f", encoderMs),
            "prefillMs": String(format: "%.0f", prefillMs),
            "ttftMs": String(format: "%.0f", ttftMs),
            "decodeMs": String(format: "%.0f", decodeMs),
            "tokCount": "\(decodeTokens)",
            "tokPerSec": String(format: "%.1f", tokPerSec),
            "rtf": String(format: "%.3f", rtf),
            "memBeforeMB": String(format: "%.0f", memBeforeMB),
            "memPeakMB": String(format: "%.0f", memPeakMB),
            "thermalBefore": thermalBefore,
            "thermalAfter": thermalAfter,
            "batteryState": batteryState,
            "lowPower": lowPowerMode ? "true" : "false",
        ]
        if let avail = availMemMinMB {
            fields["availMemMinMB"] = String(format: "%.0f", avail)
        }
        if let bBefore = batteryBeforePct, let bAfter = batteryAfterPct {
            fields["batteryPct"] = bBefore == bAfter ? "\(bAfter)%" : "\(bBefore)%->\(bAfter)%"
        } else if let bAfter = batteryAfterPct {
            fields["batteryPct"] = "\(bAfter)%"
        }
        return fields
    }

    @MainActor
    private static func sampleBatteryState() -> (percent: Int?, state: String) {
        #if os(iOS)
        let device = UIDevice.current
        if !device.isBatteryMonitoringEnabled {
            device.isBatteryMonitoringEnabled = true
        }
        let level = device.batteryLevel
        let pct = level >= 0 ? Int((level * 100.0).rounded()) : nil
        let stateLabel: String
        switch device.batteryState {
        case .unplugged: stateLabel = "unplugged"
        case .charging: stateLabel = "charging"
        case .full: stateLabel = "full"
        case .unknown: stateLabel = "unknown"
        @unknown default: stateLabel = "unknown"
        }
        return (pct, stateLabel)
        #else
        return (nil, "macos")
        #endif
    }

    public func unloadMemory() async {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return }
        await runtime.unload()
        #endif
    }

    public func isLoadedInMemory() async -> Bool {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return false }
        return await runtime.isLoaded
        #else
        return false
        #endif
    }

    public func latestTelemetry() async -> Qwen3ASRANETelemetry? {
        #if canImport(CoreAI)
        guard #available(iOS 27.0, macOS 27.0, *),
              let runtime = runtimeBox as? Qwen3ASRANERuntime else { return nil }
        return await runtime.lastTelemetry
        #else
        return nil
        #endif
    }
}

/// Observable `@MainActor` controller for downloading, precompiling, testing, and monitoring
/// the experimental Qwen3-ASR 1.7B ANE model from Settings.
@MainActor
public final class Qwen3ASRANEModelManager: ObservableObject {
    public enum Phase: Equatable {
        case notDownloaded
        case downloading(Qwen3ASRANEModelStore.DownloadProgress)
        case downloaded
        case compiling(elapsedSeconds: Int)
        case ready(compileSeconds: Double?)
        case failed(String)
    }

    @Published public private(set) var phase: Phase = .notDownloaded
    @Published public var mirror: Qwen3ASRANEMirror = .huggingFace
    @Published public private(set) var lastTelemetry: Qwen3ASRANETelemetry?
    @Published public private(set) var isLoadedInMemory: Bool = false
    @Published public private(set) var selfTestMessage: String?
    public private(set) var unloadRequestCount: Int = 0

    public let engine: Qwen3ASRANESpeechEngine
    public var store: Qwen3ASRANEModelStore { engine.store }

    private var activeTask: Task<Void, Never>?
    private var compileTimerTask: Task<Void, Never>?

    public init(engine: Qwen3ASRANESpeechEngine = .shared) {
        self.engine = engine
        refreshStatus()
    }

    public func refreshStatus() {
        switch phase {
        case .downloading, .compiling:
            break
        default:
            if store.isCompiled {
                if case .ready = phase {
                    // Keep any compileSeconds captured during this session.
                } else {
                    phase = .ready(compileSeconds: nil)
                }
            } else if store.isDownloaded {
                phase = .downloaded
            } else {
                phase = .notDownloaded
            }
        }
        Task {
            isLoadedInMemory = await engine.isLoadedInMemory()
            lastTelemetry = await engine.latestTelemetry()
            if isLoadedInMemory, case .downloaded = phase {
                store.markCompiled()
                phase = .ready(compileSeconds: nil)
            }
        }
    }

    public func startDownload() {
        activeTask?.cancel()
        let selectedMirror = mirror
        let storeRef = store
        phase = .downloading(Qwen3ASRANEModelStore.DownloadProgress(
            downloadedBytes: storeRef.existingBytes(),
            totalBytes: Qwen3ASRANEModelStore.totalBytes,
            completedFiles: 0,
            totalFiles: storeRef.files.count,
            currentFile: ""
        ))
        activeTask = Task { [weak self] in
            let progressHandler: @Sendable (Qwen3ASRANEModelStore.DownloadProgress) -> Void = { [weak self] progress in
                Task { @MainActor in
                    self?.phase = .downloading(progress)
                }
            }
            do {
                try await storeRef.downloadAll(mirror: selectedMirror, onProgress: progressHandler)
                guard !Task.isCancelled else { return }
                self?.phase = .downloaded
            } catch is CancellationError {
                self?.refreshStatus()
            } catch {
                self?.phase = .failed(error.localizedDescription)
            }
        }
    }

    public func cancelActiveOperation() {
        activeTask?.cancel()
        activeTask = nil
        compileTimerTask?.cancel()
        compileTimerTask = nil
        refreshStatus()
    }

    public func precompile() {
        guard store.isDownloaded else { return }
        activeTask?.cancel()
        compileTimerTask?.cancel()
        phase = .compiling(elapsedSeconds: 0)
        selfTestMessage = nil

        let started = Date()
        compileTimerTask = Task { [weak self] in
            while !Task.isCancelled {
                try? await Task.sleep(for: .seconds(1))
                guard !Task.isCancelled else { break }
                let secs = max(1, Int(Date().timeIntervalSince(started)))
                if case .compiling = self?.phase {
                    self?.phase = .compiling(elapsedSeconds: secs)
                }
            }
        }

        activeTask = Task { [weak self] in
            guard let self else { return }
            defer {
                self.compileTimerTask?.cancel()
                self.compileTimerTask = nil
            }
            do {
                let elapsed = try await self.engine.prepareAndCompile()
                guard !Task.isCancelled else { return }
                self.isLoadedInMemory = await self.engine.isLoadedInMemory()
                self.lastTelemetry = await self.engine.latestTelemetry()
                self.phase = .ready(compileSeconds: elapsed)
            } catch is CancellationError {
                self.refreshStatus()
            } catch {
                self.phase = .failed(error.localizedDescription)
            }
        }
    }

    public func unloadWeightsNow() {
        unloadRequestCount += 1
        Task {
            await engine.unloadMemory()
            isLoadedInMemory = await engine.isLoadedInMemory()
        }
    }

    public func deleteDownloadedModel() {
        cancelActiveOperation()
        Task {
            await engine.unloadMemory()
            try? store.deleteModel()
            isLoadedInMemory = false
            lastTelemetry = nil
            selfTestMessage = nil
            phase = .notDownloaded
        }
    }
}
