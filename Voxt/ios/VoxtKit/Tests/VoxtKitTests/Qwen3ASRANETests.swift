import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI

@Suite("Qwen3-ASR ANE (Core AI + Core ML)")
struct Qwen3ASRANETests {
    @Test("LocalSpeechModelCatalog includes Apple Speech and Qwen3-ASR 1.7B ANE with metadata")
    func localSpeechModelCatalogStructure() {
        let catalog = LocalSpeechModelCatalog.allModels
        #expect(catalog.count >= 2)
        #expect(catalog.first?.id == .appleSpeech)
        #expect(catalog.first?.isSystemBuiltIn == true)
        #expect(catalog.first?.downloadSizeGB == nil)

        let qwen = catalog.first { $0.id == .qwen3ASR17BANE }
        #expect(qwen != nil)
        #expect(qwen?.isSystemBuiltIn == false)
        #expect(qwen?.requiresCoreAI == true)
        #expect((qwen?.downloadSizeGB ?? 0) > 2.0)
    }

    @Test("AppSettings.Speech migrates legacy engine=localANE into onDevice + qwen3_asr_1_7b_ane")
    func speechSettingsLocalModelMigrationAndRoundTrip() throws {
        // Legacy Build 94/95 JSON: engine = "localANE", no localModel key
        let legacyANE = Data(#"{"engine":"localANE","requireOffline":true,"preset":"soniox","endpoint":"","model":"","appID":""}"#.utf8)
        let decodedANE = try JSONDecoder().decode(AppSettings.Speech.self, from: legacyANE)
        #expect(decodedANE.engine == .onDevice)
        #expect(decodedANE.localModel == .qwen3ASR17BANE)
        #expect(decodedANE.effectiveLocalModel == .qwen3ASR17BANE)

        // Legacy onDevice JSON without localModel defaults to Apple Speech
        let legacyApple = Data(#"{"engine":"onDevice","requireOffline":true,"preset":"openai","endpoint":"","model":"","appID":""}"#.utf8)
        let decodedApple = try JSONDecoder().decode(AppSettings.Speech.self, from: legacyApple)
        #expect(decodedApple.engine == .onDevice)
        #expect(decodedApple.localModel == .appleSpeech)

        // Unknown future localModel falls back safely to Apple Speech
        let unknownLocal = Data(#"{"engine":"onDevice","localModel":"future_ane_9b","requireOffline":true}"#.utf8)
        let decodedUnknown = try JSONDecoder().decode(AppSettings.Speech.self, from: unknownLocal)
        #expect(decodedUnknown.localModel == .appleSpeech)

        // Round-trip preserves onDevice + qwen3ASR17BANE
        var s = AppSettings.Speech()
        s.engine = .onDevice
        s.localModel = .qwen3ASR17BANE
        let encoded = try JSONEncoder().encode(s)
        let roundTripped = try JSONDecoder().decode(AppSettings.Speech.self, from: encoded)
        #expect(roundTripped.engine == .onDevice)
        #expect(roundTripped.localModel == .qwen3ASR17BANE)
    }

    @Test("SpeechContextCapability resolves per local model (Apple Speech unsupported, Qwen3-ASR ANE bounded)")
    func speechContextCapabilityPerLocalModel() {
        #expect(SpeechContextCapability.resolve(engine: .onDevice, localModel: .appleSpeech, preset: nil) == .unsupported)
        let qwenCap = SpeechContextCapability.resolve(engine: .onDevice, localModel: .qwen3ASR17BANE, preset: nil)
        switch qwenCap {
        case .sharedCap(let bytes):
            #expect(bytes > 0 && bytes <= 512)
        default:
            Issue.record("Expected bounded sharedCap for qwen3ASR17BANE, got \(qwenCap)")
        }
    }

    @MainActor
    @Test("AppModel display name and VoiceSession factory dispatch cleanly by localModel")
    func appModelAndSessionDispatchByLocalModel() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-local-catalog-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let prevLang = UILanguage.current
        defer { UILanguage.current = prevLang }
        UILanguage.current = "en"

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )
        model.settings.general.language = "en"
        model.settings.speech.engine = .onDevice
        model.settings.speech.localModel = .appleSpeech
        #expect(model.speechDisplayName == "Apple Speech")

        let factory = SessionEnvironment.speechEngine(core: FakeCore(), scratch: dir)
        let appleEngine = factory(model.settings, MemoryKeyStore())
        #expect(appleEngine is AppleSpeechEngine)

        model.settings.speech.localModel = .qwen3ASR17BANE
        #expect(model.speechDisplayName == "Qwen3-ASR 1.7B (ANE)")
        let aneEngine = factory(model.settings, MemoryKeyStore())
        #expect(aneEngine is Qwen3ASRANESpeechEngine)
    }

    @Test("SpeechEngineKind supports localANE round-trip and safe fallback")
    func speechEngineKindCodable() throws {
        let encoded = try JSONEncoder().encode(SpeechEngineKind.localANE)
        let raw = String(decoding: encoded, as: UTF8.self)
        #expect(raw == "\"localANE\"")

        let decoded = try JSONDecoder().decode(SpeechEngineKind.self, from: encoded)
        #expect(decoded == .localANE)

        let unknown = try JSONDecoder().decode(SpeechEngineKind.self, from: Data("\"futureEngine\"".utf8))
        #expect(unknown == .onDevice)
    }

    @Test("SpeechContextCapability allows bounded prompt on localANE")
    func speechContextCapabilityForLocalANE() {
        let cap = SpeechContextCapability.resolve(engine: .localANE, preset: nil)
        switch cap {
        case .sharedCap(let bytes):
            #expect(bytes > 0 && bytes <= 512)
        default:
            Issue.record("Expected bounded sharedCap for localANE, got \(cap)")
        }
    }

    @Test("Model store manifest covers all 29 HF files and builds primary + mirror URLs")
    func modelStoreManifestAndURLs() {
        let files = Qwen3ASRANEModelStore.manifest
        #expect(files.count == 29)
        #expect(Qwen3ASRANEModelStore.totalBytes > 2_000_000_000)
        #expect(files.contains { $0.path == "embed.f16" && $0.bytes == 622_329_856 })
        #expect(files.contains { $0.path == "e17m.mlmodelc/weights/weight.bin" && $0.bytes == 635_009_280 })
        #expect(files.contains { $0.path == "cai_q4m/chunk0.aimodel/main.mlirb" })
        #expect(files.contains { $0.path == "cai_q4m/head.aimodel/main.mlirb" })

        let hfURL = Qwen3ASRANEModelStore.downloadURL(for: "embed.f16", mirror: .huggingFace)
        #expect(hfURL.absoluteString == "https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE/resolve/main/embed.f16")

        let cnURL = Qwen3ASRANEModelStore.downloadURL(for: "embed.f16", mirror: .hfMirror)
        #expect(cnURL.absoluteString == "https://hf-mirror.com/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE/resolve/main/embed.f16")
    }

    @Test("Model store detects missing, partial, and complete downloads cleanly")
    func modelStoreIntegrityCheck() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ane-store-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }

        let tinyManifest = [
            Qwen3ASRANEModelStore.FileEntry(path: "a.bin", bytes: 4),
            Qwen3ASRANEModelStore.FileEntry(path: "sub/b.bin", bytes: 3),
        ]
        let store = Qwen3ASRANEModelStore(rootDirectory: tmp, manifest: tinyManifest)
        #expect(!store.isDownloaded)
        #expect(store.existingBytes() == 0)

        try FileManager.default.createDirectory(at: tmp.appendingPathComponent("sub"), withIntermediateDirectories: true)
        try Data([1, 2]).write(to: tmp.appendingPathComponent("a.bin")) // wrong size
        #expect(!store.isDownloaded)
        #expect(store.existingBytes() == 0)

        try Data([1, 2, 3, 4]).write(to: tmp.appendingPathComponent("a.bin"))
        try Data([5, 6, 7]).write(to: tmp.appendingPathComponent("sub/b.bin"))
        #expect(store.isDownloaded)
        #expect(!store.isCompiled)
        #expect(store.existingBytes() == 7)

        store.markCompiled()
        #expect(store.isCompiled)

        // New store instance pointing at same directory persists compiled status across app restarts.
        let reloadedStore = Qwen3ASRANEModelStore(rootDirectory: tmp, manifest: tinyManifest)
        #expect(reloadedStore.isCompiled)

        try store.deleteModel()
        #expect(!store.isDownloaded)
        #expect(!store.isCompiled)
    }

    @Test("Mel spectrogram produces finite Whisper/Qwen3 log-mel and exact conv token counts")
    func melSpectrogramAndTokenCount() {
        // 2 seconds of 440 Hz sine wave at 16 kHz
        let sampleRate = 16_000
        let count = sampleRate * 2
        let samples = (0..<count).map { i -> Float in
            sin(2.0 * Float.pi * 440.0 * Float(i) / Float(sampleRate)) * 0.5
        }
        let result = Qwen3ASRMelSpectrogram.extractWindow(samples: samples)
        #expect(result.mel.count == 128 * 800)
        #expect(result.validFrames == 200)
        #expect(result.validAudioTokens == 26)
        #expect(result.mel.allSatisfy { $0.isFinite })

        // Verify Qwen3-ASR 3x stride-2 downsampling per 100-frame sub-window
        #expect(Qwen3ASRMelSpectrogram.audioTokenCount(forFrames: 0) == 0)
        #expect(Qwen3ASRMelSpectrogram.audioTokenCount(forFrames: 50) == 7)
        #expect(Qwen3ASRMelSpectrogram.audioTokenCount(forFrames: 100) == 13)
        #expect(Qwen3ASRMelSpectrogram.audioTokenCount(forFrames: 800) == 104)

        // Silence stays finite without NaN/Inf
        let silent = Qwen3ASRMelSpectrogram.extractWindow(samples: [Float](repeating: 0, count: 16_000))
        #expect(silent.mel.allSatisfy { $0.isFinite })
    }

    @Test("BPE parses Qwen3-ASR language tags, maps BCP-47, and encodes/decodes UTF-8")
    func bpeTokenizerAndLanguageMapping() {
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "zh") == "Chinese")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "zh-Hans") == "Chinese")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "zh-Hant") == "Chinese")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "yue") == "Cantonese")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "en-US") == "English")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "ja") == "Japanese")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: "ko") == "Korean")
        #expect(Qwen3ASRBPE.qwenLanguageName(for: nil) == nil)

        let parsed = Qwen3ASRBPE.parseASRResponse("language Chinese<asr_text>你好，Voxt 运行在 ANE 上。")
        #expect(parsed.language == "Chinese")
        #expect(parsed.text == "你好，Voxt 运行在 ANE 上。")

        let bare = Qwen3ASRBPE.parseASRResponse("  plain text without prefix  ")
        #expect(bare.language == nil)
        #expect(bare.text == "plain text without prefix")

        // Minimal synthetic GPT-2 byte-level vocab check
        let bpe = Qwen3ASRBPE.byteLevelOnlyForTesting()
        let encoded = bpe.encode("Hi 你好")
        #expect(!encoded.isEmpty)
        let decoded = bpe.decode(encoded)
        #expect(decoded == "Hi 你好")
    }

    @Test("ANE speech engine splits long audio <= 14s and blocks silence hallucinations")
    func chunkingAndSilenceGuard() async {
        // 30s recording should split into >= 3 chunks each <= 14s
        let thirtySec = Recording(samples: [Float](repeating: 0.05, count: 16_000 * 30))
        let chunks = Qwen3ASRANESpeechEngine.splitChunks(thirtySec)
        #expect(chunks.count >= 3)
        for chunk in chunks {
            let chunkSeconds = Double(chunk.samples.count) / Double(Recording.sampleRate)
            #expect(chunkSeconds <= 14.01)
        }

        // Near-silent recording fails fast with .noSpeech before hitting ANE
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ane-missing-\(UUID().uuidString)", isDirectory: true)
        let store = Qwen3ASRANEModelStore(rootDirectory: tmp)
        let engine = Qwen3ASRANESpeechEngine(store: store)
        let silentRec = Recording(samples: [Float](repeating: 0.0001, count: 16_000 * 2))
        do {
            _ = try await engine.transcribe(SpeechInput(recording: silentRec, language: "zh", terms: []))
            Issue.record("Expected SpeechError.noSpeech for silent clip")
        } catch let err as SpeechError {
            #expect(err == .noSpeech)
        } catch {
            Issue.record("Unexpected error: \(error)")
        }

        // Non-silent recording with missing weights reports .unavailable
        let speechRec = Recording(samples: (0..<16_000).map { sin(Float($0) * 0.1) * 0.2 })
        do {
            _ = try await engine.transcribe(SpeechInput(recording: speechRec, language: "zh", terms: []))
            Issue.record("Expected SpeechError.unavailable when model not downloaded")
        } catch let err as SpeechError {
            if case .unavailable = err {
                // pass
            } else {
                Issue.record("Expected .unavailable, got \(err)")
            }
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }

    @Test("End-to-end M4 ANE real speech transcription when VOXT_ANE_TEST_MODEL is set")
    func realHardwareANETranscription() async throws {
        guard let modelDir = ProcessInfo.processInfo.environment["VOXT_ANE_TEST_MODEL"],
              !modelDir.isEmpty else {
            return
        }
        let store = Qwen3ASRANEModelStore(rootDirectory: URL(fileURLWithPath: modelDir, isDirectory: true))
        #expect(store.isDownloaded, "Expected downloaded ANE weights at \(modelDir)")

        let engine = Qwen3ASRANESpeechEngine(store: store, idleUnloadSeconds: 120)
        let compileSec = try await engine.prepareAndCompile()
        print("ANE_PREPARE_SEC=\(String(format: "%.2f", compileSec))")

        func loadPCM16WAV(_ path: String) throws -> Recording {
            let data = try Data(contentsOf: URL(fileURLWithPath: path))
            // Find "data" chunk in RIFF WAVE header
            var idx = 12
            while idx + 8 <= data.count {
                let id = String(decoding: data[idx..<(idx + 4)], as: UTF8.self)
                let size = Int(data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: idx + 4, as: UInt32.self) })
                if id == "data" {
                    let start = idx + 8
                    let end = min(data.count, start + size)
                    let count = (end - start) / 2
                    var samples = [Float](repeating: 0, count: count)
                    data.withUnsafeBytes { raw in
                        for i in 0..<count {
                            let s = raw.loadUnaligned(fromByteOffset: start + i * 2, as: Int16.self)
                            samples[i] = Float(s) / 32768.0
                        }
                    }
                    return Recording(samples: samples)
                }
                idx += 8 + size + (size % 2)
            }
            throw SpeechError.unavailable("No data chunk in WAV \(path)")
        }

        if FileManager.default.fileExists(atPath: "/tmp/ane-zh.wav") {
            let zhRec = try loadPCM16WAV("/tmp/ane-zh.wav")
            let zhText = try await engine.transcribe(SpeechInput(recording: zhRec, language: "zh", terms: []))
            let t = await engine.latestTelemetry()
            print("ANE_ZH_OUT=\(zhText)")
            if let t {
                print(String(format: "ANE_ZH_TELEMETRY ttft=%.0fms enc=%.0fms prefill=%.0fms tok/s=%.1f total=%.0fms ram=%.0fMB",
                             t.ttftMs, t.encoderMs, t.prefillMs, t.decodeTokPerSec, t.totalMs, t.residentMB))
            }
            #expect(zhText.contains("语音") || zhText.contains("识别") || zhText.contains("神经"))
        }

        if FileManager.default.fileExists(atPath: "/tmp/ane-en.wav") {
            let enRec = try loadPCM16WAV("/tmp/ane-en.wav")
            let enText = try await engine.transcribe(SpeechInput(recording: enRec, language: "en", terms: []))
            let t = await engine.latestTelemetry()
            print("ANE_EN_OUT=\(enText)")
            if let t {
                print(String(format: "ANE_EN_TELEMETRY ttft=%.0fms enc=%.0fms prefill=%.0fms tok/s=%.1f total=%.0fms ram=%.0fMB",
                             t.ttftMs, t.encoderMs, t.prefillMs, t.decodeTokPerSec, t.totalMs, t.residentMB))
            }
            #expect(enText.lowercased().contains("speech") || enText.lowercased().contains("neural") || enText.lowercased().contains("hello"))
        }

        await engine.unloadMemory()
        #expect(!(await engine.isLoadedInMemory()))
    }

    @Test("ANE telemetry diagnostic fields capture latency, memory, thermal, and battery")
    func aneTelemetryDiagnosticFields() {
        let fields = Qwen3ASRANESpeechEngine.telemetryDiagnosticFields(
            audioSeconds: 9.79,
            chunks: 1,
            loadMs: 360.2,
            wasColdLoad: true,
            encoderMs: 42.4,
            prefillMs: 78.9,
            ttftMs: 121.3,
            decodeMs: 480.0,
            decodeTokens: 12,
            totalWallMs: 961.5,
            memBeforeMB: 140.0,
            memPeakMB: 1842.0,
            availMemMinMB: 1520.0,
            thermalBefore: "nominal",
            thermalAfter: "fair",
            batteryBeforePct: 84,
            batteryAfterPct: 83,
            batteryState: "unplugged",
            lowPowerMode: false
        )
        #expect(fields["audioMs"] == "9790")
        #expect(fields["chunks"] == "1")
        #expect(fields["coldLoad"] == "true")
        #expect(fields["loadMs"] == "360")
        #expect(fields["encMs"] == "42")
        #expect(fields["prefillMs"] == "79")
        #expect(fields["ttftMs"] == "121")
        #expect(fields["decodeMs"] == "480")
        #expect(fields["tokCount"] == "12")
        #expect(fields["tokens"] == nil)
        #expect(fields["tokPerSec"] == "25.0")
        #expect(fields["rtf"] == "0.098")
        #expect(fields["memBeforeMB"] == "140")
        #expect(fields["memPeakMB"] == "1842")
        #expect(fields["availMemMinMB"] == "1520")
        #expect(fields["thermalBefore"] == "nominal")
        #expect(fields["thermalAfter"] == "fair")
        #expect(fields["batteryPct"] == "84%->83%")
        #expect(fields["batteryState"] == "unplugged")
        #expect(fields["lowPower"] == "false")

        // Verify DiagnosticsLog does not redact any ANE telemetry field (e.g. legacy "tokens" matched secret substring "token").
        let log = DiagnosticsLog(maxEvents: 16)
        log.setConfig(DiagnosticsConfig(enabled: true))
        log.record(.asr, "asr.ane", durationMs: 962, fields: fields)
        let report = log.exportReport(
            appVersion: "1.0.0 (96)",
            osVersion: "iOS 27.3",
            speechEngine: "Qwen3-ASR 1.7B (ANE)",
            llmPreset: "OpenAI"
        )
        #expect(report.contains("tokCount=12"))
        #expect(!report.contains("[REDACTED]"))
    }

    @Test("Device capability gate blocks <iOS 27 and <6 GB RAM, warns on 6 GB, allows 8 GB+")
    func deviceCapabilityGateTiersAndStorage() {
        let noOS = Qwen3ASRANEDeviceCapability.evaluate(coreAISupported: false, physicalMemoryGB: 8.0)
        #expect(noOS == .unsupportedOS)
        #expect(!noOS.isAllowed)
        #expect(!noOS.requiresHighRiskConfirmation)

        let ram4GB = Qwen3ASRANEDeviceCapability.evaluate(coreAISupported: true, physicalMemoryGB: 3.7)
        #expect(ram4GB == .unsupportedMemory(ramGB: 3.7))
        #expect(!ram4GB.isAllowed)
        #expect(!ram4GB.requiresHighRiskConfirmation)

        let ramBorderLow = Qwen3ASRANEDeviceCapability.evaluate(coreAISupported: true, physicalMemoryGB: 5.1)
        #expect(!ramBorderLow.isAllowed)

        let ram6GB = Qwen3ASRANEDeviceCapability.evaluate(coreAISupported: true, physicalMemoryGB: 5.6)
        #expect(ram6GB == .borderlineMemory(ramGB: 5.6))
        #expect(ram6GB.isAllowed)
        #expect(ram6GB.requiresHighRiskConfirmation)

        let ram8GB = Qwen3ASRANEDeviceCapability.evaluate(coreAISupported: true, physicalMemoryGB: 7.6)
        #expect(ram8GB == .supported)
        #expect(ram8GB.isAllowed)
        #expect(!ram8GB.requiresHighRiskConfirmation)

        #expect(!Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: 3.9))
        #expect(!Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: 4.4))
        #expect(Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: 4.5))
        #expect(Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: 20.0))

        // Adaptive idle unload duration scales with physical RAM
        #expect(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(physicalMemoryGB: 5.6) == 90)
        #expect(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(physicalMemoryGB: 7.6) == 300)
        #expect(Qwen3ASRANEDeviceCapability.recommendedIdleUnloadSeconds(physicalMemoryGB: 11.4) == 600)
    }

    @MainActor
    @Test("Qwen3ASRANEModelManager stays .ready when compiled on disk even after RAM unload")
    func modelManagerPreservesReadyPhaseAcrossRAMUnload() throws {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ane-mgr-ready-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        try FileManager.default.createDirectory(at: tmp, withIntermediateDirectories: true)

        let tinyManifest = [Qwen3ASRANEModelStore.FileEntry(path: "a.bin", bytes: 4)]
        let store = Qwen3ASRANEModelStore(rootDirectory: tmp, manifest: tinyManifest)
        try Data([1, 2, 3, 4]).write(to: tmp.appendingPathComponent("a.bin"))

        let engine = Qwen3ASRANESpeechEngine(store: store, idleUnloadSeconds: 300)
        let manager = Qwen3ASRANEModelManager(engine: engine)
        #expect(manager.phase == .downloaded)

        store.markCompiled()
        manager.refreshStatus()
        #expect(manager.phase == .ready(compileSeconds: nil))
    }

    @MainActor
    @Test("AppModel refuses enabling Qwen3-ASR ANE on unsupported devices and allows supported tiers")
    func appModelCapabilityGateOnLocalSelection() {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-cap-gate-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir,
            microphoneAllowed: { true }
        )
        model.settings.speech.engine = .onDevice
        model.settings.speech.localModel = .appleSpeech

        #expect(!model.selectLocalSpeechModel(.qwen3ASR17BANE, capability: .unsupportedOS))
        #expect(model.settings.speech.localModel == .appleSpeech)

        #expect(!model.selectLocalSpeechModel(.qwen3ASR17BANE, capability: .unsupportedMemory(ramGB: 3.7)))
        #expect(model.settings.speech.localModel == .appleSpeech)

        #expect(model.selectLocalSpeechModel(.qwen3ASR17BANE, capability: .borderlineMemory(ramGB: 5.6)))
        #expect(model.settings.speech.localModel == .qwen3ASR17BANE)

        #expect(model.selectLocalSpeechModel(.appleSpeech, capability: .unsupportedOS))
        #expect(model.settings.speech.localModel == .appleSpeech)

        #expect(model.selectLocalSpeechModel(.qwen3ASR17BANE, capability: .supported))
        #expect(model.settings.speech.localModel == .qwen3ASR17BANE)

        // Switching away from ANE to Apple Speech immediately ejects ANE weights from memory
        let beforeAppleSwitch = model.aneModelManager.unloadRequestCount
        #expect(model.selectLocalSpeechModel(.appleSpeech, capability: .supported))
        #expect(model.aneModelManager.unloadRequestCount == beforeAppleSwitch + 1)

        // Switching away from ANE to Remote ASR also immediately ejects ANE weights from memory
        #expect(model.selectLocalSpeechModel(.qwen3ASR17BANE, capability: .supported))
        let beforeRemoteSwitch = model.aneModelManager.unloadRequestCount
        model.settings.speech.engine = .remote
        #expect(model.aneModelManager.unloadRequestCount == beforeRemoteSwitch + 1)
    }

    @Test("Qwen3ASRANESpeechEngine blocks transcription on unsupported memory/OS before loading weights")
    func engineBlocksUnsupportedDeviceBeforeLoad() async {
        let tmp = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ane-cap-engine-\(UUID().uuidString)", isDirectory: true)
        let store = Qwen3ASRANEModelStore(rootDirectory: tmp)
        let engine = Qwen3ASRANESpeechEngine(
            store: store,
            capabilityProvider: { .unsupportedMemory(ramGB: 3.7) }
        )
        let speechRec = Recording(samples: (0..<16_000).map { sin(Float($0) * 0.1) * 0.2 })
        do {
            _ = try await engine.transcribe(SpeechInput(recording: speechRec, language: "zh", terms: []))
            Issue.record("Expected SpeechError.unavailable for 4 GB RAM device")
        } catch let err as SpeechError {
            if case .unavailable(let reason) = err {
                #expect(reason.contains("RAM") || reason.contains("6 GB"))
            } else {
                Issue.record("Expected .unavailable, got \(err)")
            }
        } catch {
            Issue.record("Unexpected error: \(error)")
        }
    }
}
