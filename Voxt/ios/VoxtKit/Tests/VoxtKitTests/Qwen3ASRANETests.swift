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
        #expect((qwen?.downloadSizeGB ?? 0) > 1.9)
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

    @Test("Model store manifest covers all 27 HF files and builds primary + mirror URLs")
    func modelStoreManifestAndURLs() {
        let files = Qwen3ASRANEModelStore.manifest
        #expect(files.count == 27)
        #expect(Qwen3ASRANEModelStore.totalBytes == 1_925_161_604)
        #expect(files.contains { $0.path == "embed.f16" && $0.bytes == 622_329_856 })
        #expect(files.contains { $0.path == "e17m.aimodel/main.mlirb" && $0.bytes == 229_273_483 })
        #expect(files.contains { $0.path == "cai_q4m/chunk0.aimodel/main.mlirb" })
        #expect(files.contains { $0.path == "cai_q4m/head.aimodel/main.mlirb" })

        let official = Qwen3ASRANEModelStore.baseURL(.huggingFace).absoluteString
        #expect(official == "https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE/resolve/73db16ecd286293f35a1233117b4cd4886b84735")
        #expect(ModelDownloader.mirrors(of: URL(string: official)!) == [Qwen3ASRANEModelStore.baseURL(.hfMirror)])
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

        try FileManager.default.createDirectory(at: tmp.appendingPathComponent("sub"), withIntermediateDirectories: true)
        try Data([1, 2]).write(to: tmp.appendingPathComponent("a.bin")) // wrong size
        #expect(!store.isDownloaded)

        try Data([1, 2, 3, 4]).write(to: tmp.appendingPathComponent("a.bin"))
        try Data([5, 6, 7]).write(to: tmp.appendingPathComponent("sub/b.bin"))
        #expect(store.isDownloaded)
        #expect(!store.isCompiled)

        store.markCompiled()
        #expect(store.isCompiled)

        // New store instance pointing at same directory persists compiled status across app restarts.
        let reloadedStore = Qwen3ASRANEModelStore(rootDirectory: tmp, manifest: tinyManifest)
        #expect(reloadedStore.isCompiled)

        try store.deleteModel()
        #expect(!store.isDownloaded)
        #expect(!store.isCompiled)
    }

    @Test("The version before this one still counts as downloaded, and is told apart")
    func olderVersionStillWorks() throws {
        let tmp = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-ane-older-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmp) }
        // sizes only: truncate makes sparse files
        func write(_ files: [Qwen3ASRANEModelStore.FileEntry]) throws {
            for file in files {
                let url = tmp.appendingPathComponent(file.path)
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                FileManager.default.createFile(atPath: url.path, contents: nil)
                let handle = try FileHandle(forWritingTo: url)
                try handle.truncate(atOffset: UInt64(file.bytes))
                try handle.close()
            }
        }
        let older = Qwen3ASRANEModelStore.olderManifest
        #expect(older.count == 29 && older.reduce(0) { $0 + $1.bytes } == 2_301_877_683)
        #expect(Qwen3ASRANEModelStore.updateBytes < 1_300_000_000)
        try write(older)
        let store = Qwen3ASRANEModelStore(rootDirectory: tmp)
        #expect(store.isDownloaded && store.isOlder && !store.isCurrent)
        #expect(store.encoderURL.lastPathComponent == "e17m.mlmodelc")
        store.markCompiled()
        #expect(store.isCompiled && store.isOlder)

        try FileManager.default.removeItem(at: tmp)
        try write(Qwen3ASRANEModelStore.manifest)
        store.invalidateStatusCache()
        #expect(store.isCurrent && !store.isOlder && !store.isCompiled)
        #expect(store.encoderURL.lastPathComponent == "e17m.aimodel")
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

    @Test("the dictionary is split into words the way Qwen's own tokenizer does")
    func wordSplit() {
        #expect(Qwen3ASRBPE.words("Terms: Zellij, DINOv2, 张三丰") == ["Terms", ":", " Zellij", ",", " DINOv", "2", ",", " 张三丰"])
        #expect(Qwen3ASRBPE.words("don't  stop\n\n42") == ["don", "'t", " ", " stop", "\n\n", "4", "2"])
        #expect(Qwen3ASRBPE.words("e\u{301}")[0].unicodeScalars.count == 1)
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
        #expect(!Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: 8.0))
        #expect(Qwen3ASRANEDeviceCapability.hasEnoughStorageForDownload(availableDiskGB: 8.3))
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
    @Test("The 1.7B compiles without a tap after its download and after an app update, once nothing else runs")
    func compilesByItself() async throws {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        try Data([1, 2, 3, 4]).write(to: dir.appendingPathComponent("a.bin"))
        func manager(install: String) -> Qwen3ASRANEModelManager {
            let store = Qwen3ASRANEModelStore(rootDirectory: dir, manifest: [.init(path: "a.bin", bytes: 4)], install: install)
            return Qwen3ASRANEModelManager(engine: Qwen3ASRANESpeechEngine(store: store, capabilityProvider: { .supported }))
        }
        // the four bytes are no model, so a compile that started ends as failed
        func compiled(_ m: Qwen3ASRANEModelManager) -> Bool { if case .failed = m.phase { true } else { false } }

        let downloaded = manager(install: "1")
        var busy = true
        downloaded.busy = { busy }
        downloaded.startDownload()
        try await require { downloaded.phase == .downloaded }
        try await Task.sleep(for: .milliseconds(700))
        #expect(downloaded.phase == .downloaded, "waits for the dictation or the other model")
        busy = false
        try await require { compiled(downloaded) }

        downloaded.store.markCompiled()
        #expect(manager(install: "1").phase == .ready(compileSeconds: nil))
        let updated = manager(install: "2")
        #expect(updated.phase == .downloaded, "an update compiles it again: not ready")
        updated.prewarmIfCompiled()
        try await require { compiled(updated) }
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

    @Test("Multilingual Qwen3-ASR ANE auto-detects language when otherLanguages is set and forwards SpeechContext")
    func multilingualQwen3ANEAutoDetectsLanguageAndForwardsSpeechContext() {
        var settings = AppSettings()
        settings.speech.engine = .onDevice
        settings.speech.localModel = .qwen3ASR17BANE
        settings.general.mainLanguage = "zh"
        settings.general.otherLanguages = ["yue", "en", "ja"]
        settings.dictionary.speechContext = "SGLang, RadixAttention, Voxt"
        settings.dictionary.notes = "SECRET_NOTE_RULE"

        // Multilingual ANE passes nil language so Qwen3-ASR auto-detects Chinese vs English per chunk.
        #expect(VoiceSession.speechLanguage(for: settings, feature: .transcribe) == nil)
        // Rewrite still pins mainLanguage for command accuracy.
        #expect(VoiceSession.speechLanguage(for: settings, feature: .rewrite) == "zh")
        // SpeechContext is forwarded to Qwen3-ASR ANE without leaking notes or adding boilerplate.
        let ctx = VoiceSession.speechPrompt(for: settings, resolvedLanguage: nil)
        #expect(ctx == "SGLang, RadixAttention, Voxt")
        #expect(ctx?.contains("SECRET_NOTE_RULE") != true)

        // Single-language ANE user (otherLanguages empty) still pins mainLanguage.
        settings.general.otherLanguages = []
        #expect(VoiceSession.speechLanguage(for: settings, feature: .transcribe) == "zh")

        // Apple Speech cannot auto-detect, so it keeps mainLanguage even with otherLanguages set and nil prompt.
        settings.speech.localModel = .appleSpeech
        settings.general.otherLanguages = ["en"]
        #expect(VoiceSession.speechLanguage(for: settings, feature: .transcribe) == "zh")
        #expect(VoiceSession.speechPrompt(for: settings, resolvedLanguage: "zh") == nil)
    }

    @Test("Qwen3ASRANERepetitionGuard breaks runaway n-gram loops without false positives")
    func repetitionGuardBreaksRunawayLoopsWithoutFalsePositives() {
        // Multi-token loop (period 5, repeated 3x) -> trims back to keep only 1 occurrence.
        let prefix = [10, 20, 30]
        let phrase = [101, 102, 103, 104, 105]
        let loopTokens = prefix + phrase + phrase + phrase
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex(loopTokens) == prefix.count + phrase.count)

        // Two occurrences of a phrase is normal emphasis, not a loop.
        let twiceTokens = prefix + phrase + phrase
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex(twiceTokens) == nil)

        // 2-token period needs 4 consecutive repeats to avoid false positives on "ha ha ha".
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex([1, 2, 1, 2, 1, 2]) == nil)
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex([9, 1, 2, 1, 2, 1, 2, 1, 2]) == 3)

        // 1-token period needs 6 consecutive repeats to avoid false positives on "000" or "...".
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex([7, 7, 7, 7, 7]) == nil)
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex([5, 7, 7, 7, 7, 7, 7]) == 2)

        // Normal diverse token sequence never triggers.
        #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex(Array(1...80)) == nil)
    }

    @Test func aPhraseTheSpeakerRepeatedIsKeptAndARunawayLoopIsNot() {
        let phrase = [1, 2, 3, 4], said = [9, 8] + phrase + phrase + phrase
        // detectLoopTrimIndex alone would end the transcript here and lose what follows
        #expect(Qwen3ASRANERepetitionGuard.runawayTrimIndex(said, audioSeconds: 5) == nil)
        let runaway = [9, 8] + (0..<20).flatMap { _ in phrase }
        #expect(Qwen3ASRANERepetitionGuard.runawayTrimIndex(runaway, audioSeconds: 5) == 6, "one copy stays")
        #expect(Qwen3ASRANERepetitionGuard.runawayTrimIndex(runaway, audioSeconds: 14) == nil)
        #expect(Qwen3ASRANERepetitionGuard.runawayTrimIndex(runaway, audioSeconds: 14, atLimit: true) == 6)
        #expect(Qwen3ASRANERepetitionGuard.runawayTrimIndex([9] + Array(repeating: 7, count: 40), audioSeconds: 1) == 2)
        #expect(Qwen3ASRANERepetitionGuard.runawayTrimIndex(Array(1...80), audioSeconds: 1, atLimit: true) == nil, "no loop")
    }

    @Test("Qwen3ASRANEPauseChunker splits at natural pauses and preserves 100% of samples")
    func pauseChunkerSplitsAtNaturalPausesAndPreservesEverySample() {
        let rate = 16_000
        func tone(seconds: Double, amp: Float = 0.2) -> [Float] {
            let n = Int(seconds * Double(rate))
            return (0..<n).map { sin(Float($0) * 0.08) * amp }
        }
        func quiet(seconds: Double) -> [Float] {
            [Float](repeating: 0.0005, count: Int(seconds * Double(rate)))
        }

        // 1. Short 3.5s utterance stays 1 single chunk (0x incremental overhead).
        var shortChunker = Qwen3ASRANEPauseChunker()
        let shortAudio = tone(seconds: 3.5)
        let midShort = shortChunker.append(shortAudio[...])
        let tailShort = shortChunker.flushRemaining()
        #expect(midShort.isEmpty)
        #expect(tailShort.count == shortAudio.count)

        // 2. 6.2s speech + 0.6s pause + 4.0s speech -> cuts naturally at the pause, zero lost samples.
        var pauseChunker = Qwen3ASRANEPauseChunker()
        let full = tone(seconds: 6.2) + quiet(seconds: 0.6) + tone(seconds: 4.0)
        var emitted: [[Float]] = []
        let step = 3_200 // 200ms appends
        var cursor = 0
        while cursor < full.count {
            let end = min(full.count, cursor + step)
            emitted.append(contentsOf: pauseChunker.append(full[cursor..<end]))
            cursor = end
        }
        let rem = pauseChunker.flushRemaining()
        if !rem.isEmpty { emitted.append(rem) }

        #expect(emitted.count == 2)
        #expect(emitted.reduce(0) { $0 + $1.count } == full.count)
        // First chunk ended near the pause (~6.2s..6.8s)
        let firstSec = Double(emitted[0].count) / Double(rate)
        #expect(firstSec >= 6.0 && firstSec <= 7.0)

        // 3. Continuous 20s speech without pauses still force-splits below maxChunkSeconds (13.5s).
        var hardChunker = Qwen3ASRANEPauseChunker()
        let continuous = tone(seconds: 20.0)
        var hardEmitted = hardChunker.append(continuous[...])
        let hardRem = hardChunker.flushRemaining()
        if !hardRem.isEmpty { hardEmitted.append(hardRem) }
        #expect(hardEmitted.count >= 2)
        #expect(hardEmitted.reduce(0) { $0 + $1.count } == continuous.count)
        for c in hardEmitted {
            #expect(Double(c.count) / Double(rate) <= Qwen3ASRANEPauseChunker.defaultMaxChunkSeconds + 0.25)
        }
    }

    @Test("Qwen3ASRANEStreamingSession decodes pause chunks serially with monotonic partials")
    func streamingSessionDecodesIncrementallyWithMonotonicPartials() async throws {
        let rate = 16_000
        let tone6s = (0..<(6 * rate)).map { sin(Float($0) * 0.08) * 0.2 }
        let pause1s = [Float](repeating: 0.0003, count: rate)
        let tone3s = (0..<(3 * rate)).map { sin(Float($0) * 0.11) * 0.2 }

        actor RecorderBox {
            var chunksDecoded = 0
            var partials: [String] = []
            func nextText() -> String {
                chunksDecoded += 1
                return chunksDecoded == 1 ? "First clause." : "Second clause."
            }
            func addPartial(_ p: String) { partials.append(p) }
            func snapshot() -> (Int, [String]) { (chunksDecoded, partials) }
        }
        let box = RecorderBox()

        let session = Qwen3ASRANEStreamingSession(
            language: "en",
            decodeChunk: { _ in
                let text = await box.nextText()
                return (text, nil)
            }
        )
        session.setPartialHandler { text in
            Task { await box.addPartial(text) }
        }

        // Feed first 6s + 1s pause -> should emit and decode chunk 1 while still recording.
        try await session.append((tone6s + pause1s)[...])
        // Feed tail 3s and finish.
        try await session.append(tone3s[...])
        let final = try await session.finish()

        // Wait briefly for partial delivery task.
        try? await Task.sleep(for: .milliseconds(30))
        let (decodedCount, partials) = await box.snapshot()
        #expect(decodedCount == 2)
        #expect(final == "First clause. Second clause.")
        #expect(partials.contains("First clause."))
        // Monotonicity: every partial is a prefix of the final transcript (committed_rewrites == 0).
        for p in partials {
            #expect(final.hasPrefix(p))
        }
    }

    @Test("Qwen3ASRANEStreamingSession runs per-chunk DSP cleaner before decode and skips tiny <0.18s tail splinters")
    func streamingSessionRunsChunkCleanerAndSkipsTinyTailSplinters() async throws {
        let rate = 16_000
        let quietSpeech6s = (0..<(6 * rate)).map { sin(Float($0) * 0.08) * 0.0015 } // -55 dB whisper
        let pause420ms = [Float](repeating: 0.0001, count: Int(0.42 * Double(rate)))
        let tinyTail30ms = (0..<480).map { sin(Float($0) * 0.08) * 0.1 } // 0.03s splinter like 680f0fdc

        actor Spy {
            var cleanerCalls = 0
            var decodedChunks = 0
            var maxDecodedPeak: Float = 0
            func recordClean() { cleanerCalls += 1 }
            func recordDecode(_ samples: [Float]) -> String {
                decodedChunks += 1
                let peak = samples.map(abs).max() ?? 0
                maxDecodedPeak = max(maxDecodedPeak, peak)
                return "whisper rescued"
            }
            func snap() -> (Int, Int, Float) { (cleanerCalls, decodedChunks, maxDecodedPeak) }
        }
        let spy = Spy()

        let session = Qwen3ASRANEStreamingSession(
            language: nil,
            chunkCleaner: { samples in
                await spy.recordClean()
                // Simulate Go whisper soft gain (+18 dB ≈ 8x)
                let boosted = samples.map { min(1.0, max(-1.0, $0 * 8.0)) }
                let rep = AudioCleanReport(gainDB: 18.0, processMs: 12)
                return (boosted, rep)
            },
            decodeChunk: { samples in
                let text = await spy.recordDecode(samples)
                return (text, nil)
            }
        )

        try await session.append((quietSpeech6s + pause420ms)[...])
        try await session.append(tinyTail30ms[...])
        let final = try await session.finish()

        let (cleanerCalls, decodedChunks, maxPeak) = await spy.snap()
        #expect(final == "whisper rescued")
        #expect(cleanerCalls == 1)
        #expect(decodedChunks == 1) // 30ms splinter skipped, no wasted ANE prefill
        #expect(maxPeak >= 0.01)    // received +18 dB boosted signal, not raw -55 dB whisper
        #expect(session.latestAudioReport?.gainDB == 18.0)
    }

    @Test("Qwen3ASRANEPauseChunker detects natural pauses even in loud -27 dB subway/KTV background noise")
    func pauseChunkerDetectsPausesUnderLoudSubwayAndKTVNoiseFloor() {
        let rate = 16_000
        // Simulate loud -27 dB ambient floor (RMS ≈ 0.045, above old 0.035 clamp) + louder speech (RMS ≈ 0.18).
        func loudNoise(seconds: Double, amp: Float = 0.045) -> [Float] {
            (0..<Int(seconds * Double(rate))).map { sin(Float($0) * 0.23) * amp }
        }
        func speechOverNoise(seconds: Double) -> [Float] {
            (0..<Int(seconds * Double(rate))).map { sin(Float($0) * 0.09) * 0.22 + sin(Float($0) * 0.23) * 0.045 }
        }

        let audio = loudNoise(seconds: 0.5)
            + speechOverNoise(seconds: 6.0)
            + loudNoise(seconds: 0.65) // natural pause at -27 dB floor!
            + speechOverNoise(seconds: 3.0)

        var chunker = Qwen3ASRANEPauseChunker()
        var emitted: [[Float]] = []
        var pos = 0
        while pos < audio.count {
            let end = min(audio.count, pos + 3_200)
            emitted.append(contentsOf: chunker.append(audio[pos..<end]))
            pos = end
        }
        let rem = chunker.flushRemaining()
        if !rem.isEmpty { emitted.append(rem) }

        #expect(emitted.count == 2)
        #expect(emitted.reduce(0) { $0 + $1.count } == audio.count)
        let firstSec = Double(emitted[0].count) / Double(rate)
        #expect(firstSec >= 6.4 && firstSec <= 7.6)
    }

    @Test("AppleSpeechEngine.joinTranscriptParts joins CJK without spaces and English with spaces when language is auto-detected (nil)")
    func joinTranscriptPartsHandlesMultilingualNilLanguageCleanly() {
        #expect(AppleSpeechEngine.joinTranscriptParts(["第一句。", "第二句。"], language: nil) == "第一句。第二句。")
        #expect(AppleSpeechEngine.joinTranscriptParts(["今天去了", "星巴克"], language: nil) == "今天去了星巴克")
        #expect(AppleSpeechEngine.joinTranscriptParts(["First sentence.", "Second sentence."], language: nil) == "First sentence. Second sentence.")
        #expect(AppleSpeechEngine.joinTranscriptParts(["我们用 Voxt", "来测试"], language: nil) == "我们用 Voxt来测试")
    }

    @Test("Qwen3ASRANERepetitionGuard catches degenerate multi-token loops with zero false positives on normal speech")
    func repetitionGuardZeroFalsePositivesOnRealTranscripts() {
        let syntheticLoop = "For most of the time，他们还是同一批人，那，是同一批人，那，是同一批人，那，是同一批人，"
        var acc: [Int] = []
        var caught = false
        for sc in syntheticLoop.unicodeScalars {
            acc.append(Int(sc.value))
            if Qwen3ASRANERepetitionGuard.detectLoopTrimIndex(acc) != nil {
                caught = true
                break
            }
        }
        #expect(caught)

        let normalSamples = [
            "Um, can you send the, uh, the weekly report to Tom, sorry, I mean to Anna, before five? I really, I really need it before five.",
            "今天开了两个会，第一个会讨论了架构，第二个会讨论了排期，明天上午十点半再同步一次。",
            "哈哈哈真的太好笑了，100,000,000 这个数字写清楚，yes, yes, yes I agree.",
            "People change as their priorities evolve, so it is natural to revisit an earlier goal.",
        ]
        for sample in normalSamples {
            var tokens: [Int] = []
            for sc in sample.unicodeScalars {
                tokens.append(Int(sc.value))
                #expect(Qwen3ASRANERepetitionGuard.detectLoopTrimIndex(tokens) == nil, "False positive on: \(sample)")
            }
        }
    }

    @Test("Chunks of two recordings take turns, in order, also after one fails or is cancelled")
    func chunksTakeTurns() async throws {
        actor Log {
            var lines: [String] = []
            func add(_ line: String) { lines.append(line) }
        }
        struct Failed: Error {}
        let turns = Qwen3ASRANETurns(), log = Log()
        let first = Task {
            try await turns.run {
                await log.add("first in")
                try await Task.sleep(for: .milliseconds(60))
                await log.add("first out")
                throw Failed()
            }
        }
        while await log.lines.isEmpty { await Task.yield() }
        let cancelled = Task { try await turns.run { await log.add("cancelled ran") } }
        cancelled.cancel()
        let second = try await turns.run {
            await log.add("second")
            return 2
        }
        #expect(second == 2)
        await #expect(throws: Failed.self) { try await first.value }
        await #expect(throws: CancellationError.self) { try await cancelled.value }
        #expect(await log.lines == ["first in", "first out", "second"])
    }

    @Test("Qwen3ASRANESingleFlight deduplicates concurrent cold loads and recovers cleanly after failure or reset")
    func singleFlightLoaderDeduplicatesConcurrentColdLoads() async throws {
        let loader = Qwen3ASRANESingleFlight<Int>()
        let loadCounter = CounterBox()

        // 4 concurrent callers racing on a cold load must execute the underlying load ONCE.
        let results = try await withThrowingTaskGroup(of: Int.self) { group in
            for _ in 0..<4 {
                group.addTask {
                    try await loader.load {
                        let n = loadCounter.increment()
                        try await Task.sleep(for: .milliseconds(35))
                        return n * 100
                    }
                }
            }
            var values: [Int] = []
            for try await v in group { values.append(v) }
            return values
        }
        #expect(loadCounter.get() == 1)
        #expect(results == [100, 100, 100, 100])

        // Cached subsequent call returns immediately without reloading.
        let cached = try await loader.load {
            loadCounter.increment() * 100
        }
        #expect(cached == 100)
        #expect(loadCounter.get() == 1)

        // Reset unloads cached value so next call loads cleanly once.
        await loader.reset()
        let reloaded = try await loader.load {
            loadCounter.increment() * 100
        }
        #expect(reloaded == 200)
        #expect(loadCounter.get() == 2)

        // Failed load must not poison future retries.
        await loader.reset()
        struct Boom: Error {}
        do {
            _ = try await loader.load {
                _ = loadCounter.increment()
                throw Boom()
            }
            Issue.record("Expected failure")
        } catch is Boom {}
        let recovered = try await loader.load {
            loadCounter.increment() * 100
        }
        #expect(recovered == 400)
        #expect(loadCounter.get() == 4)
    }

    @Test("AppModel auto-prewarms compiled ANE model on switch-to-ANE and foreground readyKeyboard")
    @MainActor
    func appModelAutoPrewarmsANEOnSwitchAndForeground() async throws {
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("voxt-ane-autoprewarm-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let manifest = [Qwen3ASRANEModelStore.FileEntry(path: "vocab.json", bytes: 4)]
        let store = Qwen3ASRANEModelStore(rootDirectory: dir, manifest: manifest)
        try Data("abcd".utf8).write(to: store.fileURL(for: "vocab.json"))
        store.markCompiled()

        let engine = Qwen3ASRANESpeechEngine(
            store: store,
            capabilityProvider: { .supported }
        )
        let manager = Qwen3ASRANEModelManager(engine: engine)
        let suiteName = "voxt.ane.autoprewarm.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let model = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir.appendingPathComponent("app", isDirectory: true),
            defaults: defaults,
            aneModelManager: manager,
            microphoneAllowed: { true }
        )
        #expect(manager.prewarmRequestCount == 0)

        // 1. Selecting Qwen3-ASR 1.7B (ANE) immediately triggers foreground prewarm.
        model.settings.speech.engine = .onDevice
        model.settings.speech.localModel = .qwen3ASR17BANE
        #expect(manager.prewarmRequestCount == 1)

        // 2. App becoming active / readyKeyboard() prewarms ANE while main app is in foreground.
        await model.readyKeyboard()
        #expect(manager.prewarmRequestCount == 2)

        // 3. Switching away from ANE unloads weights and does NOT prewarm.
        model.settings.speech.engine = .remote
        #expect(manager.unloadRequestCount == 1)
        #expect(manager.prewarmRequestCount == 2)
    }

    @Test("Vectorized SIMD8<Float16> argmaxFP16 matches reference scalar loop across 151,936 logits and edge cases")
    func argmaxFP16MatchesReferenceScalarOnFullVocabAndEdges() {
        func scalarArgmax(_ values: [Float16]) -> Int {
            var bestVal: Float = -.infinity
            var bestIdx = 0
            for i in 0..<values.count {
                let v = Float(values[i])
                if v > bestVal {
                    bestVal = v
                    bestIdx = i
                }
            }
            return bestIdx
        }

        let vocabCount = 151_936
        var logits = [Float16](repeating: Float16(-12.5), count: vocabCount)
        for i in 0..<vocabCount {
            // Deterministic varied negative/positive distribution in [-16, 8)
            let raw = Float((i &* 1_103_515_245 &+ 12_345) & 0x7FFF) / 32768.0 * 24.0 - 16.0
            logits[i] = Float16(raw)
        }

        // 1. General full-vocab 151,936 check (including interior max + tie-breaking)
        logits[42_123] = Float16(19.5)
        logits[99_888] = Float16(19.5) // tie: must return first index 42_123
        logits[10_000] = .nan          // NaN must be ignored
        let expectedMid = scalarArgmax(logits)
        let actualMid = logits.withUnsafeBufferPointer { Qwen3ASRANEArgmax.argmaxFP16($0.baseAddress!, count: $0.count) }
        #expect(expectedMid == 42_123)
        #expect(actualMid == expectedMid)
        #if canImport(CoreAI)
        if #available(iOS 27.0, macOS 27.0, *) {
            let runtimeMid = logits.withUnsafeBufferPointer { Qwen3ASRANERuntime.argmaxFP16($0.baseAddress!, count: $0.count) }
            #expect(runtimeMid == expectedMid)
        }
        #endif

        // 2. Edge index 0
        logits[0] = Float16(25.0)
        let actualZero = logits.withUnsafeBufferPointer { Qwen3ASRANEArgmax.argmaxFP16($0.baseAddress!, count: $0.count) }
        #expect(actualZero == 0)

        // 3. Edge index 151,935 (last element)
        logits[vocabCount - 1] = Float16(30.0)
        let actualLast = logits.withUnsafeBufferPointer { Qwen3ASRANEArgmax.argmaxFP16($0.baseAddress!, count: $0.count) }
        #expect(actualLast == vocabCount - 1)

        // 4. All-negative values
        let allNeg: [Float16] = (0..<1_029).map { Float16(-100.0 - Float($0 % 50)) }
        var negWithPeak = allNeg
        negWithPeak[1_028] = Float16(-5.25) // tail element in non-multiple of 8
        let expectedNeg = scalarArgmax(negWithPeak)
        let actualNeg = negWithPeak.withUnsafeBufferPointer { Qwen3ASRANEArgmax.argmaxFP16($0.baseAddress!, count: $0.count) }
        #expect(actualNeg == expectedNeg)
        #expect(actualNeg == 1_028)

        // 5. Non-multiples of 8 (lengths 1..37) with ties and NaNs
        for len in [1, 3, 7, 9, 15, 31, 33, 37] {
            var arr = [Float16](repeating: Float16(-3.0), count: len)
            if len > 2 { arr[0] = .nan }
            arr[len - 1] = Float16(2.5)
            let exp = scalarArgmax(arr)
            let got = arr.withUnsafeBufferPointer { Qwen3ASRANEArgmax.argmaxFP16($0.baseAddress!, count: $0.count) }
            #expect(got == exp)
        }
    }

    @Test("a chunk that comes out too short beside the dictionary is recognised again without it")
    func shortAnswerBesideTheDictionary() {
        let short = { Qwen3ASRANESpeechEngine.isSuspiciouslyShort(tokens: $0, seconds: 13, prompt: $1) }
        #expect(short(3, "Terms: Voxt"), "nobody speaks, says the model")
        #expect(short(15, "Terms: Voxt"), "a few words of 13 s")
        #expect(!short(45, "Terms: Voxt"))
        #expect(!short(3, nil), "no dictionary: nothing to leave out")
    }

    @Test("Qwen3ASRANEPauseChunker prefers cutting at a brief breath pause inside 5.5–8.0s to fit 1 encoder window")
    func pauseChunkerPrefersSingleEncoderWindowInside5_5To8s() {
        let rate = 16_000
        func tone(seconds: Double, amp: Float = 0.2) -> [Float] {
            (0..<Int(seconds * Double(rate))).map { sin(Float($0) * 0.08) * amp }
        }
        func quiet(seconds: Double) -> [Float] {
            [Float](repeating: 0.0005, count: Int(seconds * Double(rate)))
        }

        // 7.1s speech + 0.24s breath pause + 3.0s speech -> cuts inside <= 8.0s (single 8s encoder pass)
        var chunker = Qwen3ASRANEPauseChunker()
        let audio = tone(seconds: 7.1) + quiet(seconds: 0.24) + tone(seconds: 3.0)
        var emitted: [[Float]] = []
        var cursor = 0
        while cursor < audio.count {
            let end = min(audio.count, cursor + 3_200)
            emitted.append(contentsOf: chunker.append(audio[cursor..<end]))
            cursor = end
        }
        let rem = chunker.flushRemaining()
        if !rem.isEmpty { emitted.append(rem) }

        #expect(emitted.count == 2)
        #expect(emitted.reduce(0) { $0 + $1.count } == audio.count)
        let firstSec = Double(emitted[0].count) / Double(rate)
        #expect(firstSec >= 5.5 && firstSec <= 8.0)
    }
}

private final class CounterBox: @unchecked Sendable {
    private let lock = NSLock()
    private var count = 0
    @discardableResult
    func increment() -> Int {
        lock.withLock {
            count += 1
            return count
        }
    }
    func get() -> Int { lock.withLock { count } }
}
