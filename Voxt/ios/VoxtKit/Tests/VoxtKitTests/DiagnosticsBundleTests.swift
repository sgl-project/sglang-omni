import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite("Diagnostics Bundle & ZIP Export")
struct DiagnosticsBundleTests {
    // MARK: - Minimal independent ZIP parser for verification

    private struct ParsedZipEntry {
        let name: String
        let crc32: UInt32
        let compressedSize: UInt32
        let uncompressedSize: UInt32
        let method: UInt16
        let data: Data
    }

    private func parseStoredZip(_ data: Data) throws -> [ParsedZipEntry] {
        func readUInt16(at offset: Int) -> UInt16 {
            UInt16(data[offset]) | (UInt16(data[offset + 1]) << 8)
        }
        func readUInt32(at offset: Int) -> UInt32 {
            UInt32(data[offset])
                | (UInt32(data[offset + 1]) << 8)
                | (UInt32(data[offset + 2]) << 16)
                | (UInt32(data[offset + 3]) << 24)
        }

        // Verify End of Central Directory (PK\x05\x06) at the end of the archive.
        #expect(data.count >= 22)
        let eocdOffset = data.count - 22
        #expect(readUInt32(at: eocdOffset) == 0x0605_4B50)
        let entryCount = Int(readUInt16(at: eocdOffset + 10))
        let centralDirSize = Int(readUInt32(at: eocdOffset + 12))
        let centralDirOffset = Int(readUInt32(at: eocdOffset + 16))
        #expect(centralDirOffset + centralDirSize == eocdOffset)

        var entries: [ParsedZipEntry] = []
        var cursor = centralDirOffset
        for _ in 0..<entryCount {
            // Central Directory File Header (PK\x01\x02)
            #expect(readUInt32(at: cursor) == 0x0201_4B50)
            let method = readUInt16(at: cursor + 10)
            let crc = readUInt32(at: cursor + 16)
            let compSize = readUInt32(at: cursor + 20)
            let uncompSize = readUInt32(at: cursor + 24)
            let nameLen = Int(readUInt16(at: cursor + 28))
            let extraLen = Int(readUInt16(at: cursor + 30))
            let commentLen = Int(readUInt16(at: cursor + 32))
            let localOffset = Int(readUInt32(at: cursor + 42))
            let cdNameData = data.subdata(in: (cursor + 46)..<(cursor + 46 + nameLen))
            let cdName = String(decoding: cdNameData, as: UTF8.self)
            cursor += 46 + nameLen + extraLen + commentLen

            // Local File Header (PK\x03\x04)
            #expect(readUInt32(at: localOffset) == 0x0403_4B50)
            let localMethod = readUInt16(at: localOffset + 8)
            let localCRC = readUInt32(at: localOffset + 14)
            let localCompSize = readUInt32(at: localOffset + 18)
            let localUncompSize = readUInt32(at: localOffset + 22)
            let localNameLen = Int(readUInt16(at: localOffset + 26))
            let localExtraLen = Int(readUInt16(at: localOffset + 28))
            let localNameData = data.subdata(in: (localOffset + 30)..<(localOffset + 30 + localNameLen))
            let localName = String(decoding: localNameData, as: UTF8.self)

            #expect(localName == cdName)
            #expect(localMethod == method)
            #expect(localCRC == crc)
            #expect(localCompSize == compSize)
            #expect(localUncompSize == uncompSize)

            let payloadStart = localOffset + 30 + localNameLen + localExtraLen
            let payloadEnd = payloadStart + Int(localCompSize)
            let payload = data.subdata(in: payloadStart..<payloadEnd)
            #expect(ZipArchive.crc32(payload) == crc)

            entries.append(ParsedZipEntry(
                name: cdName,
                crc32: crc,
                compressedSize: compSize,
                uncompressedSize: uncompSize,
                method: method,
                data: payload
            ))
        }
        #expect(cursor == eocdOffset)
        return entries
    }

    // MARK: - ZipArchive tests

    @Test func zipArchiveCRC32MatchesStandardIEEEVector() {
        #expect(ZipArchive.crc32(Data("123456789".utf8)) == 0xCBF4_3926)
        #expect(ZipArchive.crc32(Data()) == 0x0000_0000)
    }

    @Test func zipArchiveWritesValidPKZIPVerifiedByParserAndPythonZipfile() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-zip-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let zipURL = dir.appendingPathComponent("sample.zip")
        let reportBytes = Data("Voxt Diagnostics\nHello 世界\n".utf8)
        let jsonBytes = Data("{\"ok\":true}\n".utf8)
        let wavBytes = WAV.encode([0.0, 0.25, -0.25, 0.5, -0.5], sampleRate: 16_000)

        try ZipArchive.write(entries: [
            ("report.txt", reportBytes),
            ("config.json", jsonBytes),
            ("audio/raw.wav", wavBytes),
        ], to: zipURL)

        let rawZip = try Data(contentsOf: zipURL)
        // Starts with PK\x03\x04 local file header signature
        #expect(rawZip.prefix(4) == Data([0x50, 0x4B, 0x03, 0x04]))

        let parsed = try parseStoredZip(rawZip)
        #expect(parsed.count == 3)
        #expect(parsed.map(\.name) == ["report.txt", "config.json", "audio/raw.wav"])
        #expect(parsed[0].method == 0)
        #expect(parsed[0].data == reportBytes)
        #expect(parsed[1].data == jsonBytes)
        #expect(parsed[2].data == wavBytes)

        #if os(macOS)
        // Cross-verify using system python3 zipfile module (tests CRC + headers independently).
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        proc.arguments = [
            "-c",
            """
            import sys, zipfile
            with zipfile.ZipFile(sys.argv[1], 'r') as zf:
                bad = zf.testzip()
                assert bad is None, f"corrupt entry: {bad}"
                assert zf.namelist() == ['report.txt', 'config.json', 'audio/raw.wav']
                assert zf.read('report.txt').decode('utf-8') == 'Voxt Diagnostics\\nHello 世界\\n'
                assert len(zf.read('audio/raw.wav')) == int(sys.argv[2])
            """,
            zipURL.path,
            "\(wavBytes.count)",
        ]
        try proc.run()
        proc.waitUntilExit()
        #expect(proc.terminationStatus == 0)
        #endif
    }

    @Test func zipArchiveRejectsEmptyEntryName() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-zip-err-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        #expect(throws: ZipArchiveError.invalidEntryName("")) {
            try ZipArchive.write(entries: [("", Data("x".utf8))], to: dir.appendingPathComponent("bad.zip"))
        }
    }

    // MARK: - DiagnosticsTimeRange filtering tests

    @Test func timeRangeFiltersBothMainAppAndKeyboardEventsAccurately() {
        var cal = Calendar(identifier: .gregorian)
        cal.timeZone = TimeZone(secondsFromGMT: 0)!
        let now = cal.date(from: DateComponents(year: 2026, month: 12, day: 13, hour: 15, minute: 0, second: 0))!

        let log = DiagnosticsLog(maxEvents: 50)
        log.setConfig(DiagnosticsConfig(enabled: true))

        // Main-app events at various ages
        log.record(.session, "ev.2m", timestamp: now.addingTimeInterval(-2 * 60))
        log.record(.session, "ev.20m", timestamp: now.addingTimeInterval(-20 * 60))
        log.record(.session, "ev.90m", timestamp: now.addingTimeInterval(-90 * 60))
        log.record(.session, "ev.5h", timestamp: now.addingTimeInterval(-5 * 3600))
        log.record(.session, "ev.yesterday", timestamp: now.addingTimeInterval(-26 * 3600))

        // Keyboard extension events at matching ages
        let kbEvents: [DictationChannel.KeyboardDiagnosticEntry] = [
            DictationChannel.KeyboardDiagnosticEntry(timestamp: now.addingTimeInterval(-3 * 60), event: "kb.3m", detail: "recent"),
            DictationChannel.KeyboardDiagnosticEntry(timestamp: now.addingTimeInterval(-25 * 60), event: "kb.25m", detail: "halfhour"),
            DictationChannel.KeyboardDiagnosticEntry(timestamp: now.addingTimeInterval(-100 * 60), event: "kb.100m", detail: "twohours"),
            DictationChannel.KeyboardDiagnosticEntry(timestamp: now.addingTimeInterval(-25 * 3600), event: "kb.yesterday", detail: "old"),
        ]

        // 5 minutes
        let r5 = log.exportReport(
            appVersion: "2.0.0 (40)",
            osVersion: "iOS 27.0",
            speechEngine: "onDevice",
            llmPreset: "openai",
            keyboardEvents: kbEvents,
            timeRange: .last5Minutes,
            now: now
        )
        #expect(r5.contains("ev.2m"))
        #expect(!r5.contains("ev.20m"))
        #expect(r5.contains("kb.3m"))
        #expect(!r5.contains("kb.25m"))
        #expect(r5.contains("Events (1):"))
        #expect(r5.contains("Keyboard Extension Diagnostics (1)"))

        // 30 minutes
        let r30 = log.exportReport(
            appVersion: "2.0.0 (40)",
            osVersion: "iOS 27.0",
            speechEngine: "onDevice",
            llmPreset: "openai",
            keyboardEvents: kbEvents,
            timeRange: .last30Minutes,
            now: now
        )
        #expect(r30.contains("ev.2m"))
        #expect(r30.contains("ev.20m"))
        #expect(!r30.contains("ev.90m"))
        #expect(r30.contains("kb.3m"))
        #expect(r30.contains("kb.25m"))
        #expect(!r30.contains("kb.100m"))

        // 2 hours
        let r2h = log.exportReport(
            appVersion: "2.0.0 (40)",
            osVersion: "iOS 27.0",
            speechEngine: "onDevice",
            llmPreset: "openai",
            keyboardEvents: kbEvents,
            timeRange: .last2Hours,
            now: now
        )
        #expect(r2h.contains("ev.90m"))
        #expect(!r2h.contains("ev.5h"))
        #expect(r2h.contains("kb.100m"))
        #expect(!r2h.contains("kb.yesterday"))

        // Today (calendar-based start of day)
        #expect(log.filteredEvents(in: .today, now: now, calendar: cal).map(\.name) == ["ev.2m", "ev.20m", "ev.90m", "ev.5h"])
        #expect(DiagnosticsLog.filterKeyboardEvents(kbEvents, in: .today, now: now, calendar: cal).map(\.event) == ["kb.3m", "kb.25m", "kb.100m"])

        // All
        let rAll = log.exportReport(
            appVersion: "2.0.0 (40)",
            osVersion: "iOS 27.0",
            speechEngine: "onDevice",
            llmPreset: "openai",
            keyboardEvents: kbEvents,
            timeRange: .all,
            now: now
        )
        #expect(rAll.contains("ev.yesterday"))
        #expect(rAll.contains("kb.yesterday"))
        #expect(rAll.contains("Events (5):"))
        #expect(rAll.contains("Keyboard Extension Diagnostics (4)"))
    }

    // MARK: - DiagnosticsConfigSnapshot prompt gating tests

    @Test func configSnapshotIncludesPromptsOnlyWhenIncludePromptsEnabled() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-snap-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: dir) }

        let snapshot = DiagnosticsConfigSnapshot(
            speechEngine: "remote",
            speechPreset: "openai",
            speechModel: "gpt-4o-mini-transcribe",
            speechEndpoint: "https://user:pass@api.example.com/v1/audio?api_key=sk-secret-999&mode=fast",
            llmPreset: "openai",
            llmModel: "gpt-4.1-mini",
            llmBaseURL: "https://api.openai.com/v1",
            mainLanguage: "zh",
            otherLanguages: ["en", "ja"],
            transcribeCleanup: true,
            transcribeStructure: true,
            translateCleanup: true,
            translateTargetLanguage: "en",
            dictionaryTermCount: 12,
            liveStreamingEnabled: true,
            speculativeHeadStartEnabled: false,
            predictedOutputsEnabled: true,
            experimentalInKeyboardMic: true,
            transcribeSystemPrompt: "SECRET_TRANSCRIBE_SYSTEM_PROMPT",
            translateSystemPrompt: "SECRET_TRANSLATE_SYSTEM_PROMPT",
            customTranscribeRules: "CUSTOM_TRANSCRIBE_RULE",
            customTranslateRules: "CUSTOM_TRANSLATE_RULE"
        )

        let log = DiagnosticsLog(maxEvents: 50, audioComparisonDir: dir.appendingPathComponent("audio"))

        // 1. includePrompts == false -> prompts omitted from both report.txt and config.json; URL secret redacted
        log.setConfig(DiagnosticsConfig(enabled: true, includeTextContent: false, includePrompts: false, includeAudioDiagnostics: false))
        let redactedReport = log.exportReport(
            appVersion: "2.0.0 (41)",
            osVersion: "iOS 27.0",
            speechEngine: "remote",
            llmPreset: "openai",
            snapshot: snapshot
        )
        #expect(redactedReport.contains("--- Configuration Snapshot ---"))
        #expect(redactedReport.contains("gpt-4o-mini-transcribe"))
        #expect(redactedReport.contains("gpt-4.1-mini"))
        #expect(redactedReport.contains("terms=12"))
        #expect(redactedReport.contains("experimentalInKeyboardMic=true"))
        #expect(!redactedReport.contains("--- Active Prompts ---"))
        #expect(!redactedReport.contains("SECRET_TRANSCRIBE_SYSTEM_PROMPT"))
        #expect(!redactedReport.contains("SECRET_TRANSLATE_SYSTEM_PROMPT"))
        #expect(!redactedReport.contains("CUSTOM_TRANSCRIBE_RULE"))
        #expect(!redactedReport.contains("CUSTOM_TRANSLATE_RULE"))
        #expect(!redactedReport.contains("sk-secret-999"))
        #expect(!redactedReport.contains("user:pass"))

        let redactedBundleURL = try log.exportBundle(
            appVersion: "2.0.0",
            build: "41",
            speechSummary: "remote",
            llmSummary: "openai",
            snapshot: snapshot,
            to: dir.appendingPathComponent("out-redacted")
        )
        let redactedEntries = try parseStoredZip(Data(contentsOf: redactedBundleURL))
        let redactedConfigJSON = try #require(redactedEntries.first(where: { $0.name == "config.json" })?.data)
        let redactedJSONString = String(decoding: redactedConfigJSON, as: UTF8.self)
        #expect(!redactedJSONString.contains("SECRET_TRANSCRIBE_SYSTEM_PROMPT"))
        #expect(!redactedJSONString.contains("CUSTOM_TRANSCRIBE_RULE"))
        #expect(!redactedJSONString.contains("sk-secret-999"))
        let decodedRedacted = try JSONDecoder().decode(DiagnosticsConfigSnapshot.self, from: redactedConfigJSON)
        #expect(decodedRedacted.transcribeSystemPrompt == nil)
        #expect(decodedRedacted.translateSystemPrompt == nil)
        #expect(decodedRedacted.customTranscribeRules == nil)
        #expect(decodedRedacted.customTranslateRules == nil)
        #expect(decodedRedacted.dictionaryTermCount == 12)

        // 2. includePrompts == true -> prompts included in both report.txt and config.json
        log.setConfig(DiagnosticsConfig(enabled: true, includeTextContent: false, includePrompts: true, includeAudioDiagnostics: false))
        let fullReport = log.exportReport(
            appVersion: "2.0.0 (41)",
            osVersion: "iOS 27.0",
            speechEngine: "remote",
            llmPreset: "openai",
            snapshot: snapshot
        )
        #expect(fullReport.contains("--- Active Prompts ---"))
        #expect(fullReport.contains("SECRET_TRANSCRIBE_SYSTEM_PROMPT"))
        #expect(fullReport.contains("SECRET_TRANSLATE_SYSTEM_PROMPT"))
        #expect(fullReport.contains("CUSTOM_TRANSCRIBE_RULE"))
        #expect(fullReport.contains("CUSTOM_TRANSLATE_RULE"))

        let fullBundleURL = try log.exportBundle(
            appVersion: "2.0.0",
            build: "41",
            speechSummary: "remote",
            llmSummary: "openai",
            snapshot: snapshot,
            to: dir.appendingPathComponent("out-full")
        )
        let fullEntries = try parseStoredZip(Data(contentsOf: fullBundleURL))
        let fullConfigJSON = try #require(fullEntries.first(where: { $0.name == "config.json" })?.data)
        let decodedFull = try JSONDecoder().decode(DiagnosticsConfigSnapshot.self, from: fullConfigJSON)
        #expect(decodedFull.transcribeSystemPrompt == "SECRET_TRANSCRIBE_SYSTEM_PROMPT")
        #expect(decodedFull.translateSystemPrompt == "SECRET_TRANSLATE_SYSTEM_PROMPT")
        #expect(decodedFull.customTranscribeRules == "CUSTOM_TRANSCRIBE_RULE")
        #expect(decodedFull.customTranslateRules == "CUSTOM_TRANSLATE_RULE")
    }

    @Test func configSnapshotConvenienceInitMapsAppSettings() {
        var settings = AppSettings()
        settings.speech.engine = .remote
        settings.speech.preset = "groq"
        settings.speech.model = "whisper-large-v3"
        settings.languageModel.preset = "anthropic"
        settings.languageModel.model = "claude-sonnet-4-5"
        settings.general.mainLanguage = "en"
        settings.general.otherLanguages = ["zh"]
        settings.transcribe.prompt = "Keep bullets"
        settings.translate.targetLanguage = "ja"
        settings.developer.experimentalInKeyboardMic = true
        settings.dictionary.terms = [Term(term: "Voxt")]

        let snap = DiagnosticsConfigSnapshot(settings: settings)
        #expect(snap.speechEngine == "remote")
        #expect(snap.speechPreset == "groq")
        #expect(snap.speechModel == "whisper-large-v3")
        #expect(snap.llmPreset == "anthropic")
        #expect(snap.llmModel == "claude-sonnet-4-5")
        #expect(snap.mainLanguage == "en")
        #expect(snap.otherLanguages == ["zh"])
        #expect(snap.translateTargetLanguage == "ja")
        #expect(snap.dictionaryTermCount == 1)
        #expect(snap.experimentalInKeyboardMic == true)
        #expect(snap.customTranscribeRules == "Keep bullets")
    }

    // MARK: - exportBundle packaging tests

    @Test func exportBundlePackagesReportConfigAndAudioWavsIntoZipAndReferencesAudioInReport() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-bundle-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let audioDir = root.appendingPathComponent("audio-cache", isDirectory: true)
        let exportDir = root.appendingPathComponent("exports", isDirectory: true)

        let log = DiagnosticsLog(maxEvents: 50, audioComparisonDir: audioDir)
        log.setConfig(DiagnosticsConfig(
            enabled: true,
            includeTextContent: false,
            includePrompts: true,
            includeAudioDiagnostics: true
        ))

        let now = Date(timeIntervalSince1970: 1_797_180_000)
        log.record(.audio, "audio.capture", durationMs: 1200, fields: ["durMs": "1200"], timestamp: now.addingTimeInterval(-30))
        log.record(.asr, "asr.old", timestamp: now.addingTimeInterval(-7200))

        // Save raw + cleaned snapshots via DiagnosticsLog plus an extra timestamped WAV file.
        let rawSamples = [Float](repeating: 0.12, count: 1600)
        let cleanedSamples = [Float](repeating: 0.24, count: 1600)
        log.saveRawAudioSnapshot(samples: rawSamples)
        log.saveCleanedAudioSnapshot(samples: cleanedSamples)

        let extraWAV = WAV.encode([Float](repeating: -0.1, count: 800), sampleRate: 16_000)
        let extraURL = audioDir.appendingPathComponent("20261213-163000-take.wav")
        try extraWAV.write(to: extraURL, options: .atomic)

        let kb = [
            DictationChannel.KeyboardDiagnosticEntry(timestamp: now.addingTimeInterval(-10), event: "kb.mic.tap", detail: "ok"),
            DictationChannel.KeyboardDiagnosticEntry(timestamp: now.addingTimeInterval(-7200), event: "kb.stale", detail: "old"),
        ]
        let snap = DiagnosticsConfigSnapshot(
            speechEngine: "onDevice",
            speechPreset: "apple",
            llmPreset: "openai",
            llmModel: "gpt-4.1-mini",
            mainLanguage: "en",
            customTranscribeRules: "Keep concise"
        )

        let bundleURL = try log.exportBundle(
            appVersion: "2.0.0",
            build: "45",
            osVersion: "iOS 27.0",
            speechSummary: "onDevice",
            llmSummary: "openai",
            keyboardEvents: kb,
            timeRange: .last5Minutes,
            snapshot: snap,
            now: now,
            to: exportDir
        )

        #expect(bundleURL.pathExtension == "zip")
        #expect(bundleURL.lastPathComponent.hasPrefix("voxt-diagnostics-"))
        #expect(FileManager.default.fileExists(atPath: bundleURL.path))

        let entries = try parseStoredZip(Data(contentsOf: bundleURL))
        let names = entries.map(\.name)
        #expect(names == [
            "report.txt",
            "config.json",
            "events.json",
            "eval_samples.json",
            "performance_metrics.json",
            "audio/raw.wav",
            "audio/cleaned.wav",
            "audio/20261213-163000-take.wav",
        ])

        let report = String(decoding: try #require(entries.first(where: { $0.name == "report.txt" })?.data), as: UTF8.self)
        #expect(report.contains("App: 2.0.0 (45)"))
        #expect(report.contains("--- Configuration Snapshot ---"))
        #expect(report.contains("--- Active Prompts ---"))
        #expect(report.contains("Keep concise"))
        #expect(report.contains("--- Audio References ---"))
        #expect(report.contains("audio/raw.wav"))
        #expect(report.contains("audio/cleaned.wav"))
        #expect(report.contains("audio/20261213-163000-take.wav"))
        #expect(report.contains("audio.capture"))
        #expect(!report.contains("asr.old"))
        #expect(report.contains("kb.mic.tap"))
        #expect(!report.contains("kb.stale"))

        // Verify audio WAV payloads match disk bytes exactly.
        let diskRaw = try Data(contentsOf: audioDir.appendingPathComponent("voxt-last-raw.wav"))
        let diskCleaned = try Data(contentsOf: audioDir.appendingPathComponent("voxt-last-cleaned.wav"))
        #expect(entries.first(where: { $0.name == "audio/raw.wav" })?.data == diskRaw)
        #expect(entries.first(where: { $0.name == "audio/cleaned.wav" })?.data == diskCleaned)
        #expect(entries.first(where: { $0.name == "audio/20261213-163000-take.wav" })?.data == extraWAV)

        // Verify config.json decodes cleanly.
        let configData = try #require(entries.first(where: { $0.name == "config.json" })?.data)
        let decodedSnap = try JSONDecoder().decode(DiagnosticsConfigSnapshot.self, from: configData)
        #expect(decodedSnap == snap)
    }

    @Test func exportBundleRespectsPreferZipFalseForTextOnlyReport() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-txt-bundle-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }

        let log = DiagnosticsLog(maxEvents: 20, audioComparisonDir: root.appendingPathComponent("audio"))
        log.setConfig(DiagnosticsConfig(enabled: true, includeAudioDiagnostics: false))
        log.record(.app, "app.launch")

        let txtURL = try log.exportBundle(
            appVersion: "2.0.0",
            build: "45",
            speechSummary: "onDevice",
            llmSummary: "openai",
            preferZip: false,
            to: root.appendingPathComponent("out")
        )
        #expect(txtURL.pathExtension == "txt")
        let content = try String(contentsOf: txtURL, encoding: .utf8)
        #expect(content.contains("App: 2.0.0 (45)"))
        #expect(content.contains("app.launch"))
        #expect(!content.contains("--- Audio References ---"))
    }

    @Test func diagnosticsRedactorMasksPIIAndSecrets() {
        let raw = "联系 alice@example.com 或 13812345678，key 是 sk-testSecretToken1234567890，路径 /Users/demo/secret.txt，访问 https://internal.example.com/a?token=xyz"
        let res = DiagnosticsRedactor.anonymize(raw)
        #expect(!res.text.contains("alice@example.com"))
        #expect(!res.text.contains("13812345678"))
        #expect(!res.text.contains("sk-testSecretToken1234567890"))
        #expect(!res.text.contains("/Users/demo/secret.txt"))
        #expect(!res.text.contains("internal.example.com"))
        #expect(res.text.contains("[EMAIL]"))
        #expect(res.text.contains("[PHONE]"))
        #expect(res.text.contains("[SECRET]"))
        #expect(res.text.contains("[PATH]"))
        #expect(res.text.contains("[URL]"))
        #expect(Set(res.categories).isSuperset(of: ["email", "phone", "secret", "path", "url"]))
    }

    @Test func singleEntryDebugBundlePackagesAudioEvalSampleAndAnonymizesWhenRequested() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-single-case-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let wavURL = root.appendingPathComponent("sample.wav")
        let wavBytes = WAV.encode([Float](repeating: 0.15, count: 1600), sampleRate: 16_000)
        try wavBytes.write(to: wavURL, options: .atomic)

        let now = Date(timeIntervalSince1970: 1_797_180_000)
        let entry = HistoryEntry(
            id: UUID(),
            date: now,
            feature: .transcribe,
            speech: "呃把那个报表发给 bob@example.com 手机号 13900139000",
            result: "把报表发给 bob@example.com，手机号 13900139000。",
            seconds: 4.2
        )
        let kb = [
            DictationChannel.KeyboardDiagnosticEntry(
                timestamp: now.addingTimeInterval(-3),
                event: "kb.webkit.audio",
                detail: "p10FloorDB=-51.0 p90SpeechDB=-41.8 estSNRDB=9.2 clipped=0 rawMs=4200 startMs=28 gainDB=+13.0"
            ),
            DictationChannel.KeyboardDiagnosticEntry(
                timestamp: now.addingTimeInterval(-1),
                event: "kb.webkit.timing",
                detail: "path=realtime wsMs=540 turns=2 headStart=miss stopToAudioMs=30 wavKB=0 asrMs=600 llmMs=900 llmStatus=ok llmModel=gpt-4.1-mini totalStopMs=1530"
            ),
            DictationChannel.KeyboardDiagnosticEntry(
                timestamp: now,
                event: "kb.webkit.text",
                detail: "raw=呃把那个报表发给 bob@example.com 手机号 13900139000 | out=把报表发给 bob@example.com，手机号 13900139000。"
            ),
        ]

        let log = DiagnosticsLog(maxEvents: 20, audioComparisonDir: root.appendingPathComponent("audio-cache"))
        let zipURL = try log.exportSingleEntryBundle(
            entry: entry,
            audioWAVURL: wavURL,
            appVersion: "1.0.0 (64)",
            osVersion: "iOS 27.2",
            speechSummary: "Soniox",
            llmSummary: "siliconflow",
            keyboardEvents: kb,
            snapshot: DiagnosticsConfigSnapshot(speechEngine: "remote", speechPreset: "soniox", llmPreset: "custom", mainLanguage: "zh"),
            anonymize: true,
            now: now,
            to: root.appendingPathComponent("out")
        )

        #expect(zipURL.lastPathComponent.hasPrefix("voxt-case-"))
        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        let names = entries.map { $0.name }
        #expect(names == ["report.txt", "config.json", "eval_samples.json", "audio/raw.wav"])
        #expect(entries.first(where: { $0.name == "audio/raw.wav" })?.data == wavBytes)

        let evalData = try #require(entries.first(where: { $0.name == "eval_samples.json" })?.data)
        let bundle = try JSONDecoder().decode(DiagnosticsEvalBundle.self, from: evalData)
        #expect(bundle.anonymized == true)
        #expect(bundle.samples.count == 1)
        let sample = try #require(bundle.samples.first)
        #expect(sample.audioFile == "audio/raw.wav")
        #expect(sample.audioStats?.estSNRDB == 9.2)
        #expect(sample.timing?.totalStopMs == 1530)
        #expect(!sample.rawASR.contains("bob@example.com"))
        #expect(!sample.cleanedOutput.contains("13900139000"))
        #expect(sample.cleanedOutput.contains("[EMAIL]"))
        #expect(sample.cleanedOutput.contains("[PHONE]"))
    }

    @Test func exportSingleEntryBundlePreservesBreakdownInJSONAndReport() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-case-bd-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let bd = PerformanceStageBreakdown(
            pathKind: .remote,
            dspEngine: "swift_hpf_norm",
            dspMs: 9,
            asrMs: 760,
            llmMs: 240,
            asrSubStages: [
                .init(kind: .encode, ms: 12),
                .init(kind: .asrServerWait, ms: 710),
            ],
            llmSubStages: [
                .init(kind: .llmFirstToken, ms: 180),
            ],
            uploadBytes: 32_768,
            audioCodec: "m4a"
        )
        let metrics = HistoryPerformanceMetrics(
            totalMs: 1009,
            dspMs: 9,
            asrMs: 760,
            llmMs: 240,
            speechEngine: "moss",
            llmProvider: "openai",
            path: "keyboard_direct",
            breakdown: bd
        )
        let entry = HistoryEntry(
            feature: .transcribe,
            speech: "test speech",
            result: "Test speech.",
            seconds: 2.0,
            metrics: metrics
        )
        let log = DiagnosticsLog(maxEvents: 10, audioComparisonDir: root.appendingPathComponent("audio-cache"))
        let zipURL = try log.exportSingleEntryBundle(
            entry: entry,
            audioWAVURL: nil,
            appVersion: "1.0.0 (148)",
            osVersion: "iOS 27.0",
            speechSummary: "moss",
            llmSummary: "openai",
            to: root.appendingPathComponent("out")
        )
        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        let evalData = try #require(entries.first(where: { $0.name == "eval_samples.json" })?.data)
        let bundle = try JSONDecoder().decode(DiagnosticsEvalBundle.self, from: evalData)
        #expect(bundle.samples.first?.breakdown == bd)
        let reportData = try #require(entries.first(where: { $0.name == "report.txt" })?.data)
        let report = try #require(String(data: reportData, encoding: .utf8))
        #expect(report.contains("Breakdown: path=remote dspEngine=swift_hpf_norm dspMs=9"))
        #expect(report.contains("asrServerWait=710ms"))
        #expect(report.contains("llmFirstToken=180ms"))
    }

    @Test func exportBundleBackfillsArchivedHistoryAudioAndTextWhenOptedInAfterRecording() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-backfill-test-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let now = Date(timeIntervalSince1970: 1_765_000_200)
        let wavBytes = WAV.encode([0.0, 0.2, -0.2, 0.4, -0.4], sampleRate: 16_000)
        let archivedWAV = root.appendingPathComponent("archived-1.wav")
        try wavBytes.write(to: archivedWAV)

        // Simulate keyboard diagnostics logged BEFORE user turned on includeTextContent / includeAudioDiagnostics
        let kb: [DictationChannel.KeyboardDiagnosticEntry] = [
            DictationChannel.KeyboardDiagnosticEntry(
                timestamp: now.addingTimeInterval(-3),
                event: "kb.webkit.audio",
                detail: "p10FloorDB=-69.6 p90SpeechDB=-52.1 estSNRDB=17.5 clipped=0 rawMs=2365 startMs=295 gainDB=+0.0 hpf=stream"
            ),
            DictationChannel.KeyboardDiagnosticEntry(
                timestamp: now.addingTimeInterval(-1),
                event: "kb.webkit.timing",
                detail: "path=realtime codec=stream wsMs=376 turns=1 headStart=miss stopToAudioMs=18 wavKB=0 asrMs=323 llmMs=1796 llmStatus=ok llmModel=gpt-4.1-mini totalStopMs=2137"
            ),
            DictationChannel.KeyboardDiagnosticEntry(
                timestamp: now.addingTimeInterval(-1),
                event: "kb.webkit.recovery",
                detail: "chars=13"
            ),
        ]

        let entry = HistoryEntry(
            id: UUID(),
            date: now.addingTimeInterval(-1),
            feature: .transcribe,
            speech: "他好像没有自动继续",
            result: "它好像没有自动继续。",
            seconds: 2.365
        )

        // Empty temp audioComparisonDir — simulates opening Diagnostics & toggling switches AFTER recording
        let log = DiagnosticsLog(maxEvents: 20, audioComparisonDir: root.appendingPathComponent("empty-temp-audio"))
        log.setConfig(DiagnosticsConfig(
            enabled: true,
            includeTextContent: true,
            includePrompts: false,
            includeAudioDiagnostics: true
        ))

        let zipURL = try log.exportBundle(
            appVersion: "1.0.0 (92)",
            osVersion: "iOS 27.3",
            speechSummary: "Soniox",
            llmSummary: "openai",
            keyboardEvents: kb,
            timeRange: .last5Minutes,
            snapshot: DiagnosticsConfigSnapshot(speechEngine: "remote", speechPreset: "soniox", llmPreset: "openai", mainLanguage: "zh"),
            extraAudioFiles: [DiagnosticsLog.AudioSnapshotReference(
                archivePath: "audio/raw.wav",
                fileURL: archivedWAV,
                byteCount: wavBytes.count,
                capturedAt: entry.date
            )],
            recentHistoryEntries: [entry],
            preferZip: true,
            anonymize: false,
            now: now,
            to: root.appendingPathComponent("out")
        )

        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        #expect(entries.contains(where: { $0.name == "audio/raw.wav" && $0.data == wavBytes }))

        let evalData = try #require(entries.first(where: { $0.name == "eval_samples.json" })?.data)
        let bundle = try JSONDecoder().decode(DiagnosticsEvalBundle.self, from: evalData)
        #expect(bundle.samples.count == 1)
        let sample = try #require(bundle.samples.first)
        #expect(sample.audioFile == "audio/raw.wav")
        #expect(sample.rawASR == "他好像没有自动继续")
        #expect(sample.cleanedOutput == "它好像没有自动继续。")
    }

    @Test func exportSingleEntryBundleCompressesLongAudioToM4AAndUsesHistoryMetrics() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-single-m4a-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        // 6 seconds of 16 kHz audio (~192 KB WAV -> ~24 KB M4A on demand).
        let samples = (0..<(6 * 16_000)).map { sin(Float($0) * 0.05) * 0.25 }
        let wavBytes = WAV.encode(samples, sampleRate: 16_000)
        let wavURL = root.appendingPathComponent("long-case.wav")
        try wavBytes.write(to: wavURL)

        let metrics = HistoryPerformanceMetrics(
            totalMs: 3_720,
            dspMs: 140,
            asrMs: 1_120,
            llmMs: 2_460,
            speechEngine: "Qwen3-ASR 1.7B (ANE)",
            llmProvider: "openai",
            path: "stream",
            headStart: "miss",
            tokPerSec: 23.4,
            rtf: 0.175,
            ttftMs: 420,
            chunks: 3
        )
        let entry = HistoryEntry(
            id: UUID(),
            date: Date(timeIntervalSince1970: 1_765_000_500),
            feature: .transcribe,
            speech: "Hello world",
            result: "Hello, world.",
            seconds: 6.0,
            metrics: metrics
        )

        let log = DiagnosticsLog(maxEvents: 10, audioComparisonDir: root.appendingPathComponent("audio-cache"))
        let zipURL = try log.exportSingleEntryBundle(
            entry: entry,
            audioWAVURL: wavURL,
            appVersion: "1.0.0 (101)",
            osVersion: "iOS 27.3",
            speechSummary: "Qwen3-ASR 1.7B (ANE)",
            llmSummary: "openai",
            keyboardEvents: [],
            snapshot: DiagnosticsConfigSnapshot(speechEngine: "onDevice", llmPreset: "openai", mainLanguage: "zh"),
            anonymize: false,
            now: Date(timeIntervalSince1970: 1_765_000_510),
            to: root.appendingPathComponent("out")
        )

        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        let audioEntry = try #require(entries.first(where: { $0.name == "audio/raw.m4a" }))
        // Lossless ALAC .m4a must be strictly smaller than raw PCM16 WAV (zero quality loss!).
        #expect(audioEntry.data.count < wavBytes.count)
        #expect(audioEntry.data.count >= 12)

        let reportText = String(decoding: try #require(entries.first(where: { $0.name == "report.txt" })?.data), as: UTF8.self)
        #expect(reportText.contains("Timing:"))
        #expect(reportText.contains("asrMs=1120"))
        #expect(reportText.contains("llmMs=2460"))
        #expect(reportText.contains("totalStopMs=3720"))

        let evalData = try #require(entries.first(where: { $0.name == "eval_samples.json" })?.data)
        let bundle = try JSONDecoder().decode(DiagnosticsEvalBundle.self, from: evalData)
        let sample = try #require(bundle.samples.first)
        #expect(sample.audioFile == "audio/raw.m4a")
        #expect(sample.timing?.asrMs == 1_120)
        #expect(sample.timing?.llmMs == 2_460)
        #expect(sample.timing?.totalStopMs == 3_720)
        #expect(sample.timing?.path == "stream")
    }

    @Test func exportSingleEntryBundlePackagesDualTrackALACRawAndCleanedWithDSPReport() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-dual-alac-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        // 2 seconds of realistic speech-like audio (both raw and cleaned).
        let rawSamples = (0..<(2 * 16_000)).map { sin(Float($0) * 0.04) * 0.18 + sin(Float($0) * 0.19) * 0.04 }
        let cleanedSamples = (0..<(2 * 16_000)).map { sin(Float($0) * 0.04) * 0.24 }
        let rawWAV = WAV.encode(rawSamples, sampleRate: 16_000)
        let cleanedWAV = WAV.encode(cleanedSamples, sampleRate: 16_000)
        let rawURL = root.appendingPathComponent("raw.wav")
        let cleanedURL = root.appendingPathComponent("cleaned.wav")
        try rawWAV.write(to: rawURL)
        try cleanedWAV.write(to: cleanedURL)

        // Direct ALAC lossless encoder contract check: smaller than raw PCM16 & valid MP4 ftyp header.
        let rawPCM = WAV.encodePCM16(rawSamples[...])
        let alac = try #require(AudioCompressor.compressPCM16ToALAC(pcm16: rawPCM))
        #expect(alac.count < rawPCM.count)
        #expect(alac[4] == 0x66 && alac[5] == 0x74 && alac[6] == 0x79 && alac[7] == 0x70)

        let dspReport = AudioCleanReport(
            preFloorDB: -31.4,
            preSNRDB: 19.2,
            floorDB: -33.2,
            postSNRDB: 20.5,
            gainDB: 2.5,
            denoiseWetMix: 0.19,
            denoiseTrigger: "floor",
            processMs: 42.0
        )
        let entry = HistoryEntry(
            id: UUID(),
            date: Date(timeIntervalSince1970: 1_765_000_600),
            feature: .transcribe,
            speech: "noisy sample",
            result: "Noisy sample.",
            seconds: 2.0
        )

        let log = DiagnosticsLog(maxEvents: 10, audioComparisonDir: root.appendingPathComponent("audio-cache"))
        let zipURL = try log.exportSingleEntryBundle(
            entry: entry,
            audioWAVURL: rawURL,
            cleanedAudioWAVURL: cleanedURL,
            dspReport: dspReport,
            appVersion: "1.0.0 (102)",
            osVersion: "iOS 27.3",
            speechSummary: "Qwen3-ASR 1.7B (ANE)",
            llmSummary: "openai",
            keyboardEvents: [],
            snapshot: DiagnosticsConfigSnapshot(speechEngine: "onDevice", llmPreset: "openai", mainLanguage: "zh"),
            anonymize: false,
            now: Date(timeIntervalSince1970: 1_765_000_610),
            to: root.appendingPathComponent("out")
        )

        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        let rawEntry = try #require(entries.first(where: { $0.name == "audio/raw.m4a" }))
        let cleanedEntry = try #require(entries.first(where: { $0.name == "audio/cleaned.m4a" }))
        #expect(rawEntry.data.count < rawWAV.count)
        #expect(cleanedEntry.data.count < cleanedWAV.count)

        let reportText = String(decoding: try #require(entries.first(where: { $0.name == "report.txt" })?.data), as: UTF8.self)
        #expect(reportText.contains("DSP:"))
        #expect(reportText.contains("wetMix=0.19"))
        #expect(reportText.contains("audio/raw.m4a"))
        #expect(reportText.contains("audio/cleaned.m4a"))
    }

    @Test func exportSingleEntryBundleDoesNotSpliceUnrelatedKeyboardTextIntoFailedTake() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-failed-take-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let base = Date(timeIntervalSince1970: 1_765_001_000)
        let failedEntry = HistoryEntry(
            id: UUID(),
            date: base,
            feature: .transcribe,
            speech: "",
            result: "",
            warning: "没有听到语音。",
            seconds: 23.9
        )
        let unrelatedKB: [DictationChannel.KeyboardDiagnosticEntry] = [
            .init(timestamp: base.addingTimeInterval(-20), event: "kb.webkit.timing", detail: "path=realtime wsMs=483 turns=1 headStart=miss stopToAudioMs=21 wavKB=0 asrMs=322 llmMs=7399 llmStatus=ok llmModel=gpt-6-luna totalStopMs=7744"),
            .init(timestamp: base.addingTimeInterval(-19), event: "kb.webkit.text", detail: "raw=unrelated keyboard dictation | out=Unrelated keyboard dictation."),
        ]

        let log = DiagnosticsLog(maxEvents: 10, audioComparisonDir: root.appendingPathComponent("audio-cache"))
        let zipURL = try log.exportSingleEntryBundle(
            entry: failedEntry,
            audioWAVURL: nil,
            appVersion: "1.0.0 (109)",
            osVersion: "iOS 27.3",
            speechSummary: "Soniox",
            llmSummary: "codex",
            keyboardEvents: unrelatedKB,
            snapshot: DiagnosticsConfigSnapshot(speechEngine: "remote", llmPreset: "codex", mainLanguage: "zh"),
            anonymize: false,
            now: base.addingTimeInterval(5),
            to: root.appendingPathComponent("out")
        )
        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        let evalData = try #require(entries.first(where: { $0.name == "eval_samples.json" })?.data)
        let bundle = try JSONDecoder().decode(DiagnosticsEvalBundle.self, from: evalData)
        let sample = try #require(bundle.samples.first)
        #expect(sample.rawASR.isEmpty)
        #expect(sample.timing == nil)
        #expect(sample.warning == "没有听到语音。")
    }

    @Test func debugBundleExportsSystemEventsCrashesAndConnectorSummary() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-rich-diag-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)

        let crashDir = root.appendingPathComponent("crashes", isDirectory: true)
        let recorder = VoxtCrashRecorder(directory: crashDir)
        recorder.recordUncaughtException(
            name: "NSInvalidArgumentException",
            reason: "Simulated crash after Notion send",
            stack: ["0 Voxt 0x1001 sendEntryToConnector", "1 UIKitCore 0x2002 layoutSubviews"]
        )
        let artifacts = recorder.collectArtifacts()
        #expect(artifacts.contains(where: { $0.archivePath == "crashes/uncaught-exception.json" }))

        let log = DiagnosticsLog(maxEvents: 50, audioComparisonDir: root.appendingPathComponent("audio"))
        log.setConfig(DiagnosticsConfig(enabled: true))
        let base = Date(timeIntervalSince1970: 1_765_002_000)
        log.record(.connector, "mcp.send.start", fields: ["connector": "notion", "tool": "notion-create-pages"], timestamp: base)
        log.record(.connector, "mcp.send.ok", durationMs: 412, fields: ["connector": "notion", "hasURL": "true"], timestamp: base.addingTimeInterval(0.4))

        var snapshot = DiagnosticsConfigSnapshot(speechEngine: "remote", speechPreset: "soniox", llmPreset: "codex", mainLanguage: "zh")
        snapshot.providers = [DiagnosticsProviderSummary(id: "soniox", providerID: "soniox", supportsSpeech: true, supportsLanguage: false, enabledModelCount: 3)]
        snapshot.connectors = [DiagnosticsConnectorSummary(id: "notion", kind: "notion", connected: true, needsReconnect: false, defaultTool: "notion-create-pages", discoveredToolCount: 12, hasDestination: false)]

        let sys = DiagnosticsSystemSnapshot(
            deviceModel: "iPhone17,2",
            osVersion: "iOS 27.3",
            physicalMemoryGB: 8.0,
            availableDiskGB: 64.5,
            residentMemoryMB: 142.3,
            thermalState: "nominal",
            lowPowerMode: false,
            previousUncleanExit: true,
            historyCount: 42,
            unsentTakeCount: 3
        )

        let zipURL = try log.exportBundle(
            appVersion: "1.0.0",
            build: "113",
            speechSummary: "Soniox",
            llmSummary: "codex",
            timeRange: .last5Minutes,
            snapshot: snapshot,
            systemSnapshot: sys,
            crashArtifacts: artifacts,
            now: base.addingTimeInterval(3600), // intentionally outside 5m window to verify fallback breadcrumbs!
            to: root.appendingPathComponent("out")
        )

        let entries = try parseStoredZip(Data(contentsOf: zipURL))
        let names = Set(entries.map(\.name))
        #expect(names.contains("report.txt"))
        #expect(names.contains("config.json"))
        #expect(names.contains("system.json"))
        #expect(names.contains("events.json"))
        #expect(names.contains("crashes/uncaught-exception.json"))

        let reportText = String(decoding: try #require(entries.first(where: { $0.name == "report.txt" })?.data), as: UTF8.self)
        #expect(reportText.contains("--- System ---"))
        #expect(reportText.contains("previousUncleanExit=true"))
        #expect(reportText.contains("--- Crash Diagnostics (1) ---"))
        #expect(reportText.contains("NSInvalidArgumentException"))
        #expect(reportText.contains("mcp.send.ok"))

        let eventsData = try #require(entries.first(where: { $0.name == "events.json" })?.data)
        let eventsText = String(decoding: eventsData, as: UTF8.self)
        #expect(eventsText.contains("mcp.send.start"))
        #expect(eventsText.contains("mcp.send.ok"))

        let configText = String(decoding: try #require(entries.first(where: { $0.name == "config.json" })?.data), as: UTF8.self)
        #expect(configText.contains("notion-create-pages"))
    }

    @Test func developerAndDiagnosticsRowsAreVisibleByDefaultAndSearchable() {
        #expect(SettingsView.showsDeveloperRow(query: "") == true)
        #expect(SettingsView.showsDiagnosticsRow(query: "") == true)

        for q in ["log", "日志", "诊断", "export"] {
            #expect(SettingsView.showsDiagnosticsRow(query: q) == true, "Diagnostics should match \(q)")
        }
        #expect(SettingsView.showsDiagnosticsRow(query: "zzzz") == false)

        for q in ["developer", "开发者"] {
            #expect(SettingsView.showsDeveloperRow(query: q) == true, "Developer should match \(q)")
        }
        #expect(SettingsView.showsDeveloperRow(query: "zzzz") == false)
    }
}
