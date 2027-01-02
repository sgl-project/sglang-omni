import Foundation
import VoxtBridge

/// Built-in PII / secret scrubber for turning real user debug reports into
/// shareable, offline-eval-ready samples without leaking personal information.
public enum DiagnosticsRedactor {
    public struct Result: Equatable, Sendable {
        public let text: String
        public let categories: [String]
    }

    private struct Rule {
        let category: String
        let placeholder: String
        let regex: NSRegularExpression
    }

    private static let rules: [Rule] = {
        let specs: [(String, String, String)] = [
            // API keys, bearer tokens, GitHub/OpenAI/Google/Slack/Soniox-style secrets
            ("secret", "[SECRET]", #"(?i)\b(?:bearer\s+[A-Za-z0-9._\-]{16,}|sk-[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,}|xox[baprs]-[0-9A-Za-z\-]{16,})"#),
            // Email addresses
            ("email", "[EMAIL]", #"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"#),
            // URLs (http/https/ws/wss)
            ("url", "[URL]", #"\b(?:https?|wss?)://[^\s<>"'）】》]+"#),
            // Local macOS/Linux/Windows user paths
            ("path", "[PATH]", #"(?:/(?:Users|Volumes|home|private/var)/[^\s,;"'）】》]+|[A-Za-z]:\\Users\\[^\s,;"'）】》]+)"#),
            // IPv4 addresses
            ("ip", "[IP]", #"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"#),
            // International or mainland China / North America phone numbers
            ("phone", "[PHONE]", #"(?<!\d)(?:\+\d{1,3}[\s\-]?)?(?:1[3-9]\d[\s\-]?\d{4}[\s\-]?\d{4}|\(\d{3}\)[\s\-]?\d{3}[\s\-]?\d{4}|\d{3}[\s\-]\d{3}[\s\-]\d{4})(?!\d)"#),
            // Long numeric IDs / bank cards (13–19 digits)
            ("id", "[ID]", #"(?<!\d)\d{13,19}(?!\d)"#),
        ]
        return specs.compactMap { category, placeholder, pattern in
            guard let regex = try? NSRegularExpression(pattern: pattern) else { return nil }
            return Rule(category: category, placeholder: placeholder, regex: regex)
        }
    }()

    public static func anonymize(_ input: String) -> Result {
        guard !input.isEmpty else { return Result(text: input, categories: []) }
        var output = input
        var hit: [String] = []
        for rule in rules {
            let range = NSRange(output.startIndex..<output.endIndex, in: output)
            let matches = rule.regex.numberOfMatches(in: output, range: range)
            if matches > 0 {
                output = rule.regex.stringByReplacingMatches(
                    in: output,
                    range: range,
                    withTemplate: rule.placeholder
                )
                if !hit.contains(rule.category) {
                    hit.append(rule.category)
                }
            }
        }
        return Result(text: output, categories: hit)
    }
}

/// Structured per-utterance record written to `eval_samples.json` inside every
/// exported diagnostics ZIP so any shared debug bundle can be ingested into
/// offline ASR + LLM regression suites with a single command.
public struct DiagnosticsEvalSample: Codable, Equatable, Sendable {
    public struct AudioStats: Codable, Equatable, Sendable {
        public var p10FloorDB: Double?
        public var p90SpeechDB: Double?
        public var estSNRDB: Double?
        public var clipped: Int?
        public var rawMs: Int?
        public var startMs: Int?
        public var gainDB: Double?
        public var resumed: Bool?

        public init(
            p10FloorDB: Double? = nil,
            p90SpeechDB: Double? = nil,
            estSNRDB: Double? = nil,
            clipped: Int? = nil,
            rawMs: Int? = nil,
            startMs: Int? = nil,
            gainDB: Double? = nil,
            resumed: Bool? = nil
        ) {
            self.p10FloorDB = p10FloorDB
            self.p90SpeechDB = p90SpeechDB
            self.estSNRDB = estSNRDB
            self.clipped = clipped
            self.rawMs = rawMs
            self.startMs = startMs
            self.gainDB = gainDB
            self.resumed = resumed
        }
    }

    public struct Timing: Codable, Equatable, Sendable {
        public var path: String?
        public var wsMs: Int?
        public var turns: Int?
        public var headStart: String?
        public var stopToAudioMs: Int?
        public var wavKB: Int?
        public var asrMs: Int?
        public var llmMs: Int?
        public var llmStatus: String?
        public var llmModel: String?
        public var totalStopMs: Int?

        public init(
            path: String? = nil,
            wsMs: Int? = nil,
            turns: Int? = nil,
            headStart: String? = nil,
            stopToAudioMs: Int? = nil,
            wavKB: Int? = nil,
            asrMs: Int? = nil,
            llmMs: Int? = nil,
            llmStatus: String? = nil,
            llmModel: String? = nil,
            totalStopMs: Int? = nil
        ) {
            self.path = path
            self.wsMs = wsMs
            self.turns = turns
            self.headStart = headStart
            self.stopToAudioMs = stopToAudioMs
            self.wavKB = wavKB
            self.asrMs = asrMs
            self.llmMs = llmMs
            self.llmStatus = llmStatus
            self.llmModel = llmModel
            self.totalStopMs = totalStopMs
        }
    }

    public var id: String
    public var timestamp: String
    public var source: String
    public var feature: String
    public var lang: String
    public var rawASR: String
    public var cleanedOutput: String
    public var durationSeconds: Double?
    public var audioFile: String?
    public var audioStats: AudioStats?
    public var timing: Timing?
    public var breakdown: PerformanceStageBreakdown?
    public var warning: String?

    public init(
        id: String,
        timestamp: String,
        source: String,
        feature: String,
        lang: String,
        rawASR: String,
        cleanedOutput: String,
        durationSeconds: Double? = nil,
        audioFile: String? = nil,
        audioStats: AudioStats? = nil,
        timing: Timing? = nil,
        breakdown: PerformanceStageBreakdown? = nil,
        warning: String? = nil
    ) {
        self.id = id
        self.timestamp = timestamp
        self.source = source
        self.feature = feature
        self.lang = lang
        self.rawASR = rawASR
        self.cleanedOutput = cleanedOutput
        self.durationSeconds = durationSeconds
        self.audioFile = audioFile
        self.audioStats = audioStats
        self.timing = timing
        self.breakdown = breakdown
        self.warning = warning
    }
}

public struct DiagnosticsEvalBundle: Codable, Equatable, Sendable {
    public var schemaVersion: Int
    public var generatedAt: String
    public var appVersion: String
    public var osVersion: String
    public var speechSummary: String
    public var llmSummary: String
    public var anonymized: Bool
    public var redactions: [String]
    public var samples: [DiagnosticsEvalSample]

    public init(
        schemaVersion: Int = 1,
        generatedAt: String,
        appVersion: String,
        osVersion: String,
        speechSummary: String,
        llmSummary: String,
        anonymized: Bool,
        redactions: [String],
        samples: [DiagnosticsEvalSample]
    ) {
        self.schemaVersion = schemaVersion
        self.generatedAt = generatedAt
        self.appVersion = appVersion
        self.osVersion = osVersion
        self.speechSummary = speechSummary
        self.llmSummary = llmSummary
        self.anonymized = anonymized
        self.redactions = redactions
        self.samples = samples
    }
}

extension DiagnosticsLog {
    /// Extracts structured per-utterance eval samples from keyboard diagnostics events
    /// (`kb.webkit.start` -> `kb.webkit.audio` -> `kb.webkit.timing` -> `kb.webkit.text`).
    public static func extractKeyboardEvalSamples(
        from entries: [DictationChannel.KeyboardDiagnosticEntry],
        lang: String,
        latestAudioFile: String? = nil,
        anonymize: Bool = false
    ) -> (samples: [DiagnosticsEvalSample], redactions: [String]) {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]

        var samples: [DiagnosticsEvalSample] = []
        var allRedactions: [String] = []
        var pendingAudio: DiagnosticsEvalSample.AudioStats?
        var pendingTiming: DiagnosticsEvalSample.Timing?
        var pendingStart: Date?

        func recordRedactions(_ cats: [String]) {
            for c in cats where !allRedactions.contains(c) {
                allRedactions.append(c)
            }
        }

        func flushIfText(raw: String, out: String, at timestamp: Date) {
            let finalRaw: String
            let finalOut: String
            if anonymize {
                let r1 = DiagnosticsRedactor.anonymize(raw)
                let r2 = DiagnosticsRedactor.anonymize(out)
                finalRaw = r1.text
                finalOut = r2.text
                recordRedactions(r1.categories)
                recordRedactions(r2.categories)
            } else {
                finalRaw = raw
                finalOut = out
            }
            let ts = iso.string(from: timestamp)
            let stamp = Self.compactSampleStamp(from: timestamp)
            let durSec = pendingAudio?.rawMs.map { Double($0) / 1000.0 }
            samples.append(DiagnosticsEvalSample(
                id: "kb-\(stamp)-\(samples.count + 1)",
                timestamp: ts,
                source: "keyboard",
                feature: "transcribe",
                lang: lang.isEmpty ? "zh" : lang,
                rawASR: finalRaw,
                cleanedOutput: finalOut,
                durationSeconds: durSec,
                audioFile: nil,
                audioStats: pendingAudio,
                timing: pendingTiming
            ))
            pendingAudio = nil
            pendingTiming = nil
            pendingStart = nil
        }

        for entry in entries {
            switch entry.event {
            case "kb.webkit.start":
                if pendingAudio != nil || pendingTiming != nil {
                    pendingAudio = nil
                    pendingTiming = nil
                }
                pendingStart = entry.timestamp
            case "kb.webkit.audio":
                pendingAudio = parseAudioStats(entry.detail)
            case "kb.webkit.timing":
                pendingTiming = parseTiming(entry.detail)
            case "kb.webkit.text":
                let (raw, out) = parseTextPair(entry.detail)
                flushIfText(raw: raw, out: out, at: entry.timestamp)
            case "kb.webkit.delivered", "kb.webkit.recovery", "kb.webkit.interrupted_delivered", "kb.webkit.interrupted_recovery":
                // If text capture was off, still preserve timing + audio telemetry as an eval sample.
                if pendingTiming != nil || pendingAudio != nil {
                    let ts = iso.string(from: entry.timestamp)
                    let stamp = Self.compactSampleStamp(from: entry.timestamp)
                    samples.append(DiagnosticsEvalSample(
                        id: "kb-\(stamp)-\(samples.count + 1)",
                        timestamp: ts,
                        source: "keyboard",
                        feature: "transcribe",
                        lang: lang.isEmpty ? "zh" : lang,
                        rawASR: "",
                        cleanedOutput: "",
                        durationSeconds: pendingAudio?.rawMs.map { Double($0) / 1000.0 },
                        audioFile: nil,
                        audioStats: pendingAudio,
                        timing: pendingTiming
                    ))
                    pendingAudio = nil
                    pendingTiming = nil
                    pendingStart = nil
                }
            default:
                _ = pendingStart
            }
        }

        if let latestAudioFile, !samples.isEmpty {
            samples[samples.count - 1].audioFile = latestAudioFile
        }
        return (samples, allRedactions)
    }

    /// Packages a single History entry (lossless ALAC raw + optional DSP-cleaned track + raw ASR +
    /// cleaned output + correlated keyboard timing/SNR + DSP metrics + config) into one clean `.zip`
    /// ready for 1-tap sharing and 1-command offline eval ingestion.
    public func exportSingleEntryBundle(
        entry: HistoryEntry,
        audioWAVURL: URL?,
        cleanedAudioWAVURL: URL? = nil,
        dspReport: AudioCleanReport? = nil,
        appVersion: String,
        osVersion: String = ProcessInfo.processInfo.operatingSystemVersionString,
        speechSummary: String,
        llmSummary: String,
        keyboardEvents: [DictationChannel.KeyboardDiagnosticEntry] = [],
        snapshot: DiagnosticsConfigSnapshot? = nil,
        anonymize: Bool = false,
        now: Date = Date(),
        to directory: URL
    ) throws -> URL {
        let iso = ISO8601DateFormatter()
        iso.formatOptions = [.withInternetDateTime, .withFractionalSeconds]

        // Correlate keyboard audio/timing telemetry within ±45s ONLY when the entry is not a
        // failed main-app take (empty speech + warning) or already carrying app-side metrics,
        // and when duration/speech plausibly match so unrelated keyboard dictations never pollute a case bundle.
        let isFailedTakeWithoutSpeech = entry.speech.isEmpty && entry.result.isEmpty && !entry.warning.isEmpty
        let hasAppMetrics = entry.metrics != nil && entry.metrics?.path != "keyboard"
        let matched: DiagnosticsEvalSample?
        var redactions: [String] = []
        if isFailedTakeWithoutSpeech || hasAppMetrics {
            matched = nil
        } else {
            let windowStart = entry.date.addingTimeInterval(-45)
            let windowEnd = entry.date.addingTimeInterval(45)
            let nearbyKB = keyboardEvents.filter { $0.timestamp >= windowStart && $0.timestamp <= windowEnd }
            let extracted = Self.extractKeyboardEvalSamples(
                from: nearbyKB,
                lang: snapshot?.mainLanguage ?? "zh",
                anonymize: anonymize
            )
            redactions = extracted.redactions
            if let candidate = extracted.samples.last {
                let durMatches: Bool = {
                    guard entry.seconds > 0, let kbDur = candidate.durationSeconds, kbDur > 0 else { return true }
                    return abs(kbDur - entry.seconds) <= 3.0
                }()
                let comparableSpeech: String = {
                    let s = anonymize ? DiagnosticsRedactor.anonymize(entry.speech).text : entry.speech
                    return String(s.replacingOccurrences(of: "\n", with: " ").prefix(180))
                }()
                let textMatches = comparableSpeech.isEmpty || candidate.rawASR.isEmpty || comparableSpeech.hasPrefix(candidate.rawASR) || candidate.rawASR.hasPrefix(comparableSpeech)
                matched = (durMatches && textMatches) ? candidate : nil
            } else {
                matched = nil
            }
        }
        func clean(_ s: String) -> String {
            guard anonymize else { return s }
            let res = DiagnosticsRedactor.anonymize(s)
            for c in res.categories where !redactions.contains(c) {
                redactions.append(c)
            }
            return res.text
        }

        let rawSpeech = clean(entry.speech.isEmpty ? (matched?.rawASR ?? "") : entry.speech)
        let cleanedOut = clean(entry.result)
        let warning = clean(entry.warning)

        func encodeDebugAudio(from url: URL?, stem: String) -> (path: String, data: Data, rawBytes: Int)? {
            guard let url, let wav = try? Data(contentsOf: url), !wav.isEmpty else { return nil }
            // Bit-exact Apple Lossless (ALAC) .m4a preserves 100% of original PCM16 samples (~2x smaller than WAV).
            if let pcm = Self.extractPCM16FromWAV(wav),
               let alac = AudioCompressor.compressPCM16ToALAC(pcm16: pcm, minDurationSeconds: 0.5) {
                return ("audio/\(stem).m4a", alac, wav.count)
            }
            return ("audio/\(stem).wav", wav, wav.count)
        }

        let rawTrack = encodeDebugAudio(from: audioWAVURL, stem: "raw")
        let cleanedTrack = encodeDebugAudio(from: cleanedAudioWAVURL, stem: "cleaned")
        let audioArchivePath = rawTrack?.path

        let effectiveTiming: DiagnosticsEvalSample.Timing? = matched?.timing ?? entry.metrics.map { m in
            DiagnosticsEvalSample.Timing(
                path: m.path,
                wsMs: nil,
                turns: m.chunks,
                headStart: m.headStart,
                stopToAudioMs: m.dspMs,
                wavKB: rawTrack.map { $0.rawBytes / 1024 },
                asrMs: m.asrMs,
                llmMs: m.llmMs,
                llmStatus: entry.warning.isEmpty ? "ok" : "degraded",
                llmModel: m.llmProvider,
                totalStopMs: m.totalMs
            )
        }

        let stamp = Self.compactSampleStamp(from: entry.date)
        let sample = DiagnosticsEvalSample(
            id: "case-\(stamp)",
            timestamp: iso.string(from: entry.date),
            source: "history",
            feature: entry.feature.rawValue,
            lang: (snapshot?.mainLanguage.isEmpty == false ? snapshot?.mainLanguage : nil) ?? "zh",
            rawASR: rawSpeech,
            cleanedOutput: cleanedOut,
            durationSeconds: entry.seconds > 0 ? entry.seconds : matched?.durationSeconds,
            audioFile: audioArchivePath,
            audioStats: matched?.audioStats,
            timing: effectiveTiming,
            breakdown: entry.metrics?.breakdown,
            warning: warning.isEmpty ? nil : warning
        )

        let bundle = DiagnosticsEvalBundle(
            generatedAt: iso.string(from: now),
            appVersion: appVersion,
            osVersion: osVersion,
            speechSummary: speechSummary,
            llmSummary: llmSummary,
            anonymized: anonymize,
            redactions: redactions,
            samples: [sample]
        )

        let effectiveSnapshot = (snapshot ?? DiagnosticsConfigSnapshot(
            speechEngine: speechSummary,
            llmPreset: llmSummary
        )).sanitized(includePrompts: false)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let evalData = try encoder.encode(bundle)
        let configData = try encoder.encode(effectiveSnapshot)

        var lines: [String] = [
            "Voxt Single-Case Debug Bundle",
            "Generated: \(iso.string(from: now))",
            "App: \(appVersion)",
            "OS: \(osVersion)",
            "Speech: \(speechSummary) | LLM: \(llmSummary)",
            "Anonymized: \(anonymize ? "yes (\(redactions.isEmpty ? "none triggered" : redactions.joined(separator: ",")))" : "no")",
            "Feature: \(entry.feature.rawValue) | Duration: \(String(format: "%.1fs", entry.seconds))",
        ]
        if let stats = matched?.audioStats {
            lines.append("AudioStats: floor=\(stats.p10FloorDB.map { String(format: "%.1f", $0) } ?? "-")dB speech=\(stats.p90SpeechDB.map { String(format: "%.1f", $0) } ?? "-")dB snr=\(stats.estSNRDB.map { String(format: "%.1f", $0) } ?? "-")dB gain=\(stats.gainDB.map { String(format: "%+.1f", $0) } ?? "-")dB")
        }
        if let dspReport {
            let fields = dspReport.diagnosticFields(path: "export_replay")
            let ordered = fields.keys.sorted().map { "\($0)=\(fields[$0] ?? "")" }.joined(separator: " ")
            lines.append("DSP: \(ordered)")
        }
        if let t = effectiveTiming {
            lines.append("Timing: path=\(t.path ?? "-") turns=\(t.turns ?? 0) headStart=\(t.headStart ?? "-") asrMs=\(t.asrMs ?? -1) llmMs=\(t.llmMs ?? -1) model=\(t.llmModel ?? "-") totalStopMs=\(t.totalStopMs ?? -1)")
        }
        if let bd = entry.metrics?.breakdown {
            let asrSubs = bd.asrSubStages.map { "\($0.kind.rawValue)=\($0.ms)ms\($0.state.map { "(\($0))" } ?? "")" }.joined(separator: ",")
            let llmSubs = bd.llmSubStages.map { "\($0.kind.rawValue)=\($0.ms)ms\($0.state.map { "(\($0))" } ?? "")" }.joined(separator: ",")
            lines.append("Breakdown: path=\(bd.pathKind.rawValue) dspEngine=\(bd.dspEngine ?? "none") dspMs=\(bd.dspMs ?? -1) asrMs=\(bd.asrMs ?? -1) llmMs=\(bd.llmMs ?? -1) asrSub=[\(asrSubs)] llmSub=[\(llmSubs)] uploadBytes=\(bd.uploadBytes ?? -1) codec=\(bd.audioCodec ?? "-")")
        }
        lines.append("")
        lines.append("--- Raw ASR ---")
        lines.append(rawSpeech.isEmpty ? "(none)" : rawSpeech)
        lines.append("")
        lines.append("--- Cleaned Output ---")
        lines.append(cleanedOut.isEmpty ? "(none)" : cleanedOut)
        if rawTrack != nil || cleanedTrack != nil {
            lines.append("")
            lines.append("--- Audio ---")
            if let rawTrack {
                let codec = rawTrack.path.hasSuffix(".m4a") ? "ALAC lossless" : "PCM16 WAV"
                lines.append("- \(rawTrack.path) (\(codec), bytes=\(rawTrack.data.count), rawWAV=\(rawTrack.rawBytes))")
            }
            if let cleanedTrack {
                let codec = cleanedTrack.path.hasSuffix(".m4a") ? "ALAC lossless" : "PCM16 WAV"
                lines.append("- \(cleanedTrack.path) (\(codec), bytes=\(cleanedTrack.data.count), rawWAV=\(cleanedTrack.rawBytes))")
            }
        }

        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var zipEntries: [(name: String, data: Data)] = [
            ("report.txt", Data(lines.joined(separator: "\n").utf8)),
            ("config.json", configData),
            ("eval_samples.json", evalData),
        ]
        if let rawTrack {
            zipEntries.append((rawTrack.path, rawTrack.data))
        }
        if let cleanedTrack {
            zipEntries.append((cleanedTrack.path, cleanedTrack.data))
        }

        let zipURL = directory.appendingPathComponent("voxt-case-\(stamp).zip")
        try ZipArchive.write(entries: zipEntries, to: zipURL, modified: now)
        return zipURL
    }

    // MARK: - Detail Parsers

    /// Extracts raw 16 kHz mono PCM16 payload from a standard RIFF/WAVE file (skipping the header &
    /// locating the `data` chunk) so `AudioCompressor` can encode it to `.m4a` on demand.
    private static func extractPCM16FromWAV(_ wav: Data) -> Data? {
        guard wav.count > 44,
              wav[0] == 0x52, wav[1] == 0x49, wav[2] == 0x46, wav[3] == 0x46, // "RIFF"
              wav[8] == 0x57, wav[9] == 0x41, wav[10] == 0x56, wav[11] == 0x45 // "WAVE"
        else {
            return nil
        }
        var offset = 12
        while offset + 8 <= wav.count {
            let b0 = wav[offset], b1 = wav[offset + 1], b2 = wav[offset + 2], b3 = wav[offset + 3]
            let size = Int(UInt32(wav[offset + 4])
                           | (UInt32(wav[offset + 5]) << 8)
                           | (UInt32(wav[offset + 6]) << 16)
                           | (UInt32(wav[offset + 7]) << 24))
            let payloadStart = offset + 8
            if b0 == 0x64, b1 == 0x61, b2 == 0x74, b3 == 0x61 { // "data"
                let payloadEnd = min(wav.count, payloadStart + max(0, size))
                guard payloadEnd > payloadStart else { return nil }
                return wav.subdata(in: payloadStart..<payloadEnd)
            }
            let padded = size + (size & 1)
            guard padded >= 0, payloadStart <= wav.count - padded else { break }
            offset = payloadStart + padded
        }
        return nil
    }

    private static func compactSampleStamp(from date: Date) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = TimeZone(secondsFromGMT: 0)
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter.string(from: date)
    }

    private static func parseKeyValues(_ detail: String) -> [String: String] {
        var map: [String: String] = [:]
        for token in detail.split(separator: " ") {
            guard let eq = token.firstIndex(of: "=") else { continue }
            let k = String(token[..<eq])
            let v = String(token[token.index(after: eq)...])
            map[k] = v
        }
        return map
    }

    private static func parseAudioStats(_ detail: String) -> DiagnosticsEvalSample.AudioStats {
        let kv = parseKeyValues(detail)
        return DiagnosticsEvalSample.AudioStats(
            p10FloorDB: kv["p10FloorDB"].flatMap(Double.init),
            p90SpeechDB: kv["p90SpeechDB"].flatMap(Double.init),
            estSNRDB: kv["estSNRDB"].flatMap(Double.init),
            clipped: kv["clipped"].flatMap(Int.init),
            rawMs: kv["rawMs"].flatMap(Int.init),
            startMs: kv["startMs"].flatMap(Int.init),
            gainDB: kv["gainDB"].flatMap(Double.init),
            resumed: kv["resumed"].map { $0 == "true" }
        )
    }

    private static func parseTiming(_ detail: String) -> DiagnosticsEvalSample.Timing {
        let kv = parseKeyValues(detail)
        return DiagnosticsEvalSample.Timing(
            path: kv["path"],
            wsMs: kv["wsMs"].flatMap(Int.init),
            turns: kv["turns"].flatMap(Int.init),
            headStart: kv["headStart"],
            stopToAudioMs: kv["stopToAudioMs"].flatMap(Int.init),
            wavKB: kv["wavKB"].flatMap(Int.init),
            asrMs: kv["asrMs"].flatMap(Int.init),
            llmMs: kv["llmMs"].flatMap(Int.init),
            llmStatus: kv["llmStatus"],
            llmModel: kv["llmModel"],
            totalStopMs: kv["totalStopMs"].flatMap(Int.init)
        )
    }

    private static func parseTextPair(_ detail: String) -> (raw: String, out: String) {
        if let sep = detail.range(of: " | out=") {
            var raw = String(detail[..<sep.lowerBound])
            if raw.hasPrefix("raw=") {
                raw = String(raw.dropFirst(4))
            }
            let out = String(detail[sep.upperBound...])
            return (raw, out)
        }
        if detail.hasPrefix("raw=") {
            return (String(detail.dropFirst(4)), "")
        }
        return (detail, "")
    }
}
