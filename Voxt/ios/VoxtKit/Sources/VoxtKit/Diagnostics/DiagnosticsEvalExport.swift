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

    /// Packages a single History entry (its exact WAV + raw ASR + cleaned output +
    /// correlated keyboard timing/SNR metrics if present + config) into one clean `.zip`
    /// ready for 1-tap sharing and 1-command offline eval ingestion.
    public func exportSingleEntryBundle(
        entry: HistoryEntry,
        audioWAVURL: URL?,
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

        // Correlate keyboard audio/timing telemetry within ±45s of this entry's timestamp.
        let windowStart = entry.date.addingTimeInterval(-45)
        let windowEnd = entry.date.addingTimeInterval(45)
        let nearbyKB = keyboardEvents.filter { $0.timestamp >= windowStart && $0.timestamp <= windowEnd }
        let extracted = Self.extractKeyboardEvalSamples(
            from: nearbyKB,
            lang: snapshot?.mainLanguage ?? "zh",
            anonymize: anonymize
        )
        let matched = extracted.samples.last

        var redactions = extracted.redactions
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

        let audioBytes: Data? = audioWAVURL.flatMap { try? Data(contentsOf: $0) }
        let audioArchivePath: String? = (audioBytes != nil && !(audioBytes?.isEmpty ?? true)) ? "audio/raw.wav" : nil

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
            timing: matched?.timing,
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
        if let t = matched?.timing {
            lines.append("Timing: path=\(t.path ?? "-") turns=\(t.turns ?? 0) headStart=\(t.headStart ?? "-") asrMs=\(t.asrMs ?? -1) llmMs=\(t.llmMs ?? -1) model=\(t.llmModel ?? "-") totalStopMs=\(t.totalStopMs ?? -1)")
        }
        lines.append("")
        lines.append("--- Raw ASR ---")
        lines.append(rawSpeech.isEmpty ? "(none)" : rawSpeech)
        lines.append("")
        lines.append("--- Cleaned Output ---")
        lines.append(cleanedOut.isEmpty ? "(none)" : cleanedOut)
        if let audioArchivePath, let audioBytes {
            lines.append("")
            lines.append("--- Audio ---")
            lines.append("- \(audioArchivePath) (bytes=\(audioBytes.count))")
        }

        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        var zipEntries: [(name: String, data: Data)] = [
            ("report.txt", Data(lines.joined(separator: "\n").utf8)),
            ("config.json", configData),
            ("eval_samples.json", evalData),
        ]
        if let audioArchivePath, let audioBytes {
            zipEntries.append((audioArchivePath, audioBytes))
        }

        let zipURL = directory.appendingPathComponent("voxt-case-\(stamp).zip")
        try ZipArchive.write(entries: zipEntries, to: zipURL, modified: now)
        return zipURL
    }

    // MARK: - Detail Parsers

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
