import Foundation

/// Supported text file formats when exporting selected history entries.
public enum HistoryExportFormat: String, CaseIterable, Identifiable, Sendable {
    case markdown = "md"
    case plainText = "txt"
    case json = "json"
    case csv = "csv"

    public var id: String { rawValue }

    public var fileExtension: String { rawValue }

    public var shortLabel: String {
        switch self {
        case .markdown: return "MD"
        case .plainText: return "TXT"
        case .json: return "JSON"
        case .csv: return "CSV"
        }
    }
}

/// User-selected content and file format for exporting one or more history entries.
public struct HistoryExportOptions: Equatable, Sendable {
    public var includeCleaned: Bool
    public var includeRawTranscript: Bool
    public var includeAudio: Bool
    public var format: HistoryExportFormat

    public init(
        includeCleaned: Bool = true,
        includeRawTranscript: Bool = false,
        includeAudio: Bool = false,
        format: HistoryExportFormat = .markdown
    ) {
        self.includeCleaned = includeCleaned
        self.includeRawTranscript = includeRawTranscript
        self.includeAudio = includeAudio
        self.format = format
    }

    public var includesAnyText: Bool {
        includeCleaned || includeRawTranscript
    }

    public var hasAnyContent: Bool {
        includesAnyText || includeAudio
    }
}

/// Result of exporting selected history entries to temporary files ready for iOS sharing.
public struct HistoryExportBundle: Equatable, Sendable {
    public let directoryURL: URL
    public let textFileURL: URL?
    public let audioFileURLs: [URL]

    public var fileURLs: [URL] {
        var out: [URL] = []
        if let textFileURL { out.append(textFileURL) }
        out.append(contentsOf: audioFileURLs)
        return out
    }
}

/// Localized section labels passed into `HistoryExporter` from the app's i18n bundle.
public struct HistoryExportLabels: Equatable, Sendable {
    public var cleaned: String
    public var rawTranscript: String
    public var audio: String

    public init(
        cleaned: String = "Cleaned",
        rawTranscript: String = "Raw transcript",
        audio: String = "Audio"
    ) {
        self.cleaned = cleaned
        self.rawTranscript = rawTranscript
        self.audio = audio
    }
}

/// Pure, deterministic formatter and file exporter for History multi-select actions.
public enum HistoryExporter {
    /// Joins the cleaned text of multiple entries for clipboard copy.
    public static func combinedCopyText(entries: [HistoryEntry]) -> String {
        entries
            .map { $0.result.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
            .joined(separator: "\n\n")
    }

    /// Renders selected history entries into the chosen text format (`md`, `txt`, `json`, `csv`).
    public static func renderText(
        entries: [HistoryEntry],
        options: HistoryExportOptions,
        audioFileNames: [UUID: String] = [:],
        labels: HistoryExportLabels = HistoryExportLabels()
    ) -> String {
        switch options.format {
        case .markdown:
            return renderMarkdown(entries: entries, options: options, audioFileNames: audioFileNames, labels: labels)
        case .plainText:
            return renderPlainText(entries: entries, options: options, audioFileNames: audioFileNames, labels: labels)
        case .json:
            return renderJSON(entries: entries, options: options, audioFileNames: audioFileNames)
        case .csv:
            return renderCSV(entries: entries, options: options, audioFileNames: audioFileNames)
        }
    }

    /// Writes the requested text document and/or WAV audio copies into a fresh folder under `rootDirectory`.
    public static func export(
        entries: [HistoryEntry],
        options: HistoryExportOptions,
        rootDirectory: URL,
        labels: HistoryExportLabels = HistoryExportLabels(),
        now: Date = Date(),
        audioURLFor: (HistoryEntry) -> URL?
    ) throws -> HistoryExportBundle {
        let fm = FileManager.default
        try fm.createDirectory(at: rootDirectory, withIntermediateDirectories: true)

        let stamp = filenameStamp(now)
        let exportDir = rootDirectory.appendingPathComponent("voxt-export-\(stamp)-\(UUID().uuidString.prefix(6))", isDirectory: true)
        try fm.createDirectory(at: exportDir, withIntermediateDirectories: true)

        var audioFileNames: [UUID: String] = [:]
        var audioURLs: [URL] = []

        if options.includeAudio {
            for (index, entry) in entries.enumerated() {
                guard let src = audioURLFor(entry), fm.fileExists(atPath: src.path) else { continue }
                let idx = String(format: "%02d", index + 1)
                let entryStamp = filenameStamp(entry.date)
                let name = "\(idx)-\(entryStamp)-\(entry.feature.rawValue).wav"
                let dst = exportDir.appendingPathComponent(name)
                try fm.copyItem(at: src, to: dst)
                audioFileNames[entry.id] = name
                audioURLs.append(dst)
            }
        }

        var textURL: URL?
        if options.includesAnyText {
            let rendered = renderText(
                entries: entries,
                options: options,
                audioFileNames: audioFileNames,
                labels: labels
            )
            let name = "voxt-history-\(stamp).\(options.format.fileExtension)"
            let dst = exportDir.appendingPathComponent(name)
            try Data(rendered.utf8).write(to: dst, options: .atomic)
            textURL = dst
        }

        return HistoryExportBundle(directoryURL: exportDir, textFileURL: textURL, audioFileURLs: audioURLs)
    }

    // MARK: - Formatters

    private static func renderMarkdown(
        entries: [HistoryEntry],
        options: HistoryExportOptions,
        audioFileNames: [UUID: String],
        labels: HistoryExportLabels
    ) -> String {
        let iso = isoFormatter()

        var blocks: [String] = []
        for entry in entries {
            let heading = entry.title.isEmpty ? iso.string(from: entry.date) : entry.title
            var lines: [String] = ["## \(heading)"]
            var meta = "\(iso.string(from: entry.date)), \(entry.feature.rawValue)"
            if entry.seconds >= 0.5 {
                meta += String(format: ", %.1fs", entry.seconds)
            }
            lines.append("_\(meta)_")

            let both = options.includeCleaned && options.includeRawTranscript
            if options.includeCleaned {
                if both { lines.append(contentsOf: ["", "### \(labels.cleaned)"]) }
                lines.append(contentsOf: ["", entry.result])
            }
            if options.includeRawTranscript {
                let raw = entry.speech.isEmpty ? entry.source : entry.speech
                if both { lines.append(contentsOf: ["", "### \(labels.rawTranscript)"]) }
                lines.append(contentsOf: ["", raw])
            }
            if options.includeAudio, let file = audioFileNames[entry.id] {
                lines.append(contentsOf: ["", "\(labels.audio): `\(file)`"])
            }
            blocks.append(lines.joined(separator: "\n"))
        }
        return blocks.joined(separator: "\n\n---\n\n") + (blocks.isEmpty ? "" : "\n")
    }

    private static func renderPlainText(
        entries: [HistoryEntry],
        options: HistoryExportOptions,
        audioFileNames: [UUID: String],
        labels: HistoryExportLabels
    ) -> String {
        let iso = isoFormatter()

        var blocks: [String] = []
        for entry in entries {
            var lines: [String] = []
            let header = entry.title.isEmpty
                ? "\(iso.string(from: entry.date)) (\(entry.feature.rawValue))"
                : "\(entry.title) — \(iso.string(from: entry.date)) (\(entry.feature.rawValue))"
            lines.append(header)

            let both = options.includeCleaned && options.includeRawTranscript
            if options.includeCleaned {
                if both { lines.append("[\(labels.cleaned)]") }
                lines.append(entry.result)
            }
            if options.includeRawTranscript {
                let raw = entry.speech.isEmpty ? entry.source : entry.speech
                if both { lines.append("[\(labels.rawTranscript)]") }
                lines.append(raw)
            }
            if options.includeAudio, let file = audioFileNames[entry.id] {
                lines.append("[\(labels.audio)] \(file)")
            }
            blocks.append(lines.joined(separator: "\n"))
        }
        return blocks.joined(separator: "\n\n---\n\n") + (blocks.isEmpty ? "" : "\n")
    }

    private struct JSONRecord: Encodable {
        let id: String
        let date: String
        let feature: String
        let seconds: Double
        let title: String?
        let cleaned: String?
        let rawTranscript: String?
        let audioFile: String?
    }

    private static func renderJSON(
        entries: [HistoryEntry],
        options: HistoryExportOptions,
        audioFileNames: [UUID: String]
    ) -> String {
        let iso = isoFormatter()
        let records = entries.map { entry in
            JSONRecord(
                id: entry.id.uuidString,
                date: iso.string(from: entry.date),
                feature: entry.feature.rawValue,
                seconds: (entry.seconds * 10).rounded() / 10,
                title: entry.title.isEmpty ? nil : entry.title,
                cleaned: options.includeCleaned ? entry.result : nil,
                rawTranscript: options.includeRawTranscript ? (entry.speech.isEmpty ? entry.source : entry.speech) : nil,
                audioFile: options.includeAudio ? audioFileNames[entry.id] : nil
            )
        }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(records), let text = String(data: data, encoding: .utf8) else {
            return "[]\n"
        }
        return text + "\n"
    }

    private static func renderCSV(
        entries: [HistoryEntry],
        options: HistoryExportOptions,
        audioFileNames: [UUID: String]
    ) -> String {
        let iso = isoFormatter()
        var headers = ["date", "feature", "seconds", "title"]
        if options.includeCleaned { headers.append("cleaned") }
        if options.includeRawTranscript { headers.append("raw_transcript") }
        if options.includeAudio { headers.append("audio_file") }

        var rows = [headers.joined(separator: ",")]
        for entry in entries {
            var cols = [
                csvField(iso.string(from: entry.date)),
                csvField(entry.feature.rawValue),
                csvField(String(format: "%.1f", entry.seconds)),
                csvField(entry.title),
            ]
            if options.includeCleaned {
                cols.append(csvField(entry.result))
            }
            if options.includeRawTranscript {
                cols.append(csvField(entry.speech.isEmpty ? entry.source : entry.speech))
            }
            if options.includeAudio {
                cols.append(csvField(audioFileNames[entry.id] ?? ""))
            }
            rows.append(cols.joined(separator: ","))
        }
        // UTF-8 BOM ensures Excel/Numbers display Chinese characters cleanly.
        return "\u{FEFF}" + rows.joined(separator: "\r\n") + "\r\n"
    }

    private static func csvField(_ value: String) -> String {
        if value.contains(",") || value.contains("\"") || value.contains("\n") || value.contains("\r") {
            return "\"" + value.replacingOccurrences(of: "\"", with: "\"\"") + "\""
        }
        return value
    }

    private static func isoFormatter() -> ISO8601DateFormatter {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime]
        return f
    }

    private static func filenameStamp(_ date: Date) -> String {
        let cal = Calendar(identifier: .gregorian)
        let c = cal.dateComponents(in: TimeZone.current, from: date)
        return String(
            format: "%04d%02d%02d-%02d%02d%02d",
            c.year ?? 2026, c.month ?? 1, c.day ?? 1,
            c.hour ?? 0, c.minute ?? 0, c.second ?? 0
        )
    }
}
