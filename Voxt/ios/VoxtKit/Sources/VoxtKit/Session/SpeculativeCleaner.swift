import Foundation

/// Compares a speculative streaming partial against the final ASR transcript,
/// tolerating punctuation, letter case, spacing, and standalone verbal fillers
/// (matching desktop Voxt's HeadMatch semantics).
public enum SpeculativeMatcher {
    private static let latinFillers: Set<String> = [
        "um", "umm", "uh", "uhh", "er", "erm", "ah", "ahh", "oh", "hm", "hmm", "mhm", "mm",
    ]
    private static let cjkFillers: Set<Character> = [
        "嗯", "呃", "啊", "哎", "诶", "哦",
    ]

    public static func canReuse(guessed: String, final: String) -> Bool {
        let a = normalize(guessed)
        let b = normalize(final)
        return !a.isEmpty && a == b
    }

    static func normalize(_ text: String) -> String {
        var tokens: [String] = []
        var latinRun = ""

        func flushLatin() {
            guard !latinRun.isEmpty else { return }
            if !latinFillers.contains(latinRun) {
                tokens.append(latinRun)
            }
            latinRun.removeAll(keepingCapacity: true)
        }

        let chars = Array(text.lowercased())
        for (idx, ch) in chars.enumerated() {
            if ch.isASCII && (ch.isLetter || ch.isNumber) {
                latinRun.append(ch)
                continue
            }
            flushLatin()
            if ch.isWhitespace || ch.isPunctuation || ch.isSymbol {
                continue
            }
            if cjkFillers.contains(ch) {
                // Only drop a CJK filler when it stands at a boundary (start/end or next to
                // whitespace/punctuation), avoiding accidental removal inside real words.
                let prevBoundary = idx == 0 || chars[idx - 1].isWhitespace || chars[idx - 1].isPunctuation
                let nextBoundary = idx + 1 == chars.count || chars[idx + 1].isWhitespace || chars[idx + 1].isPunctuation
                if prevBoundary || nextBoundary {
                    continue
                }
            }
            tokens.append(String(ch))
        }
        flushLatin()
        return tokens.joined()
    }
}

/// Runs speculative background LLM cleanup during speech pauses and right at Stop
/// so ASR finalization and LLM latency overlap instead of running serially.
public final class SpeculativeCleaner: @unchecked Sendable {
    private struct Entry {
        let guessed: String
        let task: Task<ProcessResult?, Never>
    }

    private let core: CoreService
    private let maxInFlight: Int
    private let onRotatedKey: (@Sendable (String) -> Void)?
    private let lock = NSLock()
    private var entries: [Entry] = []

    public init(core: CoreService, maxInFlight: Int = 3, onRotatedKey: (@Sendable (String) -> Void)? = nil) {
        self.core = core
        self.maxInFlight = max(1, maxInFlight)
        self.onRotatedKey = onRotatedKey
    }

    /// Launches a background cleanup for `text` unless an equivalent guess is already in flight.
    public func speculate(text: String, request: ProcessRequest) {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }

        var evicted: Task<ProcessResult?, Never>?
        let shouldStart: Bool = lock.withLock {
            if entries.contains(where: { SpeculativeMatcher.canReuse(guessed: $0.guessed, final: trimmed) }) {
                return false
            }
            if entries.count >= maxInFlight {
                evicted = entries.removeFirst().task
            }
            let core = self.core
            let onRotatedKey = self.onRotatedKey
            let task = Task<ProcessResult?, Never> {
                do {
                    let result = try await core.process(request)
                    if let rotated = result.rotatedKey, !rotated.isEmpty {
                        onRotatedKey?(rotated)
                    }
                    guard !Task.isCancelled else { return nil }
                    // Never silently reuse a degraded fallback; let the main compose path surface warnings cleanly.
                    return result.degraded == true ? nil : result
                } catch {
                    return nil
                }
            }
            entries.append(Entry(guessed: trimmed, task: task))
            return true
        }
        _ = shouldStart
        evicted?.cancel()
    }

    /// Awaits a matching in-flight cleanup if `finalText` matches any guess, cancelling all others.
    public func resolve(finalText: String) async -> ProcessResult? {
        let (matched, stale): (Task<ProcessResult?, Never>?, [Task<ProcessResult?, Never>]) = lock.withLock {
            var hit: Task<ProcessResult?, Never>?
            var toCancel: [Task<ProcessResult?, Never>] = []
            for entry in entries.reversed() {
                if hit == nil && SpeculativeMatcher.canReuse(guessed: entry.guessed, final: finalText) {
                    hit = entry.task
                } else {
                    toCancel.append(entry.task)
                }
            }
            entries.removeAll()
            return (hit, toCancel)
        }
        for task in stale {
            task.cancel()
        }
        guard let matched else { return nil }
        return await matched.value
    }

    /// Cancels all in-flight speculative requests.
    public func cancelAll() {
        let all: [Task<ProcessResult?, Never>] = lock.withLock {
            let tasks = entries.map(\.task)
            entries.removeAll()
            return tasks
        }
        for task in all {
            task.cancel()
        }
    }
}
