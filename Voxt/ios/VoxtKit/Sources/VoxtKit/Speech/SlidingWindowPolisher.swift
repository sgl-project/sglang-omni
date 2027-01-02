import Foundation

/// Tuning parameters for `SlidingWindowPolisher` (ported from Mac `internal/session/livepolish.go`
/// and `internal/session/earlyclean.go` for O(1) token cost over 1–2 hour sessions).
public struct SlidingWindowPolisherConfig: Sendable, Equatable {
    /// Minimum raw characters before freezing a sentence-aligned block during continuous speech.
    public var minBlockChars: Int
    /// Target maximum raw characters for a frozen block at a sentence boundary.
    public var maxBlockChars: Int
    /// Maximum unfinished sentence tail carried into the next block before forcing a cut
    /// (matches Mac `earlyclean.go` `carryMaxChars = 400`).
    public var carryMaxChars: Int
    /// Silence duration after which a smaller accumulated buffer (`>= pauseMinChars`) freezes.
    public var pauseThreshold: Duration
    /// Minimum characters required to freeze on a pause.
    public var pauseMinChars: Int
    /// Maximum trailing characters of prior polished text forwarded as `<before>` context
    /// (matches Mac `liveContext(..., 300)` — guarantees O(1) prompt size).
    public var maxBeforeChars: Int
    /// Bounded concurrency for background LLM polish calls (default 1 keeps strict sequential
    /// `<before>` continuity without head-of-line stalling of audio capture).
    public var maxConcurrentJobs: Int

    public init(
        minBlockChars: Int = 250,
        maxBlockChars: Int = 350,
        carryMaxChars: Int = 400,
        pauseThreshold: Duration = .seconds(2),
        pauseMinChars: Int = 80,
        maxBeforeChars: Int = 300,
        maxConcurrentJobs: Int = 1
    ) {
        self.minBlockChars = max(1, minBlockChars)
        self.maxBlockChars = max(self.minBlockChars, maxBlockChars)
        self.carryMaxChars = max(self.maxBlockChars, carryMaxChars)
        self.pauseThreshold = pauseThreshold
        self.pauseMinChars = max(1, pauseMinChars)
        self.maxBeforeChars = max(0, maxBeforeChars)
        self.maxConcurrentJobs = max(1, maxConcurrentJobs)
    }
}

/// Payload passed to the LLM polish closure for one frozen block.
public struct PolishBlockInput: Sendable, Equatable {
    public let blockIndex: Int
    public let rawText: String
    /// Trailing `<= maxBeforeChars` (default 300) of already-polished text before this block.
    public let beforeContext: String
    /// Optional compact rolling summary (`<= 150` words) for long-session topic continuity.
    public let summaryContext: String?

    public init(blockIndex: Int, rawText: String, beforeContext: String, summaryContext: String? = nil) {
        self.blockIndex = blockIndex
        self.rawText = rawText
        self.beforeContext = beforeContext
        self.summaryContext = summaryContext
    }
}

/// Immutable diagnostic snapshot of one frozen block.
public struct PolishBlockSnapshot: Sendable, Equatable {
    public let index: Int
    public let rawText: String
    public let polishedText: String?
    public let failed: Bool
    public let failureReason: String?
    public let beforeContextChars: Int
}

/// Incremental sliding-window paragraph polisher for 1–2 hour voice sessions.
///
/// Ports Mac Voxt's `livepolish.go` + `earlyclean.go`:
/// - Freezes sentence-aligned blocks of ~250–350 chars while carrying unfinished sentence tails
///   (`<= 400` chars) cleanly into the next block.
/// - Also freezes on pauses `>= 2.0s` once `>= 80` chars have accumulated, or on `finish()`.
/// - Sends ONLY `[static system prompt] + [trailing <= 300 chars as Before] + [new block]`,
///   keeping per-block prompt tokens strictly **O(1)** (63x fewer tokens on 1h+ speech than
///   re-sending the full transcript).
/// - Failure-isolated: a transient LLM failure preserves the block's raw text immediately,
///   queues it for retry, and never blocks recording or subsequent blocks.
public actor SlidingWindowPolisher {
    public typealias PolishHandler = @Sendable (PolishBlockInput) async throws -> String

    private enum BlockState: Sendable {
        case queued
        case inFlight
        case polished(String)
        case failed(String)
    }

    private struct BlockRecord {
        let index: Int
        let rawText: String
        var state: BlockState = .queued
        var beforeContextChars: Int = 0

        var effectiveText: String {
            switch state {
            case .polished(let text):
                return text
            case .queued, .inFlight, .failed:
                return rawText
            }
        }

        var isFailed: Bool {
            if case .failed = state { return true }
            return false
        }

        var failureReason: String? {
            if case .failed(let reason) = state { return reason }
            return nil
        }

        var polishedText: String? {
            if case .polished(let text) = state { return text }
            return nil
        }
    }

    public let config: SlidingWindowPolisherConfig
    private let polish: PolishHandler

    private var summaryContext: String?
    private var pendingRaw: String = ""
    private var blocks: [BlockRecord] = []
    private var dispatchCursor: Int = 0
    private var inFlightCount: Int = 0
    private var retryQueue: [Int] = []
    private var idleWaiters: [CheckedContinuation<Void, Never>] = []
    private var maxBeforeObserved: Int = 0

    public init(
        config: SlidingWindowPolisherConfig = .init(),
        polish: @escaping PolishHandler
    ) {
        self.config = config
        self.polish = polish
    }

    /// Updates the optional compact rolling summary attached to subsequent polish blocks.
    public func setSummaryContext(_ summary: String?) {
        let trimmed = summary?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        self.summaryContext = trimmed.isEmpty ? nil : trimmed
    }

    /// Number of frozen blocks created so far.
    public var blockCount: Int {
        blocks.count
    }

    /// Indices of blocks whose polish attempt failed and are queued for retry.
    public var pendingRetryBlockIndices: [Int] {
        retryQueue
    }

    /// Maximum `beforeContext.count` observed across all dispatched polish calls.
    public var maxObservedBeforeChars: Int {
        maxBeforeObserved
    }

    /// Returns diagnostic snapshots for all frozen blocks in order.
    public func snapshots() -> [PolishBlockSnapshot] {
        blocks.map {
            PolishBlockSnapshot(
                index: $0.index,
                rawText: $0.rawText,
                polishedText: $0.polishedText,
                failed: $0.isFailed,
                failureReason: $0.failureReason,
                beforeContextChars: $0.beforeContextChars
            )
        }
    }

    /// Appends committed raw ASR text and freezes any ready sentence-aligned blocks.
    public func appendRaw(_ utterance: String) {
        let trimmed = utterance.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return }
        pendingRaw = Self.joinSegments(pendingRaw, trimmed)
        drainFreezableBlocks()
    }

    /// Signals a speaker pause of `silenceDuration`. Freezes the open buffer when
    /// `silenceDuration >= pauseThreshold` and accumulated text reaches `pauseMinChars`.
    public func notePause(_ silenceDuration: Duration) {
        guard silenceDuration >= config.pauseThreshold else { return }
        drainFreezableBlocks()
        let trimmed = pendingRaw.trimmingCharacters(in: .whitespacesAndNewlines)
        guard trimmed.count >= config.pauseMinChars else { return }
        pendingRaw = ""
        enqueueBlock(trimmed)
    }

    /// Freezes any remaining raw text, waits for all queued/in-flight polish jobs to finish,
    /// optionally retries failed blocks, and returns the complete joined transcript.
    public func finish(retryFailed: Bool = false) async -> String {
        drainFreezableBlocks()
        let remaining = pendingRaw.trimmingCharacters(in: .whitespacesAndNewlines)
        pendingRaw = ""
        if !remaining.isEmpty {
            for piece in splitOversizedTail(remaining) {
                enqueueBlock(piece)
            }
        }
        await waitUntilIdle()
        if retryFailed {
            await retryFailedBlocks()
        }
        return currentTranscript()
    }

    /// Retries all failed blocks currently queued for retry, updating their polished text in place
    /// while preserving raw text for any block that still fails.
    public func retryFailedBlocks() async {
        await waitUntilIdle()
        let targets = retryQueue
        guard !targets.isEmpty else { return }
        retryQueue.removeAll()

        var stillFailed: [Int] = []
        for idx in targets {
            guard idx >= 0 && idx < blocks.count else { continue }
            let before = buildBeforeContext(beforeBlockIndex: idx)
            blocks[idx].state = .inFlight
            blocks[idx].beforeContextChars = before.count
            maxBeforeObserved = max(maxBeforeObserved, before.count)
            let input = PolishBlockInput(
                blockIndex: idx,
                rawText: blocks[idx].rawText,
                beforeContext: before,
                summaryContext: summaryContext
            )
            do {
                let cleaned = try await polish(input).trimmingCharacters(in: .whitespacesAndNewlines)
                if cleaned.isEmpty {
                    blocks[idx].state = .polished(blocks[idx].rawText)
                } else {
                    blocks[idx].state = .polished(cleaned)
                }
            } catch {
                blocks[idx].state = .failed(error.localizedDescription)
                stillFailed.append(idx)
            }
        }
        if !stillFailed.isEmpty {
            retryQueue.append(contentsOf: stillFailed)
        }
    }

    /// Returns the best current transcript across all frozen blocks (using polished text when
    /// available and raw fallback for queued/in-flight/failed blocks) plus any unfrozen tail.
    public func currentTranscript() -> String {
        var parts = blocks.map(\.effectiveText)
        let tail = pendingRaw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !tail.isEmpty {
            parts.append(tail)
        }
        return Self.joinAll(parts)
    }

    // MARK: - Block Freezing & Scheduling

    private func drainFreezableBlocks() {
        while let (block, remainder) = extractNextFreezableBlock(from: pendingRaw) {
            pendingRaw = remainder
            enqueueBlock(block)
        }
    }

    private func extractNextFreezableBlock(from text: String) -> (block: String, remainder: String)? {
        let count = text.count
        guard count >= config.minBlockChars else { return nil }

        let ends = Self.sentenceEndOffsets(in: text)
        var bestWithinMax: (index: String.Index, charCount: Int)?
        var firstBetweenMaxAndCarry: String.Index?

        for end in ends {
            let len = text.distance(from: text.startIndex, to: end)
            if len <= config.maxBlockChars {
                bestWithinMax = (end, len)
            } else if len <= config.carryMaxChars, firstBetweenMaxAndCarry == nil {
                firstBetweenMaxAndCarry = end
                break
            } else {
                break
            }
        }

        if let best = bestWithinMax {
            let shouldFreeze = best.charCount >= config.minBlockChars || count > config.maxBlockChars
            if shouldFreeze {
                let block = String(text[..<best.index]).trimmingCharacters(in: .whitespacesAndNewlines)
                let remainder = Self.trimLeadingWhitespace(String(text[best.index...]))
                if !block.isEmpty {
                    return (block, remainder)
                }
            }
        }

        // Unfinished sentence still within carryMaxChars: wait for sentence end.
        if count <= config.carryMaxChars {
            return nil
        }

        // Past carryMaxChars: if a sentence ended between maxBlockChars and carryMaxChars, cut there.
        if let cut = firstBetweenMaxAndCarry {
            let block = String(text[..<cut]).trimmingCharacters(in: .whitespacesAndNewlines)
            let remainder = Self.trimLeadingWhitespace(String(text[cut...]))
            if !block.isEmpty {
                return (block, remainder)
            }
        }

        // Unpunctuated text past carryMaxChars: cut at last clause mark or whitespace <= maxBlockChars,
        // else hard-cut at maxBlockChars so prompt/RAM stays strictly O(1).
        let cutIndex = Self.fallbackCutIndex(in: text, maxChars: config.maxBlockChars)
        let block = String(text[..<cutIndex]).trimmingCharacters(in: .whitespacesAndNewlines)
        let remainder = Self.trimLeadingWhitespace(String(text[cutIndex...]))
        guard !block.isEmpty else { return nil }
        return (block, remainder)
    }

    private func splitOversizedTail(_ text: String) -> [String] {
        var remaining = text
        var pieces: [String] = []
        while remaining.count > config.maxBlockChars {
            let ends = Self.sentenceEndOffsets(in: remaining)
            let cut: String.Index
            if let lastWithin = ends.last(where: { remaining.distance(from: remaining.startIndex, to: $0) <= config.maxBlockChars }) {
                cut = lastWithin
            } else {
                cut = Self.fallbackCutIndex(in: remaining, maxChars: config.maxBlockChars)
            }
            let chunk = String(remaining[..<cut]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !chunk.isEmpty {
                pieces.append(chunk)
            }
            remaining = Self.trimLeadingWhitespace(String(remaining[cut...]))
        }
        let finalTrimmed = remaining.trimmingCharacters(in: .whitespacesAndNewlines)
        if !finalTrimmed.isEmpty {
            pieces.append(finalTrimmed)
        }
        return pieces
    }

    private func enqueueBlock(_ rawText: String) {
        let record = BlockRecord(index: blocks.count, rawText: rawText)
        blocks.append(record)
        scheduleNextIfPossible()
    }

    private func scheduleNextIfPossible() {
        while inFlightCount < config.maxConcurrentJobs && dispatchCursor < blocks.count {
            let idx = dispatchCursor
            dispatchCursor += 1
            let before = buildBeforeContext(beforeBlockIndex: idx)
            blocks[idx].state = .inFlight
            blocks[idx].beforeContextChars = before.count
            maxBeforeObserved = max(maxBeforeObserved, before.count)
            inFlightCount += 1

            let input = PolishBlockInput(
                blockIndex: idx,
                rawText: blocks[idx].rawText,
                beforeContext: before,
                summaryContext: summaryContext
            )
            let handler = self.polish

            Task { [weak self] in
                let outcome: Result<String, Error>
                do {
                    let result = try await handler(input)
                    outcome = .success(result)
                } catch {
                    outcome = .failure(error)
                }
                await self?.completeBlock(index: idx, outcome: outcome)
            }
        }
    }

    private func completeBlock(index idx: Int, outcome: Result<String, Error>) {
        guard idx < blocks.count else { return }
        switch outcome {
        case .success(let text):
            let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
            blocks[idx].state = .polished(trimmed.isEmpty ? blocks[idx].rawText : trimmed)
        case .failure(let error):
            blocks[idx].state = .failed(error.localizedDescription)
            if !retryQueue.contains(idx) {
                retryQueue.append(idx)
            }
        }
        inFlightCount = max(0, inFlightCount - 1)
        scheduleNextIfPossible()
        if inFlightCount == 0 && dispatchCursor >= blocks.count {
            let waiters = idleWaiters
            idleWaiters.removeAll()
            for waiter in waiters {
                waiter.resume()
            }
        }
    }

    private func waitUntilIdle() async {
        guard inFlightCount > 0 || dispatchCursor < blocks.count else { return }
        await withCheckedContinuation { continuation in
            idleWaiters.append(continuation)
        }
    }

    private func buildBeforeContext(beforeBlockIndex idx: Int) -> String {
        guard idx > 0, config.maxBeforeChars > 0 else { return "" }
        // Build trailing context from the most recent blocks (only need enough trailing text
        // to cover `maxBeforeChars` plus a margin for sentence-start alignment).
        var collected: [String] = []
        var totalChars = 0
        let scanBudget = config.maxBeforeChars * 2 + 128
        for prev in stride(from: idx - 1, through: 0, by: -1) {
            let text = blocks[prev].effectiveText
            collected.append(text)
            totalChars += text.count
            if totalChars >= scanBudget {
                break
            }
        }
        let joined = Self.joinAll(collected.reversed())
        return Self.trailingBeforeContext(from: joined, maxChars: config.maxBeforeChars)
    }

    // MARK: - Sentence & Context Pure Helpers (ported from Mac compose/before.go & livepolish_stop.go)

    /// Extracts trailing `<= maxChars` of cleaned text, preferring a sentence start
    /// (exact port of Mac `liveContext(cleaned, most)`).
    public static func trailingBeforeContext(from cleaned: String, maxChars: Int) -> String {
        let trimmed = cleaned.trimmingCharacters(in: .whitespacesAndNewlines)
        guard maxChars > 0, !trimmed.isEmpty else { return "" }
        if trimmed.count <= maxChars {
            return trimmed
        }
        for end in sentenceEndOffsets(in: trimmed) {
            let rest = trimLeadingWhitespace(String(trimmed[end...]))
            if !rest.isEmpty && rest.count <= maxChars {
                return rest
            }
        }
        return String(trimmed.suffix(maxChars))
    }

    /// Returns indices in `text` immediately after sentence-ending punctuation (and closing
    /// quotes/brackets) or before line breaks, mirroring Mac `compose.SentenceEnds`.
    public static func sentenceEndOffsets(in text: String) -> [String.Index] {
        var ends: [String.Index] = []
        let strongEnders: Set<Character> = ["。", "！", "？", "!", "?", "；", ";", "…"]
        let closingMarks: Set<Character> = ["”", "’", "\"", "'", "」", "』", "）", ")", "]"]

        var i = text.startIndex
        while i < text.endIndex {
            let ch = text[i]
            if strongEnders.contains(ch) {
                var j = text.index(after: i)
                while j < text.endIndex && strongEnders.contains(text[j]) {
                    j = text.index(after: j)
                }
                while j < text.endIndex && closingMarks.contains(text[j]) {
                    j = text.index(after: j)
                }
                if !text[..<j].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    if ends.last != j {
                        ends.append(j)
                    }
                }
                i = j
                continue
            }
            if ch == "." {
                var j = text.index(after: i)
                while j < text.endIndex && closingMarks.contains(text[j]) {
                    j = text.index(after: j)
                }
                let followedByBoundary = (j == text.endIndex) || text[j].isWhitespace
                if followedByBoundary && !text[..<j].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    if ends.last != j {
                        ends.append(j)
                    }
                }
                i = j
                continue
            }
            if ch == "\n" {
                if !text[..<i].trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
                    if ends.last != i {
                        ends.append(i)
                    }
                }
                i = text.index(after: i)
                continue
            }
            i = text.index(after: i)
        }
        return ends
    }

    private static func fallbackCutIndex(in text: String, maxChars: Int) -> String.Index {
        let limit = text.index(text.startIndex, offsetBy: min(maxChars, text.count))
        let clauseMarks: Set<Character> = ["，", ",", "、", "：", ":"]
        var lastClause: String.Index?
        var lastSpace: String.Index?

        var i = text.startIndex
        while i < limit {
            let ch = text[i]
            let next = text.index(after: i)
            if clauseMarks.contains(ch) {
                lastClause = next
            } else if ch.isWhitespace {
                lastSpace = i
            }
            i = next
        }
        if let clause = lastClause, text.distance(from: text.startIndex, to: clause) >= maxChars / 2 {
            return clause
        }
        if let space = lastSpace, text.distance(from: text.startIndex, to: space) >= maxChars / 2 {
            return space
        }
        return limit
    }

    private static func trimLeadingWhitespace(_ s: String) -> String {
        guard let firstNonWS = s.firstIndex(where: { !$0.isWhitespace }) else {
            return ""
        }
        return String(s[firstNonWS...])
    }

    private static func joinSegments(_ lhs: String, _ rhs: String) -> String {
        let a = lhs.trimmingCharacters(in: .whitespacesAndNewlines)
        let b = rhs.trimmingCharacters(in: .whitespacesAndNewlines)
        if a.isEmpty { return b }
        if b.isEmpty { return a }
        if a.contains("\n") || b.contains("\n") {
            return a + "\n" + b
        }
        if let last = a.unicodeScalars.last, let first = b.unicodeScalars.first,
           last.isASCII && first.isASCII {
            return a + " " + b
        }
        return a + b
    }

    private static func joinAll(_ parts: [String]) -> String {
        var result = ""
        for part in parts {
            result = joinSegments(result, part)
        }
        return result
    }
}
