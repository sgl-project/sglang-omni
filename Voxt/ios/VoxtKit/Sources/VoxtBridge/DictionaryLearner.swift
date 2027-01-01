import Foundation

/// A candidate correction detected when the user edits freshly dictated text,
/// pairing the user's intended `term` with an optional misrecognised `alias`
/// (empty when the original word was an unrelated typo that should not pollute aliases).
public struct DictionarySuggestion: Codable, Equatable, Hashable, Sendable {
    public let term: String
    public let alias: String

    public init(term: String, alias: String) {
        self.term = term
        self.alias = alias
    }
}

/// Outcome of classifying a user's edit against the 3-tier dictionary filter.
public enum CorrectionDecision: Equatable, Sendable {
    /// High-confidence dictionary term (Tier 1 proper noun/OOV, Tier 2 CJK homophone,
    /// or Tier 3 repeated correction >= 2x) — prompt the user to add it now.
    case suggest(DictionarySuggestion)
    /// Ordinary/common word edited once — record silently and prompt only if repeated.
    case deferUntilRepeated(DictionarySuggestion)
    /// Not a dictionary candidate (rewrite, punctuation, numbers, already learned, etc.).
    case ignore
}

/// Lightweight dictionary term summary synced to the App Group so the keyboard
/// extension never prompts to add a term/alias pair that is already learned.
public struct KnownDictionaryTerm: Codable, Equatable, Hashable, Sendable {
    public let term: String
    public let aliases: [String]

    public init(term: String, aliases: [String] = []) {
        self.term = term
        self.aliases = aliases
    }
}

/// Persisted repeat-correction counter so ordinary words only prompt after
/// the user has had to fix the same word repeatedly.
public struct CorrectionHistoryEntry: Codable, Equatable, Sendable {
    public var normalizedTerm: String
    public var count: Int
    public var lastSeenAt: Date

    public init(normalizedTerm: String, count: Int, lastSeenAt: Date = Date()) {
        self.normalizedTerm = normalizedTerm
        self.count = count
        self.lastSeenAt = lastSeenAt
    }
}

/// Snapshot of the most recent keyboard insertion so edits made after switching
/// away to another keyboard and back can still be detected safely.
public struct TrackedInsertion: Codable, Equatable, Sendable {
    public let text: String
    public let prefixAnchor: String
    public let documentID: String?
    public let insertedAt: Date

    public init(text: String, prefixAnchor: String, documentID: String?, insertedAt: Date = Date()) {
        self.text = text
        self.prefixAnchor = prefixAnchor
        self.documentID = documentID
        self.insertedAt = insertedAt
    }
}

/// Pure, cross-platform edit-to-dictionary detector with a 3-tier precision filter:
/// - Tier 1 (1st edit): Proper nouns, acronyms, camelCase/brand terms, alphanumeric
///   technical terms, or OOV words unknown to the system English lexicon.
/// - Tier 2 (1st edit): Chinese homophone / near-homophone proper-noun fixes
///   (via native CoreFoundation pinyin transliteration), rejecting unrelated meaning edits.
/// - Tier 3 (2nd edit): Common words (e.g. lowercase "evaluation", everyday Chinese words)
///   are deferred silently on edit #1 and promoted only if the user fixes the same term again.
public enum DictionaryLearner {
    private static let maxSpanCharacters = 32
    private static let maxLatinWords = 3
    private static let anchorLength = 24
    public static let repeatWindowSeconds: TimeInterval = 7 * 24 * 3600

    /// Extracts a trailing anchor from the text preceding an insertion point.
    public static func makePrefixAnchor(from beforeInsertion: String?) -> String {
        guard let before = beforeInsertion, !before.isEmpty else { return "" }
        return String(before.suffix(anchorLength))
    }

    /// Convenience wrapper returning a suggestion only when the 3-tier filter approves prompting now.
    public static func detectCorrection(
        original: String,
        edited: String,
        knownTerms: [KnownDictionaryTerm] = [],
        priorRepeatCount: (String) -> Int = { _ in 0 },
        isCommonEnglishWord: ((String) -> Bool)? = nil
    ) -> DictionarySuggestion? {
        if case .suggest(let suggestion) = evaluateCorrection(
            original: original,
            edited: edited,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: isCommonEnglishWord
        ) {
            return suggestion
        }
        return nil
    }

    /// Full 3-tier classification of a single edit pass between `original` and `edited`.
    public static func evaluateCorrection(
        original: String,
        edited: String,
        knownTerms: [KnownDictionaryTerm] = [],
        priorRepeatCount: (String) -> Int = { _ in 0 },
        isCommonEnglishWord: ((String) -> Bool)? = nil
    ) -> CorrectionDecision {
        let origTrimmed = original.trimmingCharacters(in: .whitespacesAndNewlines)
        let editTrimmed = edited.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !origTrimmed.isEmpty, !editTrimmed.isEmpty, origTrimmed != editTrimmed else {
            return .ignore
        }

        let origChars = Array(origTrimmed)
        let editChars = Array(editTrimmed)

        // 1. Common prefix length.
        var prefix = 0
        while prefix < origChars.count && prefix < editChars.count && origChars[prefix] == editChars[prefix] {
            prefix += 1
        }

        // 2. Common suffix length (without overlapping prefix).
        var suffix = 0
        while suffix < (origChars.count - prefix) &&
              suffix < (editChars.count - prefix) &&
              origChars[origChars.count - 1 - suffix] == editChars[editChars.count - 1 - suffix] {
            suffix += 1
        }

        // 3. Expand across partial Latin/ASCII word boundaries so "voxt" -> "Voxt"
        //    yields ("voxt", "Voxt") instead of ("v", "V"), while keeping CJK crisp.
        while prefix > 0 && isASCIIWordChar(origChars[prefix - 1]) {
            let origNext = prefix < origChars.count ? origChars[prefix] : nil
            let editNext = prefix < editChars.count ? editChars[prefix] : nil
            if (origNext.map(isASCIIWordChar) ?? false) || (editNext.map(isASCIIWordChar) ?? false) {
                prefix -= 1
            } else {
                break
            }
        }
        while suffix > 0 && isASCIIWordChar(origChars[origChars.count - suffix]) {
            let origEnd = origChars.count - suffix
            let editEnd = editChars.count - suffix
            let origPrev = origEnd > prefix ? origChars[origEnd - 1] : nil
            let editPrev = editEnd > prefix ? editChars[editEnd - 1] : nil
            if (origPrev.map(isASCIIWordChar) ?? false) || (editPrev.map(isASCIIWordChar) ?? false) {
                suffix -= 1
            } else {
                break
            }
        }

        // 3b. Expand 1-char CJK homophone name edits (e.g. "张伟" -> "张玮" where "张" matched prefix)
        //     left across a leading Chinese surname so the full 2-char name is captured cleanly.
        if (origChars.count - suffix - prefix) == 1 &&
           (editChars.count - suffix - prefix) == 1 &&
           prefix > 0 &&
           isCJKScalar(origChars[prefix].unicodeScalars.first ?? Unicode.Scalar(0)) &&
           isCJKScalar(editChars[prefix].unicodeScalars.first ?? Unicode.Scalar(0)) &&
           commonChineseSurnames.contains(origChars[prefix - 1]) &&
           pinyinSignature(String(origChars[prefix])) == pinyinSignature(String(editChars[prefix])) {
            prefix -= 1
        }

        let origEnd = max(prefix, origChars.count - suffix)
        let editEnd = max(prefix, editChars.count - suffix)
        let rawAlias = String(origChars[prefix..<origEnd])
        let rawTerm = String(editChars[prefix..<editEnd])
        let atSentenceStart = isAtSentenceStart(chars: editChars, index: prefix)
        let checker = isCommonEnglishWord ?? Self.defaultIsCommonEnglishWord

        // If two separate spans were edited in one pass (e.g. "马克斯语音说法" -> "Voxt 语音输入法"),
        // split on the longest unchanged interior anchor and classify each span cleanly.
        if let splitDecision = bestDecisionAcrossInteriorAnchor(
            rawAlias: rawAlias,
            rawTerm: rawTerm,
            atSentenceStart: atSentenceStart,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: checker
        ) {
            return splitDecision
        }

        let preserved = prefix + suffix
        if preserved < 2 && origChars.count > 14 {
            return .ignore
        }

        let alias = cleanSpan(rawAlias)
        let term = cleanSpan(rawTerm)
        return classifySpan(
            term: term,
            alias: alias,
            atSentenceStart: atSentenceStart,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: checker
        )
    }

    /// Evaluates a host text field edit against a saved `TrackedInsertion`.
    public static func evaluateCorrectionInField(
        tracked: TrackedInsertion,
        beforeCaret: String?,
        afterCaret: String?,
        currentDocumentID: String?,
        now: Date = Date(),
        maxAge: TimeInterval = 300,
        knownTerms: [KnownDictionaryTerm] = [],
        priorRepeatCount: (String) -> Int = { _ in 0 },
        isCommonEnglishWord: ((String) -> Bool)? = nil
    ) -> CorrectionDecision {
        guard now.timeIntervalSince(tracked.insertedAt) <= maxAge else { return .ignore }
        if let trackedDoc = tracked.documentID, let currentDoc = currentDocumentID, trackedDoc != currentDoc {
            return .ignore
        }
        let combined = (beforeCaret ?? "") + (afterCaret ?? "")
        guard !combined.isEmpty else { return .ignore }

        let candidate: String
        if !tracked.prefixAnchor.isEmpty, let range = combined.range(of: tracked.prefixAnchor, options: .backwards) {
            candidate = String(combined[range.upperBound...])
        } else {
            let maxWindow = tracked.text.count + maxSpanCharacters
            candidate = combined.count > maxWindow ? String(combined.suffix(maxWindow)) : combined
        }

        guard candidate != tracked.text else { return .ignore }
        return evaluateCorrection(
            original: tracked.text,
            edited: candidate,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: isCommonEnglishWord
        )
    }

    /// Convenience field detector returning a suggestion only when approved to prompt now.
    public static func detectCorrectionInField(
        tracked: TrackedInsertion,
        beforeCaret: String?,
        afterCaret: String?,
        currentDocumentID: String?,
        now: Date = Date(),
        maxAge: TimeInterval = 300,
        knownTerms: [KnownDictionaryTerm] = [],
        priorRepeatCount: (String) -> Int = { _ in 0 },
        isCommonEnglishWord: ((String) -> Bool)? = nil
    ) -> DictionarySuggestion? {
        if case .suggest(let suggestion) = evaluateCorrectionInField(
            tracked: tracked,
            beforeCaret: beforeCaret,
            afterCaret: afterCaret,
            currentDocumentID: currentDocumentID,
            now: now,
            maxAge: maxAge,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: isCommonEnglishWord
        ) {
            return suggestion
        }
        return nil
    }

    // MARK: - 3-Tier Classification

    private static func classifySpan(
        term: String,
        alias: String,
        atSentenceStart: Bool,
        knownTerms: [KnownDictionaryTerm],
        priorRepeatCount: (String) -> Int,
        isCommonEnglishWord: (String) -> Bool
    ) -> CorrectionDecision {
        guard isValidCandidate(term: term, alias: alias) else {
            return .ignore
        }

        let termHasLatin = containsLatinLetter(term)
        let termHasCJK = containsCJK(term)
        let aliasHasCJK = containsCJK(alias)

        // Tier 1: High-confidence proper noun / technical / brand / OOV Latin term.
        // Auto-learned dictionary entries store the vocabulary word itself (alias = "")
        // rather than a brittle mishearing->replacement rule.
        if termHasLatin && isTier1LatinOrMixedTerm(term, atSentenceStart: atSentenceStart, isCommonEnglishWord: isCommonEnglishWord) {
            guard !isAlreadyLearned(term: term, alias: "", knownTerms: knownTerms) else {
                return .ignore
            }
            return .suggest(DictionarySuggestion(term: term, alias: ""))
        }

        // Tier 2: Chinese homophone / near-homophone proper-noun correction (e.g. 张伟 -> 张玮).
        // Must be a same-length substitution (not a grammar prefix/suffix insertion like 更贵 -> 是更贵)
        // and never a modal/filler phrase ending in 吗/嘛/吧/呢/啊/呀/的/了.
        if termHasCJK && !termHasLatin && aliasHasCJK {
            let similarity = pinyinSimilarity(term, alias)
            let isCommonPhrase = commonChineseStopwords.contains(term)
            let isModalOrParticle = term.last.map { chineseModalOrParticleChars.contains($0) } ?? false
            let isPureSubstringInsert = term.contains(alias) || alias.contains(term)
            if !isCommonPhrase && !isModalOrParticle && !isPureSubstringInsert &&
               term.count == alias.count && term.count >= 2 && term.count <= 5 && similarity >= 0.70 {
                guard !isAlreadyLearned(term: term, alias: "", knownTerms: knownTerms) else {
                    return .ignore
                }
                return .suggest(DictionarySuggestion(term: term, alias: ""))
            }
            // Unrelated Chinese edit (meaning/grammar swap like 卖的->端的, 今天->明天) is not a dictionary term.
            if similarity < 0.45 && commonChineseStopwords.contains(term) {
                return .ignore
            }
        }

        // Tier 3: Ordinary word (e.g. lowercase common English "evaluation", or non-homophone Chinese).
        // Only suggest the clean word itself if the user had to fix it repeatedly (>= 2x).
        guard !isAlreadyLearned(term: term, alias: "", knownTerms: knownTerms) else {
            return .ignore
        }
        let suggestion = DictionarySuggestion(term: term, alias: "")
        if priorRepeatCount(term.lowercased()) >= 1 {
            return .suggest(suggestion)
        }
        return .deferUntilRepeated(suggestion)
    }

    /// True when a Latin or mixed-script term looks like a proper noun, brand,
    /// acronym, technical identifier, or out-of-vocabulary word rather than an
    /// ordinary everyday English word like "evaluation" or "project".
    static func isTier1LatinOrMixedTerm(
        _ term: String,
        atSentenceStart: Bool,
        isCommonEnglishWord: (String) -> Bool
    ) -> Bool {
        // Mixed CJK+Latin spans containing Chinese grammatical particles (的/是/了/和/跟/吗...) are clauses, not terms.
        if containsCJK(term) && term.contains(where: { chineseClauseGrammarChars.contains($0) }) {
            return false
        }
        // Technical identifiers with digits or punctuation (e.g. Qwen3-ASR, gpt-4o, iOS18, C++).
        if term.unicodeScalars.contains(where: { CharacterSet.decimalDigits.contains($0) }) {
            return true
        }
        if term.contains("-") || term.contains("_") || term.contains(".") || term.contains("/") {
            return true
        }

        let words = term.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        guard !words.isEmpty else { return false }

        for (index, word) in words.enumerated() {
            let letters = word.unicodeScalars.filter { CharacterSet.letters.contains($0) }
            guard !letters.isEmpty else { continue }
            let upperCount = letters.filter { CharacterSet.uppercaseLetters.contains($0) }.count
            let lowerCount = letters.filter { CharacterSet.lowercaseLetters.contains($0) }.count

            // ALL-CAPS acronym (ASR, GTCRN, LLM, API, CUDA) or camelCase / PascalCase with internal caps (SGLang, iPhone, iOS, XcodeGen, TestFlight).
            if upperCount >= 2 {
                return true
            }
            if upperCount == 1, let first = word.unicodeScalars.first, !CharacterSet.uppercaseLetters.contains(first) {
                return true // e.g. iOS, iPhone, eBay, macOS
            }

            // Pure Latin word: check system English lexicon in lowercase!
            if !containsCJK(word) {
                let lower = word.lowercased()
                let isKnownLower = isCommonEnglishWord(lower)
                // Unknown to English spellchecker (e.g. "Voxt", "voxt", "Kubernetes", "Anthropic", "DocuMeow") -> Tier 1!
                if !isKnownLower && lower.count >= 2 {
                    return true
                }
                // Capitalized proper noun NOT at sentence start (e.g. "用 Claude 写代码", "在 Linear 里建单"):
                let wordAtSentenceStart = atSentenceStart && index == 0
                if upperCount == 1 && lowerCount >= 1 && !wordAtSentenceStart && !commonEnglishFunctionWords.contains(lower) {
                    return true
                }
            }
        }
        return false
    }

    /// Decides whether `alias` is a genuine phonetic/orthographic misrecognition
    /// worth storing alongside `term` (vs. unrelated garbage like "软历" for "evaluation").
    static func shouldKeepAlias(term: String, alias: String, isTier1ProperNoun: Bool) -> Bool {
        guard !alias.isEmpty, alias.caseInsensitiveCompare(term) != .orderedSame else {
            return false
        }
        let termLatin = containsLatinLetter(term)
        let aliasCJK = containsCJK(alias)
        // Cross-script transliteration for a Tier 1 brand/proper noun (e.g. 马克斯 -> Voxt, 客来德 -> Claude, 千问三 -> Qwen3-ASR):
        // keeping the Chinese phonetic alias directly helps LLM cleanup fix future ASR outputs.
        if isTier1ProperNoun && termLatin && aliasCJK {
            return true
        }
        // Same-script CJK: keep alias only when phonetically related (homophone/near-homophone).
        if containsCJK(term) && aliasCJK {
            return pinyinSimilarity(term, alias) >= 0.45
        }
        // Same-script Latin: keep alias when orthographically similar (e.g. "kuber netes" -> "Kubernetes").
        if termLatin && containsLatinLetter(alias) {
            let a = compactAlnum(term)
            let b = compactAlnum(alias)
            return normalizedEditSimilarity(a, b) >= 0.45
        }
        return false
    }

    // MARK: - Zero-IPC Common English Lexicon & Pinyin Helpers

    /// Pure-Swift zero-IPC set of common everyday & technical English words that should
    /// defer to Tier 3 (repeated edits) instead of triggering Tier 1 proper-noun prompts.
    /// Avoids system spellchecker XPC completely so the keyboard extension
    /// never stalls on AppleSpell or exceeds its tight memory ceiling.
    private static let commonEverydayEnglishWords: Set<String> = [
        "about", "above", "accept", "access", "account", "action", "active", "actual", "actually",
        "added", "adding", "address", "after", "afternoon", "again", "against", "agent", "agree",
        "alert", "allow", "allowed", "almost", "alone", "along", "already", "also", "always",
        "amount", "analysis", "another", "answer", "anyone", "anything", "anyway", "app", "apple",
        "apply", "apps", "archive", "area", "around", "article", "audio", "auto", "automatic",
        "available", "avoid", "away", "back", "background", "backup", "bad", "base", "basic",
        "batch", "battery", "because", "become", "before", "begin", "behavior", "behind", "being",
        "believe", "below", "benchmark", "best", "beta", "better", "between", "big", "billing",
        "block", "blocked", "bluetooth", "board", "body", "book", "both", "bottom", "branch",
        "break", "brief", "bring", "broken", "browser", "budget", "buffer", "bug", "bugs",
        "build", "building", "built", "button", "buttons", "buy", "cache", "call", "called",
        "calling", "camera", "cancel", "cancelled", "cannot", "cantonese", "capture", "card",
        "care", "case", "cases", "catch", "cause", "center", "certain", "change", "changed",
        "changes", "channel", "chart", "chat", "cheap", "check", "checked", "checking", "chinese",
        "choice", "choose", "class", "clean", "cleaned", "cleanup", "clear", "click", "client",
        "clip", "close", "closed", "cloud", "code", "coding", "collect", "color", "column",
        "come", "coming", "command", "comment", "comments", "commit", "common", "company",
        "compare", "complete", "completed", "complex", "computer", "config", "confirm", "connect",
        "connected", "connection", "console", "contact", "content", "context", "continue",
        "control", "convert", "copy", "core", "correct", "correction", "cost", "could", "count",
        "country", "course", "cover", "crash", "crashed", "create", "created", "credit", "current",
        "currently", "custom", "customer", "daily", "dark", "dashboard", "data", "database",
        "date", "day", "days", "dead", "deadline", "deal", "debug", "decide", "decision", "decode",
        "default", "delay", "delete", "deleted", "deliver", "delivery", "demo", "depend",
        "deploy", "deployed", "describe", "description", "design", "desktop", "detail", "details",
        "detect", "detected", "detection", "device", "devices", "diagnostic", "diagnostics",
        "dialog", "dictation", "dictionary", "diff", "different", "direct", "directly", "directory",
        "disable", "disabled", "discard", "discuss", "discussion", "disk", "dismiss", "display",
        "distribute", "distribution", "doc", "docs", "document", "documentation", "doing", "done",
        "double", "down", "download", "draft", "drive", "drop", "dropped", "duration", "during",
        "each", "early", "easy", "edit", "edited", "editing", "editor", "effect", "either",
        "else", "email", "empty", "enable", "enabled", "encode", "end", "ended", "endpoint",
        "engine", "english", "enough", "enter", "entry", "environment", "equal", "error", "errors",
        "estimate", "eval", "evaluate", "evaluation", "even", "evening", "event", "events", "ever",
        "every", "everyone", "everything", "exact", "exactly", "example", "examples", "exception",
        "execute", "exist", "existing", "exit", "expect", "expected", "experience", "experiment",
        "experimental", "expire", "expired", "explain", "export", "exported", "extension",
        "external", "extra", "face", "fact", "fail", "failed", "failure", "fallback", "false",
        "family", "fast", "faster", "feature", "features", "feedback", "feel", "feeling", "fetch",
        "few", "field", "file", "files", "fill", "filter", "final", "finally", "find", "finding",
        "fine", "finish", "finished", "first", "fix", "fixed", "fixes", "fixing", "flag", "flow",
        "focus", "folder", "follow", "font", "force", "fork", "form", "format", "forward", "found",
        "frame", "framework", "free", "freeze", "freezing", "fresh", "friend", "from", "front",
        "frozen", "full", "fully", "function", "future", "gain", "game", "gate", "general",
        "generate", "generated", "getting", "give", "given", "glass", "global", "globe", "goal",
        "going", "good", "google", "grade", "graph", "great", "green", "group", "groups", "guard",
        "guess", "guide", "half", "hand", "handle", "handled", "handler", "hang", "happen",
        "happened", "happy", "hard", "hardware", "have", "having", "head", "header", "health",
        "hear", "heard", "heavy", "height", "hello", "help", "helpful", "here", "hidden", "hide",
        "high", "higher", "highlight", "hint", "hints", "history", "hold", "home", "honest",
        "hook", "hope", "host", "hour", "hours", "house", "however", "human", "icon", "idea",
        "ideal", "idle", "ignore", "ignored", "image", "images", "immediately", "impact",
        "implement", "implementation", "import", "important", "improve", "improvement", "include",
        "included", "including", "index", "indicator", "info", "information", "init", "initial",
        "input", "insert", "inserted", "insertion", "inside", "inspect", "install", "installed",
        "instance", "instant", "instead", "instruction", "integration", "intent", "interactive",
        "interface", "internal", "internet", "interrupt", "interrupted", "interval", "into",
        "invalid", "invite", "issue", "issues", "item", "items", "itself", "japanese", "job",
        "join", "json", "jump", "just", "keep", "keeping", "kept", "key", "keyboard", "keyboards",
        "keychain", "keys", "keyword", "kill", "killed", "kind", "know", "knowledge", "known",
        "label", "labels", "land", "landing", "language", "languages", "laptop", "large", "larger",
        "last", "late", "latency", "later", "latest", "launch", "layer", "layout", "lead", "leak",
        "learn", "learned", "learning", "least", "leave", "left", "length", "less", "let", "letter",
        "level", "levels", "library", "license", "life", "lifecycle", "light", "like", "likely",
        "limit", "limited", "line", "linear", "lines", "link", "linked", "links", "list", "listen",
        "listening", "little", "live", "load", "loaded", "loading", "local", "locally", "location",
        "lock", "locked", "log", "logged", "logger", "logging", "logic", "login", "logs", "long",
        "longer", "look", "looking", "lookup", "loop", "lose", "loss", "lost", "lot", "loud",
        "love", "low", "lower", "machine", "made", "mail", "main", "maintain", "major", "make",
        "making", "manage", "manager", "manual", "manually", "many", "map", "mark", "marked",
        "marker", "market", "match", "matched", "matching", "material", "matrix", "matter", "max",
        "maybe", "mean", "meaning", "means", "measure", "measured", "media", "medium", "meet",
        "meeting", "meetings", "member", "memory", "mention", "menu", "merge", "merged", "message",
        "messages", "meta", "metadata", "method", "metric", "metrics", "mic", "microphone",
        "middle", "migrate", "migration", "millisecond", "milliseconds", "min", "mind", "minimal",
        "minimum", "minor", "minute", "minutes", "mirror", "miss", "missed", "missing", "mistake",
        "mix", "mixed", "mobile", "mock", "mode", "model", "models", "modes", "modify", "module",
        "moment", "money", "monitor", "month", "months", "more", "morning", "most", "mostly",
        "motion", "mount", "move", "moved", "moving", "much", "multi", "multiple", "music", "must",
        "mute", "muted", "name", "named", "names", "narrow", "native", "natural", "navigation",
        "near", "need", "needed", "needs", "negative", "nested", "network", "never", "new",
        "newer", "news", "next", "nice", "night", "nil", "no", "node", "noise", "noisy", "none",
        "normal", "normally", "not", "note", "notes", "nothing", "notice", "notification",
        "notify", "now", "null", "number", "numbers", "object", "observe", "observer", "offline",
        "offset", "often", "okay", "old", "older", "once", "one", "online", "only", "open",
        "opened", "opening", "operation", "option", "optional", "options", "orange", "order",
        "ordinary", "origin", "original", "other", "others", "otherwise", "our", "out", "outcome",
        "output", "outputs", "outside", "over", "overall", "overhead", "overlap", "overlay",
        "override", "own", "owner", "package", "page", "pages", "pair", "panel", "paper",
        "paragraph", "param", "parameter", "params", "parent", "parse", "parser", "part",
        "partial", "partials", "particle", "pass", "passed", "passing", "password", "past",
        "paste", "patch", "path", "paths", "pattern", "patterns", "pause", "paused", "pay",
        "payload", "payment", "peak", "pending", "people", "per", "percent", "perfect", "perform",
        "performance", "perhaps", "period", "permanent", "permission", "permissions", "persist",
        "persistent", "person", "personal", "phase", "phone", "photo", "phrase", "physical",
        "pick", "picker", "picture", "piece", "pill", "pin", "ping", "pipe", "pipeline", "place",
        "plain", "plan", "planning", "platform", "play", "playback", "playing", "please", "plugin",
        "plugins", "plus", "podcast", "point", "pointer", "policy", "poll", "polling", "pool",
        "pop", "popup", "port", "portrait", "position", "positive", "possible", "post", "power",
        "practice", "precision", "predict", "predicted", "prefer", "preference", "preferences",
        "preferred", "prefix", "prepare", "prepared", "present", "presentation", "preserve",
        "preset", "presets", "press", "pressed", "pressing", "pressure", "pretty", "prevent",
        "preview", "previous", "previously", "price", "primary", "print", "prior", "priority",
        "privacy", "private", "probably", "probe", "problem", "problems", "process", "processing",
        "product", "production", "profile", "program", "progress", "project", "projects", "promise",
        "promote", "prompt", "prompts", "proof", "proper", "property", "protect", "protection",
        "protocol", "prototype", "prove", "proved", "provide", "provided", "provider", "providers",
        "proxy", "public", "publish", "published", "pull", "pure", "purpose", "push", "pushed",
        "put", "quality", "query", "question", "questions", "queue", "queued", "quick", "quickly",
        "quiet", "quit", "quite", "quote", "race", "radio", "raise", "ram", "random", "range",
        "rate", "ratio", "raw", "reach", "read", "readable", "reader", "reading", "ready", "real",
        "really", "realtime", "reason", "reboot", "rebuild", "recall", "receive", "received",
        "recent", "recently", "recognize", "recognized", "recommend", "recommended", "record",
        "recorded", "recorder", "recording", "recordings", "recover", "recovery", "red",
        "redirect", "reduce", "ref", "reference", "refresh", "region", "register", "registered",
        "regression", "regular", "reject", "rejected", "related", "relation", "relative",
        "release", "released", "relevant", "reliable", "reload", "remain", "remaining", "remember",
        "remote", "remove", "removed", "rename", "render", "rendered", "rendering", "reopen",
        "repeat", "repeated", "replace", "replaced", "replacement", "replay", "reply", "repo",
        "report", "reported", "reproduce", "request", "requested", "require", "required",
        "requires", "research", "reset", "resolve", "resolved", "resource", "resources", "respect",
        "respond", "responding", "response", "responsive", "rest", "restart", "restore",
        "restored", "restrict", "result", "results", "resume", "resumed", "retain", "retry",
        "return", "returned", "returning", "reuse", "revert", "reverted", "review", "reviewer",
        "rewrite", "rich", "right", "ring", "risk", "role", "roll", "rollback", "room", "root",
        "rough", "round", "route", "router", "routing", "row", "rows", "rule", "rules", "run",
        "runner", "running", "runtime", "safe", "safely", "safety", "said", "same", "sample",
        "samples", "sandbox", "save", "saved", "saving", "say", "saying", "says", "scale", "scan",
        "scanned", "scanner", "scenario", "scene", "schedule", "scheduled", "schema", "scheme",
        "scope", "score", "scratch", "screen", "screenshot", "screenshots", "script", "scripts",
        "scroll", "search", "second", "seconds", "secret", "secrets", "section", "secure",
        "security", "see", "seed", "seeing", "seem", "seems", "seen", "segment", "select",
        "selected", "selection", "selector", "self", "sell", "send", "sending", "sense", "sent",
        "sentence", "sentences", "separate", "sequence", "serial", "series", "serious", "serve",
        "server", "service", "services", "session", "sessions", "set", "sets", "setting",
        "settings", "setup", "several", "shadow", "shape", "share", "shared", "sharing", "sharp",
        "sheet", "shell", "shift", "ship", "shipped", "short", "shortcut", "shorter", "should",
        "show", "showing", "shown", "shows", "shrink", "shut", "shutdown", "side", "sign",
        "signal", "signature", "signed", "signing", "silence", "silent", "silently", "similar",
        "simple", "simply", "simulate", "simulator", "since", "single", "site", "size", "skip",
        "skipped", "sleep", "slice", "slide", "slight", "slightly", "slot", "slow", "slower",
        "small", "smaller", "smart", "smooth", "snap", "snapshot", "snippet", "snippets", "socket",
        "soft", "software", "solid", "solution", "solve", "some", "somebody", "somehow", "someone",
        "something", "sometimes", "soon", "sorry", "sort", "sorted", "sound", "sounds", "source",
        "sources", "space", "span", "spatial", "speak", "speaker", "speaking", "spec", "special",
        "specific", "speech", "speed", "spell", "spelling", "spend", "spent", "split", "spoken",
        "spot", "spring", "stable", "stack", "stage", "stale", "stall", "stalled", "standalone",
        "standard", "start", "started", "starting", "startup", "state", "statement", "static",
        "station", "stats", "status", "stay", "stays", "step", "steps", "sticky", "still", "stop",
        "stopped", "storage", "store", "stored", "story", "straight", "strange", "strategy",
        "stream", "streamer", "streaming", "street", "stress", "strict", "string", "strings",
        "strip", "stroke", "strong", "struct", "structure", "stuck", "studio", "study", "stuff",
        "style", "styles", "subject", "submit", "submitted", "subscribe", "subset", "subview",
        "subway", "succeed", "succeeded", "success", "such", "sudden", "suggest", "suggested",
        "suggestion", "suggestions", "suite", "suites", "sum", "summary", "super", "support",
        "supported", "supports", "suppress", "suppression", "sure", "surface", "suspend",
        "suspended", "swap", "sweep", "swift", "swipe", "switch", "switched", "switching",
        "symbol", "sync", "synced", "syntax", "synthetic", "system", "tab", "table", "tabs",
        "tag", "tags", "tail", "take", "taken", "taking", "talk", "talking", "tap", "tappable",
        "tapped", "tapping", "target", "targets", "task", "tasks", "team", "teardown", "tech",
        "technical", "tell", "telling", "temp", "template", "templates", "temporary", "term",
        "terminal", "terminate", "terminated", "terms", "terse", "test", "tested", "testing",
        "tests", "text", "than", "thank", "thanks", "that", "the", "their", "them", "theme",
        "themselves", "then", "there", "these", "they", "thing", "things", "think", "thinking",
        "third", "this", "those", "though", "thought", "thread", "three", "threshold", "throttle",
        "throttled", "through", "throw", "throws", "thumb", "tick", "ticks", "ticket", "tier",
        "tight", "til", "till", "time", "timeline", "timeout", "timer", "timestamp", "tiny",
        "tip", "title", "today", "together", "toggle", "toggled", "token", "tokens", "told",
        "tomorrow", "tone", "too", "took", "tool", "tools", "top", "topic", "total", "touch",
        "touched", "touches", "touching", "toward", "trace", "track", "tracked", "tracker",
        "tracking", "trade", "traffic", "train", "trailing", "transcribe", "transcribing",
        "transcript", "transcription", "transfer", "transition", "translate", "translating",
        "translation", "transparent", "trap", "treat", "tree", "trigger", "triggered", "trim",
        "trimmed", "true", "trust", "try", "trying", "tune", "turn", "turned", "turning", "turns",
        "twice", "two", "type", "typed", "types", "typing", "typo", "ultra", "unable", "unbounded",
        "under", "understand", "undo", "unexpected", "unfreeze", "unify", "union", "unique", "unit",
        "units", "universal", "unknown", "unless", "unlock", "unresponsive", "unsafe", "unsent",
        "until", "untracked", "unused", "up", "update", "updated", "updating", "upgrade", "upload",
        "uploaded", "uploading", "upon", "upper", "upstream", "url", "urls", "usage", "use",
        "used", "useful", "user", "users", "uses", "using", "usual", "usually", "utility", "valid",
        "validate", "value", "values", "variable", "variant", "variants", "various", "vendor",
        "verbose", "verify", "verified", "version", "versions", "vertical", "very", "via", "video",
        "view", "viewer", "views", "virtual", "visible", "visit", "visual", "vocabulary", "voice",
        "volume", "wait", "waiting", "wake", "walk", "want", "wanted", "wants", "warm", "warmup",
        "warn", "warning", "warnings", "was", "watch", "watchdog", "watcher", "wave", "waveform",
        "way", "ways", "weak", "wear", "web", "webhook", "website", "week", "weekly", "weight",
        "welcome", "well", "went", "were", "wet", "what", "whatever", "when", "whenever", "where",
        "whereas", "whether", "which", "while", "whisper", "whispered", "white", "who", "whole",
        "whose", "why", "wide", "widget", "width", "wifi", "will", "window", "windows", "wipe",
        "wire", "wired", "wireless", "wish", "with", "withdraw", "within", "without", "word",
        "words", "work", "workaround", "worker", "working", "workflow", "works", "workspace",
        "world", "worry", "worse", "worst", "worth", "would", "wrap", "wrapper", "write", "writer",
        "writing", "written", "wrong", "wrote", "yeah", "year", "years", "yellow", "yes",
        "yesterday", "yet", "yield", "you", "your", "yourself", "zero", "zip", "zone", "zoom",
    ]

    static func defaultIsCommonEnglishWord(_ word: String) -> Bool {
        let trimmed = word.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty, !containsCJK(trimmed) else { return false }
        let lower = trimmed.lowercased()
        return commonEnglishFunctionWords.contains(lower) || commonEverydayEnglishWords.contains(lower)
    }

    /// Converts Chinese (or mixed) text into tone-stripped lowercase ASCII pinyin
    /// using CoreFoundation's built-in transliterator (zero dependencies, 100% offline).
    public static func pinyinSignature(_ text: String) -> String {
        let mutable = NSMutableString(string: text) as CFMutableString
        CFStringTransform(mutable, nil, kCFStringTransformToLatin, false)
        CFStringTransform(mutable, nil, kCFStringTransformStripCombiningMarks, false)
        let latin = (mutable as String).lowercased()
        return compactAlnum(latin)
    }

    public static func pinyinSimilarity(_ a: String, _ b: String) -> Double {
        let pa = pinyinSignature(a)
        let pb = pinyinSignature(b)
        guard !pa.isEmpty, !pb.isEmpty else { return 0 }
        return normalizedEditSimilarity(pa, pb)
    }

    private static func compactAlnum(_ text: String) -> String {
        String(text.lowercased().unicodeScalars.filter {
            CharacterSet.alphanumerics.contains($0) && $0.isASCII
        })
    }

    private static func normalizedEditSimilarity(_ a: String, _ b: String) -> Double {
        let ac = Array(a)
        let bc = Array(b)
        let maxLen = max(ac.count, bc.count)
        guard maxLen > 0 else { return 0 }
        if ac == bc { return 1.0 }
        var dp = Array(0...bc.count)
        for i in 1...ac.count {
            var prev = dp[0]
            dp[0] = i
            for j in 1...bc.count {
                let cur = dp[j]
                let cost = ac[i - 1] == bc[j - 1] ? 0 : 1
                dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
                prev = cur
            }
        }
        return max(0.0, 1.0 - Double(dp[bc.count]) / Double(maxLen))
    }

    // MARK: - Span & Boundary Helpers

    private static let trimSet = CharacterSet.whitespacesAndNewlines
        .union(CharacterSet(charactersIn: ".,!?;:()[]\"'“”‘’、，。！？；：（）【】"))

    private static let sentenceBoundarySet = CharacterSet(charactersIn: "\n\r。！？.!?")
    private static let clauseDelimiterSet = CharacterSet(charactersIn: "，、,;；:：")
    private static let chineseModalOrParticleChars: Set<Character> = Set("吗嘛吧呢啊呀哦啦的了")
    private static let chineseClauseGrammarChars: Set<Character> = Set("的是了在和与跟把被就都也还而但吗嘛吧呢啊呀")

    private static let commonEnglishFunctionWords: Set<String> = [
        "the", "this", "that", "these", "those", "there", "their", "they", "them",
        "and", "but", "for", "with", "from", "about", "into", "over", "after",
        "have", "has", "had", "will", "would", "could", "should", "can", "may",
        "very", "just", "also", "then", "than", "when", "what", "where", "which",
        "some", "many", "much", "more", "most", "other", "another", "every", "each",
        "good", "great", "nice", "fine", "okay", "yes", "no", "not", "please", "thanks",
        "hello", "hi", "hey", "today", "tomorrow", "yesterday", "now", "here",
    ]

    private static let commonChineseStopwords: Set<String> = [
        "但是", "这个", "那个", "事情", "东西", "问题", "时候", "地方", "时间", "工作",
        "今天", "明天", "昨天", "现在", "以后", "之前", "然后", "因为", "所以", "如果",
        "而且", "或者", "虽然", "不过", "其实", "应该", "可以", "需要", "已经", "还是",
        "就是", "不是", "没有", "什么", "怎么", "为什么", "一样", "一起", "一下", "一点",
        "一些", "比较", "非常", "特别", "真的", "可能", "大概", "觉得", "感觉", "知道",
        "开始", "结束", "完成", "继续", "确定", "明白", "理解", "意思", "情况", "结果",
        "手机", "电脑", "手机端", "电脑端", "客户端", "语音", "输入法", "语音输入法",
        "我们", "你们", "他们", "她们", "自己", "大家", "别人", "这里", "那里",
    ]

    private static let commonChineseSurnames: Set<Character> = Set(
        "王李张刘陈杨黄赵周吴徐孙胡朱高林何郭马罗梁宋郑谢韩唐冯于董萧程曹袁邓许傅沈曾彭吕苏卢蒋蔡贾丁魏薛叶阎余潘杜戴夏钟汪田任姜范方石姚谭廖邹熊金陆郝孔白崔康毛邱秦江史顾侯邵孟龙万段雷钱汤尹黎易常武乔贺赖龚文"
    )

    private static func cleanSpan(_ raw: String) -> String {
        raw.trimmingCharacters(in: trimSet)
    }

    private static func isAtSentenceStart(chars: [Character], index: Int) -> Bool {
        var i = index - 1
        while i >= 0 && chars[i].isWhitespace {
            i -= 1
        }
        guard i >= 0 else { return true }
        return String(chars[i]).rangeOfCharacter(from: sentenceBoundarySet) != nil
    }

    private static func isAlreadyLearned(
        term: String,
        alias: String,
        knownTerms: [KnownDictionaryTerm]
    ) -> Bool {
        let lowerTerm = term.lowercased()
        let lowerAlias = alias.lowercased()
        for entry in knownTerms {
            let entryTerm = entry.term.trimmingCharacters(in: .whitespacesAndNewlines)
            guard entryTerm.lowercased() == lowerTerm else { continue }
            if lowerAlias.isEmpty || (lowerAlias == lowerTerm && entryTerm == term) {
                return true
            }
            if entry.aliases.contains(where: { $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() == lowerAlias }) {
                return true
            }
        }
        return false
    }

    /// When a single edit pass touches two non-adjacent words (separated by an unchanged
    /// interior anchor like "语音" or " the "), split on the longest shared anchor and
    /// return the highest-signal decision.
    private static func bestDecisionAcrossInteriorAnchor(
        rawAlias: String,
        rawTerm: String,
        atSentenceStart: Bool,
        knownTerms: [KnownDictionaryTerm],
        priorRepeatCount: (String) -> Int,
        isCommonEnglishWord: (String) -> Bool
    ) -> CorrectionDecision? {
        let a = Array(rawAlias)
        let b = Array(rawTerm)
        guard a.count >= 4, b.count >= 4, a.count <= 96, b.count <= 96 else { return nil }

        var bestLen = 0
        var bestAEnd = 0
        var bestBEnd = 0
        var prev = Array(repeating: 0, count: b.count + 1)
        var curr = Array(repeating: 0, count: b.count + 1)
        for i in 1...a.count {
            for j in 1...b.count {
                if a[i - 1] == b[j - 1] {
                    let len = prev[j - 1] + 1
                    curr[j] = len
                    if len > bestLen {
                        bestLen = len
                        bestAEnd = i
                        bestBEnd = j
                    }
                } else {
                    curr[j] = 0
                }
            }
            swap(&prev, &curr)
            curr.withUnsafeMutableBufferPointer { $0.initialize(repeating: 0) }
        }

        guard bestLen >= 2 else { return nil }
        let anchor = String(a[(bestAEnd - bestLen)..<bestAEnd])
        let trimmedAnchor = anchor.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmedAnchor.isEmpty else { return nil }

        let anchorHasCJK = trimmedAnchor.unicodeScalars.contains(where: isCJKScalar)
        let minAnchorLen = anchorHasCJK ? 2 : 4
        guard trimmedAnchor.count >= minAnchorLen else { return nil }

        let aStart = bestAEnd - bestLen
        let bStart = bestBEnd - bestLen
        if aStart > 0 && isASCIIWordChar(a[aStart - 1]) && isASCIIWordChar(a[aStart]) { return nil }
        if bestAEnd < a.count && isASCIIWordChar(a[bestAEnd - 1]) && isASCIIWordChar(a[bestAEnd]) { return nil }
        if bStart > 0 && isASCIIWordChar(b[bStart - 1]) && isASCIIWordChar(b[bStart]) { return nil }
        if bestBEnd < b.count && isASCIIWordChar(b[bestBEnd - 1]) && isASCIIWordChar(b[bestBEnd]) { return nil }

        let leftDecision = classifySpan(
            term: cleanSpan(String(b[0..<bStart])),
            alias: cleanSpan(String(a[0..<aStart])),
            atSentenceStart: atSentenceStart,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: isCommonEnglishWord
        )
        let rightDecision = classifySpan(
            term: cleanSpan(String(b[bestBEnd..<b.count])),
            alias: cleanSpan(String(a[bestAEnd..<a.count])),
            atSentenceStart: false,
            knownTerms: knownTerms,
            priorRepeatCount: priorRepeatCount,
            isCommonEnglishWord: isCommonEnglishWord
        )

        let suggested: [DictionarySuggestion] = [leftDecision, rightDecision].compactMap {
            if case .suggest(let s) = $0 { return s }
            return nil
        }
        if let best = suggested.max(by: { score($0) < score($1) }) {
            return .suggest(best)
        }
        let deferred: [DictionarySuggestion] = [leftDecision, rightDecision].compactMap {
            if case .deferUntilRepeated(let s) = $0 { return s }
            return nil
        }
        if let best = deferred.max(by: { score($0) < score($1) }) {
            return .deferUntilRepeated(best)
        }
        return .ignore
    }

    private static func score(_ s: DictionarySuggestion) -> Int {
        var value = 0
        if s.term.unicodeScalars.contains(where: { $0.value >= 0x41 && $0.value <= 0x5A }) {
            value += 40
        }
        if containsLatinLetter(s.term) {
            value += 20
        }
        if s.term.count >= 2 && s.alias.count >= 2 {
            value += 15
        }
        value -= min(s.term.count, 16)
        return value
    }

    private static func containsLatinLetter(_ text: String) -> Bool {
        text.unicodeScalars.contains { ($0.value >= 0x41 && $0.value <= 0x5A) || ($0.value >= 0x61 && $0.value <= 0x7A) }
    }

    private static func containsCJK(_ text: String) -> Bool {
        text.unicodeScalars.contains(where: isCJKScalar)
    }

    private static func isCJKScalar(_ scalar: Unicode.Scalar) -> Bool {
        let v = scalar.value
        return (v >= 0x4E00 && v <= 0x9FFF) || (v >= 0x3400 && v <= 0x4DBF) || (v >= 0x3040 && v <= 0x30FF) || (v >= 0xAC00 && v <= 0xD7AF)
    }

    private static func isASCIIWordChar(_ ch: Character) -> Bool {
        guard let scalar = ch.unicodeScalars.first, ch.unicodeScalars.count == 1 else { return false }
        let v = scalar.value
        return (v >= 0x30 && v <= 0x39) || (v >= 0x41 && v <= 0x5A) || (v >= 0x61 && v <= 0x7A) || v == 0x2D || v == 0x5F
    }

    private static func isValidCandidate(term: String, alias: String) -> Bool {
        guard !term.isEmpty, !alias.isEmpty, term != alias else { return false }
        guard term.count <= maxSpanCharacters, alias.count <= maxSpanCharacters else { return false }
        guard term.rangeOfCharacter(from: sentenceBoundarySet) == nil,
              alias.rangeOfCharacter(from: sentenceBoundarySet) == nil,
              term.rangeOfCharacter(from: clauseDelimiterSet) == nil else {
            return false
        }
        guard term.unicodeScalars.contains(where: { CharacterSet.letters.contains($0) }),
              alias.unicodeScalars.contains(where: { CharacterSet.letters.contains($0) }) else {
            return false
        }
        let termWords = term.split(whereSeparator: { $0.isWhitespace })
        let aliasWords = alias.split(whereSeparator: { $0.isWhitespace })
        guard termWords.count <= maxLatinWords, aliasWords.count <= maxLatinWords else {
            return false
        }
        return true
    }
}
