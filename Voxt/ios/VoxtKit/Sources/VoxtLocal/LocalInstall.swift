import CryptoKit
import Foundation
import VoxtKit

/// The app's local models, from one folder: an ASR package per size (qasr06am, qasr17x), the Core ML 4B
/// (coreml-4b-am) and its tokenizer (q4b.gguf).
public enum LocalInstall {
    public static let asrPackages = ["qasr06am", "qasr17x"]
    static let parts = asrPackages + ["coreml-4b-am", "q4b.gguf"]

    /// On by default (12-19): with cleanup chosen but the 4B or its tokenizer missing, load recognition only, so a
    /// dictation still types (logged raw_only) instead of failing. A missing ASR is an error either way; nothing falls
    /// back to a server.
    nonisolated(unsafe) public static var recognizeWhenCleanupMissing = true
    /// The last load: preparing while it runs, then ready (with or without cleanup) or failed with the reason.
    public enum LoadState: Equatable, Sendable { case idle, preparing, ready(cleanup: Bool), failed(String) }
    nonisolated(unsafe) public private(set) static var state = LoadState.idle

    /// Candidate switches, so one test build covers every arm: Models/switches.json, read at each load (a change
    /// reloads). Missing keys, or a missing or bad file, keep the defaults. The settings page lists `effective`.
    public struct Switches: Equatable, Sendable {
        public var draftTokens = 16, tailDraft = 2, verifySizes: [Int] = [], fitOutputToKV = false
        public var earlyEverySeconds = 4.0, finalFirst = false
        public var earlyLaterSeconds = 0.0, earlyAfterSeconds = 0.0  // ENG-018
        /// ENG-015 D2: early pass on a pause with new text [pauseSeconds, quietRMS, minNewChars]; empty (default): off.
        public var earlyPause: [Double] = []
        /// MEM-01: release the models this long after the last load request; 0 (the default) keeps them.
        public var idleReleaseSeconds = 0.0
        /// M3: adapt that time to the recent gaps between dictations [floorSeconds, capSeconds, marginSeconds]
        /// (IdleGaps.seconds); needs idleReleaseSeconds > 0. Empty (default): off, the fixed time.
        public var adaptiveIdle: [Double] = []
        /// ENG-010 / ENG-008 candidates for a test build: the 4B package folder (a K16 package sits beside the shipped
        /// one), its decode function, and the early clean-up gate [minNewChars, quietSeconds, quietRMS, maxBacklog]
        /// (empty: off). Defaults are the shipped behavior.
        public var cleanFolder = "coreml-4b-am", cleanDecode = false, earlyGate: [Double] = []
        /// ENG-014: clean the text so far while recording, as the Mac experiments do (relay.earlyPass). Off by default.
        public var earlyPass = false
        /// ENG-015: also clean each settled part while recording and keep it for the final request (relay.parts). Off by default.
        public var earlyParts = false, earlyDraft = false
        /// ENG-013: recognition through the ASR prefill function only, so its decode function is never loaded. Off by default.
        public var asrPrefillOnly = false
        /// M2 item 4: let go of the ASR encoder after each take's final transcript. Off by default.
        public var releaseEncoder = false
        /// H4: in Low Power Mode or a serious thermal state, skip the early clean-ups (the final one runs) and hold the
        /// 4B's auto-install. On by default.
        public var saveEnergy = true
        public init() {}
        public init(json: Data?) {
            guard let json, let d = (try? JSONSerialization.jsonObject(with: json)) as? [String: Any] else { return }
            draftTokens = d["draftTokens"] as? Int ?? draftTokens
            tailDraft = d["tailDraft"] as? Int ?? tailDraft
            verifySizes = d["verifySizes"] as? [Int] ?? verifySizes
            fitOutputToKV = d["fitOutputToKV"] as? Bool ?? fitOutputToKV
            earlyEverySeconds = d["earlyEverySeconds"] as? Double ?? earlyEverySeconds
            earlyLaterSeconds = d["earlyLaterSeconds"] as? Double ?? earlyLaterSeconds
            earlyAfterSeconds = d["earlyAfterSeconds"] as? Double ?? earlyAfterSeconds
            earlyPause = (d["earlyPause"] as? [Double]).flatMap { $0.count == 3 ? $0 : nil } ?? earlyPause
            finalFirst = d["finalFirst"] as? Bool ?? finalFirst
            idleReleaseSeconds = d["idleReleaseSeconds"] as? Double ?? idleReleaseSeconds
            adaptiveIdle = (d["adaptiveIdle"] as? [Double]).flatMap { $0.count == 3 ? $0 : nil } ?? adaptiveIdle
            cleanFolder = (d["cleanFolder"] as? String).flatMap { $0.contains("/") || $0.hasPrefix(".") ? nil : $0 } ?? cleanFolder
            cleanDecode = d["cleanDecode"] as? Bool ?? cleanDecode
            earlyGate = (d["earlyGate"] as? [Double]).flatMap { $0.count == 4 ? $0 : nil } ?? earlyGate
            earlyPass = d["earlyPass"] as? Bool ?? earlyPass
            earlyParts = d["earlyParts"] as? Bool ?? earlyParts
            earlyDraft = d["earlyDraft"] as? Bool ?? earlyDraft
            asrPrefillOnly = d["asrPrefillOnly"] as? Bool ?? asrPrefillOnly
            releaseEncoder = d["releaseEncoder"] as? Bool ?? releaseEncoder
            saveEnergy = d["saveEnergy"] as? Bool ?? saveEnergy
        }
        public var rows: [(String, String)] {
            [("draftTokens", "\(draftTokens)"), ("tailDraft", "\(tailDraft)"), ("verifySizes", verifySizes.map(String.init).joined(separator: ",")),
             ("fitOutputToKV", "\(fitOutputToKV)"), ("earlyEverySeconds", "\(earlyEverySeconds)"), ("earlyLaterSeconds", "\(earlyLaterSeconds)"), ("earlyAfterSeconds", "\(earlyAfterSeconds)"), ("earlyPause", earlyPause.map { "\($0)" }.joined(separator: ",")), ("finalFirst", "\(finalFirst)"),
             ("idleReleaseSeconds", "\(idleReleaseSeconds)"), ("adaptiveIdle", adaptiveIdle.map { "\($0)" }.joined(separator: ",")), ("cleanFolder", cleanFolder), ("cleanDecode", "\(cleanDecode)"),
             ("earlyGate", earlyGate.map { "\($0)" }.joined(separator: ",")), ("earlyPass", "\(earlyPass)"), ("earlyParts", "\(earlyParts)"), ("earlyDraft", "\(earlyDraft)"), ("asrPrefillOnly", "\(asrPrefillOnly)"), ("releaseEncoder", "\(releaseEncoder)"), ("saveEnergy", "\(saveEnergy)")]
        }
    }
    /// The switches the loaded models use; nil before the first load.
    nonisolated(unsafe) public private(set) static var effective: Switches?

    /// Whether a load with these choices loads the 4B, or the error that stops it. MEM-04: parts listed in
    /// manifest.json must also match it byte for byte (sha256) before anything loads.
    static func plan(_ folder: URL, asr: String, cleanup: Bool, recognizeOnly: Bool) throws -> Bool {
        guard asrPackages.contains(asr) else { throw LocalEngineError.unavailable("unknown speech model \(asr)") }
        let listed = try manifest(folder)
        let needed = status(folder).filter { $0.0 == asr || (cleanup && !asrPackages.contains($0.0)) }
        let asrBad = needed.contains { $0.0 == asr && $0.1 != "ready" }  // fails anyway: do not spend seconds hashing the 4B
        let bad = needed.compactMap { p, s -> (String, String)? in
            if s != "ready" { return (p, s) }
            return asrBad ? nil : content(folder, part: p, want: entries(listed, p)).map { (p, $0) }
        }
        if bad.isEmpty { return cleanup }
        if recognizeOnly && !bad.contains(where: { $0.0 == asr }) { return false }
        // a half-copied part says so: the fix is to wait for the copy or copy again, not to look for a lost folder
        let plain = ["missing", "incomplete"].compactMap { k -> String? in
            let ps = bad.filter { $0.1 == k }.map(\.0)
            return ps.isEmpty ? nil : k + " " + ps.joined(separator: ", ")
        }
        throw LocalEngineError.unavailable((plain + bad.filter { !["missing", "incomplete"].contains($0.1) }.map { "\($0.0): \($0.1)" })
            .joined(separator: "; "))
    }

    /// MEM-04: Models/manifest.json (models_manifest.py), kept outside the packages so a package cannot vouch for itself:
    /// "<part>/<file>" (or "<part>" for a one-file part) -> [bytes, sha256]. nil when there is none (then only the
    /// shape checks below run, as before). A file that is there but does not read as a manifest throws: ignoring it
    /// would load packages nothing has checked.
    static func manifest(_ folder: URL) throws -> [String: (Int, String)]? {
        guard let d = try? Data(contentsOf: folder.appendingPathComponent("manifest.json")) else { return nil }
        let j = (try? JSONSerialization.jsonObject(with: d)) as? [String: [Any]]
        let m = j?.compactMapValues { v in v.count == 2 ? (v.first as? Int).flatMap { n in (v.last as? String).map { (n, $0) } } : nil }
        guard let m, m.count == j?.count else { throw LocalEngineError.unavailable(manifestDamaged) }
        return m
    }
    static let manifestDamaged = "manifest.json is damaged (cannot be read)"

    /// One part's manifest entries, keyed by the path inside the part ("" for a one-file part).
    static func entries(_ m: [String: (Int, String)]?, _ part: String) -> [String: (Int, String)] {
        var out: [String: (Int, String)] = [:]
        for (k, v) in m ?? [:] where k == part || k.hasPrefix(part + "/") { out[String(k.dropFirst(min(k.count, part.count + 1)))] = v }
        return out
    }

    /// MEM-04: the files of a part against its manifest entries by name and size; nil when they agree. The first
    /// directory of each name is the segment the message names: an extra dec_14-28.mlmodelc next to dec_14-21 and
    /// dec_21-28 is an old segment left in, which the loader would otherwise trip over (or, alone, load).
    static func sizes(_ url: URL, want: [String: (Int, String)]) -> String? {
        let fm = FileManager.default, url = url.resolvingSymlinksInPath()
        var dir: ObjCBool = false, have: [String: Int] = [:]
        guard fm.fileExists(atPath: url.path, isDirectory: &dir) else { return "not in Models (moved, renamed or not copied)" }
        if dir.boolValue {
            let e = fm.enumerator(atPath: url.path)
            while let p = e?.nextObject() as? String {
                guard e?.fileAttributes?[.type] as? FileAttributeType == .typeRegular,
                      !p.split(separator: "/").contains(where: { $0.hasPrefix(".") }) else { continue }
                have[p] = (e?.fileAttributes?[.size] as? Int) ?? 0
            }
        } else {
            have[""] = (try? fm.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0
        }
        func top(_ ps: [String]) -> String { Set(ps.map { String($0.split(separator: "/").first ?? "") }).sorted().joined(separator: ", ") }
        let extra = have.keys.filter { want[$0] == nil }, gone = want.keys.filter { have[$0] == nil }
        if !extra.isEmpty { return "\(top(extra)) not in manifest.json (left from another version?)" }
        if !gone.isEmpty { return "missing \(top(gone))" }
        if let p = want.keys.sorted().first(where: { have[$0] != want[$0]!.0 }) {
            return "\(p.isEmpty ? url.lastPathComponent : p) is \(have[p]!) of \(want[p]!.0) bytes (\(have[p]! < want[p]!.0 ? "cut short" : "another version"))"
        }
        return nil
    }

    /// MEM-04: the sha256 of every listed file; nil when all match. Seconds per GB on a phone, so each file that passes
    /// is stamped in Models/.<part>.verified with its size and modification time (H3: per file, so a check cut short,
    /// or a part only partly replaced, hashes only the files not stamped yet).
    static func content(_ folder: URL, part: String, want: [String: (Int, String)]) -> String? {
        guard !want.isEmpty else { return nil }
        let url = folder.appendingPathComponent(part).resolvingSymlinksInPath()
        var ok = stamped(folder, part)
        for p in want.keys.sorted() {
            let file = p.isEmpty ? url : url.appendingPathComponent(p)
            guard FileManager.default.isReadableFile(atPath: file.path) else { return "cannot read \(p.isEmpty ? part : p)" }
            if !verified(file, p, want[p]!, &ok, folder, part) {
                return "\(p.isEmpty ? part : p) does not match manifest.json (corrupt or another version)"
            }
        }
        return nil
    }

    /// The stamp lines of a part's files that passed: "<path> <sha256> <bytes> <mtime>".
    static func stamped(_ folder: URL, _ part: String) -> Set<String> {
        Set(((try? String(contentsOf: folder.appendingPathComponent(".\(part).verified"), encoding: .utf8)) ?? "").split(separator: "\n").map(String.init))
    }

    /// Whether `file` (path `p` in its part) has the manifest's size and sha256, hashing it only when no stamp line
    /// with its present size and modification time says so already; a pass adds the line.
    static func verified(_ file: URL, _ p: String, _ want: (Int, String), _ ok: inout Set<String>, _ folder: URL, _ part: String) -> Bool {
        let a = try? FileManager.default.attributesOfItem(atPath: file.path)
        guard (a?[.size] as? Int) == want.0 else { return false }
        let line = "\(p) \(want.1) \(want.0) \((a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? -1)"
        if ok.contains(line) { return true }
        guard let h = try? FileHandle(forReadingFrom: file) else { return false }
        defer { try? h.close() }
        var sha = SHA256()
        while let b = try? h.read(upToCount: 8 << 20), !b.isEmpty { sha.update(data: b) }
        guard sha.finalize().map({ String(format: "%02x", $0) }).joined() == want.1 else { return false }
        ok.insert(line)
        try? ok.sorted().joined(separator: "\n").write(to: folder.appendingPathComponent(".\(part).verified"), atomically: true, encoding: .utf8)
        return true
    }

    /// H3: installs a package set waiting in `source` (its manifest.json and the parts, as copied with the Files app or
    /// Finder) into `folder`, one file at a time. A file in `folder` that already matches the manifest stays; a source
    /// file moves in only once its size and sha256 match, so a bad or half-copied file never reaches Models and an
    /// interrupted copy or install resumes from the files already complete. Source files that do not match yet are
    /// left where they are (a copy may still be writing them) and returned. Only `only` parts, when given.
    @discardableResult
    static func prepare(from source: URL, to folder: URL, only: Set<String>? = nil, progress: (Double) -> Void = { _ in }) throws -> [String] {
        guard let want = try manifest(source) else { return [] }
        let fm = FileManager.default, manifestURL = folder.appendingPathComponent("manifest.json")
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let todo = parts.filter { only?.contains($0) ?? true }.map { ($0, entries(want, $0)) }.filter { !$0.1.isEmpty }
        let mine = { (k: String) in todo.contains { k == $0.0 || k.hasPrefix($0.0 + "/") } }
        /// Models' manifest with these parts' entries taken from the source (the other parts' entries stay as they are).
        func installManifest() throws {
            var m = ((try? manifest(folder)) ?? nil)?.filter { !mine($0.key) } ?? [:]
            for (k, v) in want where mine(k) { m[k] = v }
            try JSONSerialization.data(withJSONObject: m.mapValues { [$0.0, $0.1] }, options: .sortedKeys).write(to: manifestURL, options: .atomic)
        }
        // with no manifest yet, the shape check alone could pass a part still moving in; an old one stays until the end
        // so the files in use are not judged by the new list halfway through
        if !fm.fileExists(atPath: manifestURL.path) { try installManifest() }
        let total = max(todo.flatMap(\.1.values).reduce(0) { $0 + $1.0 }, 1)
        var done = 0, left: [String] = []
        for (part, files) in todo {
            var ok = stamped(folder, part)
            for p in files.keys.sorted() {
                let key = p.isEmpty ? part : part + "/" + p, dst = folder.appendingPathComponent(key), src = source.appendingPathComponent(key)
                if !verified(dst, p, files[p]!, &ok, folder, part) {
                    // the stamp line holds for dst too: a move keeps the size and the modification time
                    guard verified(src, p, files[p]!, &ok, folder, part) else { left.append(key); continue }
                    try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if fm.fileExists(atPath: dst.path) { try fm.removeItem(at: dst) }
                    try fm.moveItem(at: src, to: dst)
                }
                done += files[p]!.0
                progress(Double(done) / Double(total))
            }
        }
        guard left.isEmpty else { return left }
        // folders with no file in them (a model's empty weights/) are not in the manifest but part of the package
        for (part, _) in todo {
            let e = fm.enumerator(atPath: source.appendingPathComponent(part).path)
            while let p = e?.nextObject() as? String {
                guard e?.fileAttributes?[.type] as? FileAttributeType == .typeDirectory else { continue }
                try fm.createDirectory(at: folder.appendingPathComponent(part + "/" + p), withIntermediateDirectories: true)
            }
        }
        try installManifest()
        // nothing of the set is left: the import folder goes, so it is not offered again (anything else in it stays)
        let rest = fm.enumerator(at: source, includingPropertiesForKeys: [.isRegularFileKey])?.contains {
            ($0 as? URL).map { $0.lastPathComponent != "manifest.json" && (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true } ?? false
        } ?? false
        if !rest { try? fm.removeItem(at: source) }
        return []
    }

    /// H3: the install in the background, one at a time; its progress (0...1) while it runs, and the source files the
    /// last one could not take.
    final class Preparer: @unchecked Sendable {
        private let lock = NSLock()
        private var running: Double?, held: [String] = []
        var progress: Double? { lock.withLock { running } }
        var left: [String] { lock.withLock { held } }

        /// Starts unless one runs; `done` gets the files still missing or wrong in the source (empty: all installed).
        func start(_ work: @escaping @Sendable (@escaping (Double) -> Void) throws -> [String], done: @escaping @Sendable ([String]) -> Void) {
            guard lock.withLock({ () -> Bool in
                guard running == nil else { return false }
                running = 0
                return true
            }) else { return }
            Thread.detachNewThread { [self] in
                let left: [String]
                do { left = try work { p in self.lock.withLock { self.running = p } } } catch { left = ["\(error)"] }
                lock.withLock { running = nil; held = left }
                done(left)
            }
        }
    }

    /// Registers the local engines with VoxtKit. Nothing loads until the first recording with engine .local; the models
    /// stay loaded for the ASR size and cleanup switch last chosen. With cleanup off the 4B is neither required nor
    /// loaded (D6); turning cleanup on reloads.
    /// H3: `incoming` is where a package set waits to be installed (Documents/Import); when the models the settings need
    /// are not ready and it holds a manifest.json, the next preload (launch, foreground) installs it without a tap.
    /// M3: `gaps` (the app group's UserDefaults) keeps the recent gaps between dictations for adaptiveIdle.
    public static func register(models folder: URL, incoming: URL? = nil, gaps: UserDefaults? = nil) {
        let cache = Cache(), preparer = Preparer()
        cache.gaps = gaps.map(IdleGaps.init)
        LocalEngines.held = { cache.held(folder) }
        LocalEngines.dictationEnded = { cache.dictationEnded() }
        LocalEngines.status = {
            let left = preparer.left  // a set in Import that cannot install yet: still copying, or damaged
            return status(folder) + cache.notice + (left.isEmpty ? [] : [("Import", "incomplete " + left.prefix(3).joined(separator: ", "))])
                + (effective?.rows.map { ("switch \($0.0)", $0.1) } ?? [])
        }
        LocalEngines.preparing = { preparer.progress }
        LocalEngines.prepare = { s in
            LocalEngines.installHeld = nil
            guard let incoming, FileManager.default.fileExists(atPath: incoming.appendingPathComponent("manifest.json").path) else { return false }
            let need = missing(folder, asr: s.localASR, cleanup: s.localCleanup)
            guard !need.isEmpty else { return false }
            // H4: only the 4B waits for the strain to pass; without the ASR nothing works, so its install goes ahead
            let saveEnergy = Switches(json: try? Data(contentsOf: folder.appendingPathComponent("switches.json"))).saveEnergy
            if !need.contains(s.localASR), let strain = LocalEngines.strain(saveEnergy: saveEnergy) {
                if preparer.progress == nil { LocalEngines.installHeld = strain; CoreMLDecoder.trace?("import held: \(strain.rawValue)") }
                return false
            }
            preparer.start({ progress in try prepare(from: incoming, to: folder, only: Set(need), progress: progress) }) { left in
                CoreMLDecoder.trace?(left.isEmpty ? "import installed: \(need)" : "import waits: \(left.prefix(5))")
                guard left.isEmpty else { return }
                Task { @MainActor in LocalEngines.retry(s, busy: LocalEngines.dictating?() ?? false) }
            }
            return need.contains(s.localASR)  // a ready ASR loads now; only the 4B waits for the install
        }
        LocalEngines.forgetFailures = { cache.forgetFailures() }
        LocalEngines.relieveMemory = { cache.shed(.lowMemory) }
        LocalEngines.factory = { s in
            let models: LocalModels
            do { models = try cache.models(folder: folder, asr: s.localASR, cleanup: s.localCleanup) } catch {
                CoreMLDecoder.trace?("load failed: \(error)")  // the raw reason; the user sees what to do (PackageProblem)
                throw error as? LocalEngineError ?? .unavailable("load failed: \(error)")
            }
            var cleanup = LocalCleanupModel(models: models)
            cleanup.keepMeaning = s.localKeepMeaning
            return LocalEngines.Loaded(speech: LocalSpeechEngine(models: models), cleanup: models.clean == nil ? nil : cleanup)
        }
    }

    /// The parts a load needs and does not find: the chosen ASR, plus the 4B and its tokenizer only with cleanup.
    static func missing(_ folder: URL, asr: String, cleanup: Bool) -> [String] {
        status(folder).filter { $0.1 != "ready" && ($0.0 == asr || (cleanup && !asrPackages.contains($0.0))) }.map(\.0)
    }

    /// Each part: "ready" when it is complete, "incomplete" when some of it is there, "missing" otherwise.
    /// MEM-04: a part listed in manifest.json reads its first difference from it instead (no hashing here: the
    /// settings page asks every second).
    public static func status(_ folder: URL) -> [(String, String)] {
        let listed: [String: (Int, String)]?
        do { listed = try manifest(folder) } catch { return parts.map { ($0, manifestDamaged) } }
        return parts.map { p in
            let want = entries(listed, p)
            return (p, want.isEmpty ? check(folder.appendingPathComponent(p)) : sizes(folder.appendingPathComponent(p), want: want) ?? check(folder.appendingPathComponent(p)))
        }
    }

    /// A Core ML folder is complete when every compiled model in it has its spec, program and weights, and the files a
    /// package needs are there: ASR enc + a decoder + prompt.json, vocab.bin, mel_filters.f32; the 4B six decoder
    /// chunks and embed.f16. A file part (the tokenizer) must not be empty. Checksums stay with the package tool.
    static func check(_ url: URL) -> String {
        let fm = FileManager.default
        var dir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &dir) else { return "missing" }
        guard dir.boolValue else { return ((try? fm.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0) > 0 ? "ready" : "incomplete" }
        let names = (try? fm.contentsOfDirectory(atPath: url.path)) ?? []
        let models = names.filter { $0.hasSuffix(".mlmodelc") }
        let whole = models.allSatisfy { m in ["coremldata.bin", "model.mil", "weights"].allSatisfy { fm.fileExists(atPath: url.appendingPathComponent(m).appendingPathComponent($0).path) } }
        let decs = models.filter { $0.hasPrefix("dec_") }.count
        let needs = url.lastPathComponent.hasPrefix("qasr")
            ? ["enc.mlmodelc", "prompt.json", "vocab.bin", "mel_filters.f32"].allSatisfy(names.contains) && decs >= 1
            : names.contains("embed.f16") && decs == 6
        return whole && needs ? "ready" : "incomplete"
    }

    /// M3: the bytes of a file, or of every file under a folder; 0 when there is none.
    static func diskBytes(_ url: URL) -> Int {
        let fm = FileManager.default, url = url.resolvingSymlinksInPath()
        var dir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &dir) else { return 0 }
        guard dir.boolValue else { return (try? fm.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0 }
        var n = 0
        let e = fm.enumerator(atPath: url.path)
        while e?.nextObject() != nil {
            if e?.fileAttributes?[.type] as? FileAttributeType == .typeRegular { n += (e?.fileAttributes?[.size] as? Int) ?? 0 }
        }
        return n
    }

    /// Changes when a part arrives, goes or is replaced: names, sizes and modification times of the parts' top entries.
    static func fingerprint(_ folder: URL) -> String {
        let fm = FileManager.default
        return parts.map { p -> String in
            let u = folder.appendingPathComponent(p)
            let entries = ((try? fm.contentsOfDirectory(atPath: u.path)) ?? []).sorted().map { u.appendingPathComponent($0) } + [u]
            return p + ":" + entries.map { e in
                let a = try? fm.attributesOfItem(atPath: e.path)
                return "\((a?[.size] as? Int) ?? -1)@\((a?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? -1)"
            }.joined(separator: ",")
        }.joined(separator: ";")
    }

    final class Cache: @unchecked Sendable {
        private let lock = NSLock()
        private var loaded: (asr: String, cleanup: Bool, switches: Switches, print: String, models: LocalModels, with4B: Bool)?
        /// H2: a changed package that failed its check while the models in memory kept working: its fingerprint (so the
        /// same files are not checked again on every recording) and why.
        private var rejected: (print: String, why: String)?
        /// The settings row for a rejected package: the models in use stay, and why the new files were not taken.
        var notice: [(String, String)] { lock.withLock { rejected.map { [("in use", "previous models; the changed package failed: \($0.why)")] } ?? [] } }

        /// MEM-01: drops the loaded models (a 4B still loading is not attached); the next recording loads them again.
        func release(_ phase: LocalEngines.CleanupPhase = .released) {
            lock.withLock { loaded = nil; dropped = false; rejected = nil; generation += 1 }
            LocalInstall.state = .idle
            LocalEngines.released(phase)
            LocalEngines.noteMemory("release_all", ["phase": "\(phase)"])
        }

        /// MEM-01 idle and M2 memory pressure: lets go of the 4B first (attached or still loading; recognition stays),
        /// and only with no 4B of every model. The detach waits for the model call in flight.
        /// Memory pressure also holds the 4B back for the cleanup backoff (15 s, doubling on each warning), so the next
        /// recordings stay recognition only instead of loading it straight back into the same pressure.
        func shed(_ phase: LocalEngines.CleanupPhase) {
            let (models, all) = lock.withLock { () -> (LocalModels?, Bool) in
                guard let l = loaded else { return (nil, false) }
                guard l.with4B, !dropped else { return (nil, true) }
                dropped = true
                generation += 1
                if phase == .lowMemory { cleanupFailure = (now(), max(cleanupFailure?.count ?? 0, 1) + 1) }
                LocalInstall.state = .ready(cleanup: false)
                LocalEngines.report(phase)  // installed, only unloaded: not "missing"
                return (l.models, false)
            }
            CoreMLDecoder.trace?("let go of \(models != nil ? "the 4B" : all ? "every model" : "nothing"): \(phase)")
            if let models { models.detach(); LocalEngines.noteMemory("release_4b", ["phase": "\(phase)"]) } else if all { release(phase) }
        }

        /// Item 3: the last failed load (its choice, files and switches) and the failures in a row, and the same for the 4B
        /// loaded after recognition. A request inside the wait gets the error at once, so a bad package is not loaded (or
        /// hashed) again on every dictation and foreground; new files or Try again (forgetFailures) skip the wait.
        private var failure: (key: String, error: Error, at: Date, count: Int)?
        private var cleanupFailure: (at: Date, count: Int)?
        var now: @Sendable () -> Date = { Date() }
        /// Seconds to wait after `failures` failures in a row: the next request retries once at once, then 15 s doubling
        /// to 10 min. Retries come only from requests, never a timer, so nothing loops.
        static func backoff(_ failures: Int) -> TimeInterval { failures <= 1 ? 0 : min(15 * pow(2, Double(failures - 2)), 600) }
        private func waiting(_ at: Date, _ count: Int) -> Bool { now() < at + Cache.backoff(count) }
        func forgetFailures() { lock.withLock { failure = nil; cleanupFailure = nil } }

        private var uses = 0
        private var dropped = false  // MEM-01: the 4B was let go for idleness (APP-02: or failed to load); the next request loads it again
        /// M2 item 3: bumped when a 4B load starts, when the 4B is let go and when every model is. A 4B load that ends
        /// under an older generation neither attaches nor reports, so a late callback cannot overwrite a newer state.
        private var generation = 0

        /// MEM-01: every load request restarts the idle clock. When it runs out with no request since, the clean-up
        /// model goes first (recognition stays); after one more idle period everything is released.
        private func armIdle(_ seconds: Double, after delay: Double? = nil) {
            guard seconds > 0 else { return }
            let use = lock.withLock { uses += 1; return uses }
            DispatchQueue.global().asyncAfter(deadline: .now() + (delay ?? seconds)) { [weak self] in
                guard let self, let models = self.lock.withLock({ self.uses == use ? self.loaded?.models : nil }) else { return }
                // MEM-01: a recording longer than the idle time is still in use; wait out the rest after its last use
                if let wait = Cache.idleWait(idle: models.idleSeconds, after: seconds) { self.armIdle(seconds, after: wait); return }
                self.shed(.released)
                self.armIdle(seconds)  // after the 4B, the rest; with everything gone the timer finds nothing
            }
        }

        /// MEM-01: nil when the models have been idle `after` seconds (release now), else how long to wait still.
        static func idleWait(idle: TimeInterval, after seconds: Double) -> Double? { idle >= seconds ? nil : seconds - idle }

        func models(folder: URL, asr: String, cleanup: Bool) throws -> LocalModels {
            let before = lock.withLock { loaded?.models }
            let models = try load(folder: folder, asr: asr, cleanup: cleanup)
            if before !== models { LocalEngines.noteMemory("load_asr") }
            armIdle(lock.withLock { loaded?.switches }.map(idleSeconds) ?? 0)
            return models
        }

        /// M3: the recent gaps between dictations; nil (tests, no app group) keeps none.
        var gaps: IdleGaps?
        func dictationEnded() { gaps?.record(now()) }

        /// MEM-01's idle time, or with adaptiveIdle on, the one the recent gaps call for.
        func idleSeconds(_ s: Switches) -> Double {
            guard s.idleReleaseSeconds > 0, s.adaptiveIdle.count == 3, let gaps else { return s.idleReleaseSeconds }
            let history = gaps.gaps
            let t = IdleGaps.seconds(base: s.idleReleaseSeconds, gaps: history, floor: s.adaptiveIdle[0], cap: s.adaptiveIdle[1], margin: s.adaptiveIdle[2])
            CoreMLDecoder.trace?("idle release after \(Int(t)) s (adaptive, \(history.count) gaps)")
            return t
        }

        /// M3, for the memory lines: the models held (the ASR, "+4b" once attached) and the bytes on disk of each
        /// part loaded or loading.
        func held(_ folder: URL) -> [String: Any] {
            guard let l = lock.withLock({ loaded }) else { return ["models": ""] }
            var f: [String: Any] = ["models": l.asr + (l.models.clean != nil ? "+4b" : ""),
                                    "asr_disk": LocalInstall.diskBytes(folder.appendingPathComponent(l.asr))]
            if l.with4B {
                f["clean_disk"] = LocalInstall.diskBytes(folder.appendingPathComponent(l.switches.cleanFolder))
                    + LocalInstall.diskBytes(folder.appendingPathComponent("q4b.gguf"))
            }
            return f
        }

        /// APP-02: the 4B on its own thread, attached only if `models` are still the ones in use.
        /// Call with `lock` held.
        private func cleanupLater(_ models: LocalModels, folder: URL, switches: Switches) {
            generation += 1
            let mine = generation
            Thread.detachNewThread { [self] in
                do {
                    let c = try LocalModels.cleanup(folder.appendingPathComponent(switches.cleanFolder), vocab: folder.appendingPathComponent("q4b.gguf").path,
                                                    draftTokens: switches.draftTokens, tailDraft: switches.tailDraft, cleanDecode: switches.cleanDecode,
                                                    verifySizes: switches.verifySizes, fitOutputToKV: switches.fitOutputToKV)
                    let current = { self.generation == mine && self.loaded?.models === models }
                    guard lock.withLock({ cleanupFailure = nil; return current() }) else {
                        CoreMLDecoder.trace?("4B load dropped: ended after a newer state"); return
                    }
                    models.attach(c)
                    // the 4B may have been let go between the check and the attach: report only if still current
                    guard lock.withLock({ () -> Bool in
                        guard current() else { return false }
                        LocalInstall.state = .ready(cleanup: true)
                        LocalEngines.report(.ready)
                        return true
                    }) else { models.detach(); CoreMLDecoder.trace?("4B load dropped: ended after a newer state"); return }
                    LocalEngines.noteMemory("load_4b")
                } catch {
                    let current = lock.withLock { () -> Bool in
                        cleanupFailure = (now(), (cleanupFailure?.count ?? 0) + 1)
                        guard generation == mine else { return false }
                        if loaded?.models === models { dropped = true }  // APP-02: the next recording tries the 4B again
                        LocalEngines.report(.failed("\(error)"))
                        return true
                    }
                    CoreMLDecoder.trace?("4B load failed: \(error)" + (current ? "" : " (after a newer state: not reported)"))
                }
            }
        }

        private func load(folder: URL, asr: String, cleanup: Bool) throws -> LocalModels {
            try lock.withLock {
                let switches = Switches(json: try? Data(contentsOf: folder.appendingPathComponent("switches.json")))
                let print = LocalInstall.fingerprint(folder)  // a 4B that arrived since, or a replaced package, reloads
                let same = loaded.map { $0.asr == asr && $0.cleanup == cleanup && $0.switches == switches } ?? false
                if loaded?.print == print { rejected = nil }  // the files in use are back
                if let loaded, same, loaded.print == print || rejected?.print == print {
                    if let rejected, dropped {  // the files on disk failed their check: do not load the 4B from them
                        LocalEngines.report(.failed(rejected.why))
                    } else if dropped, let f = cleanupFailure, waiting(f.at, f.count) {  // item 3: failed lately; recognition only
                        CoreMLDecoder.trace?("4B retry waits: failed \(f.count)x")
                    } else if dropped {  // the 4B went for idleness or failed: bring it back after recognition, as on a first load
                        dropped = false
                        LocalEngines.report(.preparing)
                        cleanupLater(loaded.models, folder: folder, switches: switches)
                    }
                    return loaded.models
                }
                let key = "\(asr) \(cleanup) \(print) \(switches.rows.map(\.1))"
                if let f = failure, f.key == key, waiting(f.at, f.count) {
                    CoreMLDecoder.trace?("load skipped: failed \(f.count)x with these files")
                    throw f.error
                }
                LocalInstall.state = .preparing
                do {
                    let with4B: Bool
                    do {
                        // H2: a version swap must not take away a 4B in use, so the same choice may not drop to recognition only
                        with4B = try LocalInstall.plan(folder, asr: asr, cleanup: cleanup,
                                                       recognizeOnly: LocalInstall.recognizeWhenCleanupMissing && !(same && loaded?.with4B == true))
                    } catch where same {  // H2: a bad or half-copied swap keeps the models in memory and says why
                        rejected = (print, "\(error)")
                        CoreMLDecoder.trace?("package rejected, keeping the models in use: \(error)")
                        LocalInstall.state = .ready(cleanup: loaded!.models.clean != nil)
                        if dropped { LocalEngines.report(.failed("\(error)")) }
                        return loaded!.models
                    }
                    rejected = nil
                    loaded = nil  // free the old models before loading the new ones
                    // APP-02: recognition first; the 4B (minutes on a first launch) loads after it, off this lock, and
                    // recordings until then are recognised only. The same choice then gets the same models back.
                    let models = try LocalModels(asr: folder.appendingPathComponent(asr), clean: nil,
                                                 vocab: folder.appendingPathComponent("q4b.gguf").path, asrPrefillOnly: switches.asrPrefillOnly)
                    models.earlyEverySeconds = switches.earlyEverySeconds
                    models.earlyLaterSeconds = switches.earlyLaterSeconds; models.earlyAfterSeconds = switches.earlyAfterSeconds
                    models.finalFirst = switches.finalFirst
                    models.releaseEncoder = switches.releaseEncoder
                    models.saveEnergy = switches.saveEnergy
                    models.earlyGate = LocalModels.gate(switches.earlyGate)
                    models.earlyPause = LocalModels.pause(switches.earlyPause)
                    models.relay.earlyPass = switches.earlyPass
                    models.relay.parts = switches.earlyParts
                    models.relay.draft = switches.earlyDraft  // MEAS-05: the experiments draft the final clean from the early one
                    models.earlyParts = { await LocalEngines.earlyParts?($0) }
                    // one part: the early pass covers it; more: only the last, with the settled ones cleaned apart (earlyParts)
                    models.earlyMessages = { [parts = switches.earlyParts] text in
                        await LocalEngines.earlyParts?(text).flatMap { $0.count == 1 || parts ? $0.last : nil }
                    }
                    loaded = (asr, cleanup, switches, print, models, with4B)
                    LocalInstall.effective = switches
                    // MEAS-01: a phone run's trace says which switches were in effect, so a missing key cannot pass unseen
                    CoreMLDecoder.trace?("switches " + switches.rows.map { "\($0.0)=\($0.1)" }.joined(separator: " "))
                    failure = nil
                    LocalInstall.state = .ready(cleanup: false)
                    LocalEngines.report(with4B ? .preparing : .none)
                    if with4B { cleanupLater(models, folder: folder, switches: switches) }
                    return models
                } catch {
                    LocalInstall.state = .failed("\(error)")
                    failure = (key, error, now(), failure?.key == key ? failure!.count + 1 : 1)
                    throw error
                }
            }
        }
    }
}
