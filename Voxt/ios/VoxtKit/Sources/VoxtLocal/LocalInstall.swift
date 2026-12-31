import CryptoKit
import Foundation
import VoxtBridge
import VoxtKit

/// The app's local models, from one folder: the Qwen3-ASR 0.6B package (qasr06am), the Core ML 4B (coreml-4b-am)
/// and its tokenizer (q4b.gguf), and the Core AI 0.8B (coreai-08b). Functions that take a clean-up choice look at the
/// recognition and that one model.
public enum LocalInstall {
    static let asr = "qasr06am"
    /// The Core ML 4B's package folder.
    static let cleanFolder = LocalCleanupChoice.qwen3_4B.folder
    /// The 4B's parts: its Core ML folder and its tokenizer.
    static let cleanParts = LocalCleanupChoice.qwen3_4B.parts
    static let parts = parts(.qwen3_4B)
    /// The 1.7B's files are its own engine's (Qwen3ASRANEModelStore).
    static func parts(_ c: LocalCleanupChoice, _ r: LocalRecognitionChoice = .qwen3_06B) -> [String] { (r == .qwen3_06B ? [asr] : []) + c.parts }

    /// Why `wanted` parts cannot load, nil when they can. MEM-04: parts listed in manifest.json must also match it
    /// byte for byte (sha256) before anything loads.
    static func problem(_ folder: URL, _ wanted: [String], _ c: LocalCleanupChoice = .qwen3_4B, _ r: LocalRecognitionChoice = .qwen3_06B) -> String? {
        let listed: [String: (Int, String)]?
        do { listed = try manifest(folder) } catch { return manifestDamaged }
        let bad = status(folder, c, r).filter { wanted.contains($0.0) }.compactMap { p, s -> (String, String)? in
            if s != "ready" { return (p, s) }
            return content(folder, part: p, want: entries(listed, p)).map { (p, $0) }
        }
        guard !bad.isEmpty else {
            guard wanted.contains(c.folder) else { return nil }
            let present = parts(c, r).filter {
                FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path)
            }
            return Set(present.map { release(folder, $0) }).count > 1 ? mixedRelease : nil
        }
        // a half-copied part says so: the fix is to wait for the copy or copy again, not to look for a lost folder
        let plain = ["missing", "incomplete"].compactMap { k -> String? in
            let ps = bad.filter { $0.1 == k }.map(\.0)
            return ps.isEmpty ? nil : k + " " + ps.joined(separator: ", ")
        }
        return (plain + bad.filter { !["missing", "incomplete"].contains($0.1) }.map { "\($0.0): \($0.1)" }).joined(separator: "; ")
    }

    /// MEM-04: Models/manifest.json (models_manifest.py), kept outside the packages so a package cannot vouch for itself:
    /// "<part>/<file>" (or "<part>" for a one-file part) -> [bytes, sha256]. nil only when there is no such file (then
    /// only the shape checks below run, as before). Anything else that does not read as a manifest (a folder by that
    /// name, an unreadable file, bad JSON) throws: ignoring it would load packages nothing has checked.
    static func manifest(_ folder: URL) throws -> [String: (Int, String)]? {
        let d: Data
        do { d = try Data(contentsOf: folder.appendingPathComponent("manifest.json")) }
        catch CocoaError.fileReadNoSuchFile { return nil }
        catch { throw LocalEngineError.unavailable(manifestDamaged) }
        let j = (try? JSONSerialization.jsonObject(with: d)) as? [String: [Any]]
        let m = j?.compactMapValues { v in v.count == 2 ? (v.first as? Int).flatMap { n in (v.last as? String).map { (n, $0) } } : nil }
        guard let m, m.count == j?.count else { throw LocalEngineError.unavailable(manifestDamaged) }
        return m
    }
    static let manifestDamaged = "manifest.json is damaged (cannot be read)"
    static let mixedRelease = "qasr06am, coreml-4b-am and q4b.gguf are not one set (another version of one of them)"

    /// The release a part was installed from (Models/.<part>.release, written by `prepare`): a download's catalog
    /// version or an import's manifest digest. "" for parts installed before releases were recorded: those match only
    /// each other, so an old set keeps working and anything installed beside it must bring its own ASR.
    static func release(_ folder: URL, _ part: String) -> String {
        (try? String(contentsOf: folder.appendingPathComponent(".\(part).release"), encoding: .utf8)) ?? ""
    }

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
        // each chunk is autoreleased: without a pool per read, a file stays in memory until the install thread ends
        while let b = autoreleasepool(invoking: { try? h.read(upToCount: 8 << 20) }), !b.isEmpty { sha.update(data: b) }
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
    /// `keepSource`: the folder is the downloader's, which may be moving the next part in; it stays.
    /// `release`: recorded for each installed part once all are in (see `release(_:_:)`); a part whose files start to
    /// change before that is marked as its own, so it matches no other part meanwhile.
    @discardableResult
    static func prepare(from source: URL, to folder: URL, only: Set<String>? = nil, keepSource: Bool = false,
                        release: String? = nil, progress: (Double) -> Void = { _ in }) throws -> [String] {
        guard let want = try manifest(source) else { return [] }
        let fm = FileManager.default, manifestURL = folder.appendingPathComponent("manifest.json")
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let todo = ([asr] + LocalCleanupChoice.allCases.flatMap(\.parts)).filter { only?.contains($0) ?? true }.map { ($0, entries(want, $0)) }.filter { !$0.1.isEmpty }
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
        func record(_ part: String, _ r: String) throws {
            try r.write(to: folder.appendingPathComponent(".\(part).release"), atomically: true, encoding: .utf8)
        }
        for (part, files) in todo {
            if !fm.fileExists(atPath: folder.appendingPathComponent(part).path) {  // deleted since, or never here
                if part == asr { ModelLoad.forget(LocalRecognitionChoice.qwen3_06B) }
                LocalCleanupChoice.allCases.filter { $0.parts.contains(part) }.forEach { ModelLoad.forget($0) }
            }
            var ok = stamped(folder, part), marked = false
            for p in files.keys.sorted() {
                let key = p.isEmpty ? part : part + "/" + p, dst = folder.appendingPathComponent(key), src = source.appendingPathComponent(key)
                if !verified(dst, p, files[p]!, &ok, folder, part) {
                    // the stamp line holds for dst too: a move keeps the size and the modification time
                    guard verified(src, p, files[p]!, &ok, folder, part) else { left.append(key); continue }
                    try fm.createDirectory(at: dst.deletingLastPathComponent(), withIntermediateDirectories: true)
                    if release != nil, !marked { try record(part, "installing \(part)"); marked = true }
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
        // what the new version no longer has goes (dec_0-6.mlmodelc once the 4B is Core AI): left in, `sizes` refuses the part
        for (part, files) in todo where files[""] == nil {
            let dir = folder.appendingPathComponent(part), tops = Set(files.keys.map { String($0.split(separator: "/")[0]) })
            for p in try fm.contentsOfDirectory(atPath: dir.path) where !p.hasPrefix(".") && !tops.contains(p) { try fm.removeItem(at: dir.appendingPathComponent(p)) }
            let e = fm.enumerator(atPath: dir.path)
            while let p = e?.nextObject() as? String {
                guard e?.fileAttributes?[.type] as? FileAttributeType == .typeRegular, files[p] == nil, !p.split(separator: "/").contains(where: { $0.hasPrefix(".") }) else { continue }
                try fm.removeItem(at: dir.appendingPathComponent(p))
            }
        }
        if let release { for (part, _) in todo { try record(part, release) } }
        try installManifest()
        if keepSource { return [] }
        // nothing of the set is left: the import folder goes, so it is not offered again (anything else in it stays)
        let rest = fm.enumerator(at: source, includingPropertiesForKeys: [.isRegularFileKey])?.contains {
            ($0 as? URL).map { $0.lastPathComponent != "manifest.json" && (try? $0.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true } ?? false
        } ?? false
        if !rest { try? fm.removeItem(at: source) }
        return []
    }

    /// H3: the install in the background, one at a time; its progress (0...1) while it runs.
    final class Preparer: @unchecked Sendable {
        private let lock = NSLock()
        private var running: Double?
        var progress: Double? { lock.withLock { running } }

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
                lock.withLock { running = nil }
                done(left)
            }
        }
    }

    /// Core ML's compiled-model cache. It keys each entry on a model's absolute path and the inode of its weights and
    /// never evicts one, so a moved app container or a reinstalled pack leaves a full stale copy behind (7.68 GB in 512
    /// entries on a test phone). nil without a bundle id.
    public static var compileCache: URL? {
        Bundle.main.bundleIdentifier.map {
            FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
                .appendingPathComponent($0).appendingPathComponent("com.apple.e5rt.e5bundlecache", isDirectory: true)
        }
    }

    /// At launch, before anything loads: deletes `cache` when the Models folder's path or the OS build differs from the
    /// last launch's, as no entry in it can match again. The same path and build keep it, so a launch compiles nothing
    /// again. No recorded launch only records them: entries of another path are misses already, and a delete would make
    /// the same path compile again (~1.3 GB of system data outside the app on each cold compile).
    static let pathKey = "compileCache.modelsPath", buildKey = "compileCache.osBuild"

    /// The OS build id (kern.osversion, "25C56"); operatingSystemVersionString is localized, so a language change would
    /// read as an OS update.
    public static func osBuild() -> String {
        var size = 0
        guard sysctlbyname("kern.osversion", nil, &size, nil, 0) == 0, size > 0 else { return "unknown" }
        var id = [CChar](repeating: 0, count: size)
        guard sysctlbyname("kern.osversion", &id, &size, nil, 0) == 0 else { return "unknown" }
        return String(cString: id)
    }

    public static func checkCompileCache(models: URL, cache: URL? = compileCache, defaults: UserDefaults = .standard,
                                         osBuild: String = osBuild(),
                                         events: EventStream? = DictationChannel.shared()?.events("app")) {
        let lastPath = defaults.string(forKey: pathKey), lastBuild = defaults.string(forKey: buildKey)
        // listed before this launch's own clear moves a cache in
        let killed = cache.flatMap { try? FileManager.default.contentsOfDirectory(at: aside($0), includingPropertiesForKeys: nil) } ?? []
        if let cache, let lastPath, lastPath != models.path || lastBuild != osBuild {
            clearCompileCache(cache, why: lastPath.isEmpty ? "pack_installed" : lastPath != models.path ? "models_moved" : "os_updated", events: events)
        }
        defaults.set(models.path, forKey: pathKey)
        defaults.set(osBuild, forKey: buildKey)
        if let cache { clearLeftovers(cache, killed: killed, events: events) }
    }

    /// Deletes what compiles left half-written in `cache` (`*.tmp.<pid>_<n>.bundle`) when the app was killed or storage
    /// ran out: nothing reads or deletes them (477 MB from three on a test phone). In the background, sparing this
    /// process's own, as a load may start compiling meanwhile. `killed`: caches an earlier process moved aside and was
    /// ended before it deleted.
    private static func clearLeftovers(_ cache: URL, killed: [URL], events: EventStream?) {
        let own = ".tmp.\(ProcessInfo.processInfo.processIdentifier)_"
        DispatchQueue.global(qos: .utility).async {
            let fm = FileManager.default
            var leftovers = killed
            let walk = fm.enumerator(at: cache, includingPropertiesForKeys: nil)
            while let item = walk?.nextObject() as? URL {
                guard item.lastPathComponent.contains(".tmp.") else { continue }
                walk?.skipDescendants()
                if !item.lastPathComponent.contains(own) { leftovers.append(item) }
            }
            guard !leftovers.isEmpty else { return }
            var bytes = 0
            for item in leftovers {
                bytes += allocatedSize(item)
                try? fm.removeItem(at: item)
            }
            CoreMLDecoder.trace?("compile cache cleared (tmp_leftovers): \(bytes >> 20) MB")
            events?.append("compile_cache_cleared", id: 0, ["why": "tmp_leftovers", "freed_mb": bytes >> 20])
        }
    }

    /// The bytes `item` and everything under it take on disk.
    static func allocatedSize(_ item: URL) -> Int {
        let files = [item] + (FileManager.default.enumerator(at: item, includingPropertiesForKeys: [.totalFileAllocatedSizeKey])?.compactMap { $0 as? URL } ?? [])
        return files.reduce(0) { $0 + ((try? $1.resourceValues(forKeys: [.totalFileAllocatedSizeKey]).totalFileAllocatedSize ?? 0) ?? 0) }
    }

    /// After an install: deletes `compileCache` when no model is loaded or loading, else blanks the launch check's
    /// Models path, so the next launch deletes it (`pack_installed`); a model in use may hold entries of the old files.
    static func clearAfterInstall(_ compileCache: URL, cache: Cache, defaults: UserDefaults = .standard,
                                  events: EventStream? = DictationChannel.shared()?.events("app")) {
        if cache.whenIdle({ clearCompileCache(compileCache, why: "pack_installed", events: events) }) { return }
        defaults.set("", forKey: pathKey)
        CoreMLDecoder.trace?("compile cache kept: a model is in use, the next launch clears it")
        events?.append("compile_cache_kept", id: 0, ["why": "pack_installed"])
    }

    /// Where `cache` waits to be deleted.
    private static func aside(_ cache: URL) -> URL {
        cache.deletingLastPathComponent().appendingPathComponent(cache.lastPathComponent + ".deleting", isDirectory: true)
    }

    /// Deletes Core ML's compile cache and logs how much it held; nothing when there is none. It moves the cache aside
    /// at once and deletes it on a background queue, as it can hold gigabytes and a launch runs this on the main thread.
    /// If the app is ended first, the next launch deletes the rest (`clearLeftovers`).
    static func clearCompileCache(_ cache: URL, why: String, events: EventStream? = DictationChannel.shared()?.events("app")) {
        let fm = FileManager.default
        guard fm.fileExists(atPath: cache.path) else { return }
        let aside = aside(cache), moved = aside.appendingPathComponent(UUID().uuidString)
        do {
            try fm.createDirectory(at: aside, withIntermediateDirectories: true)
            try fm.moveItem(at: cache, to: moved)
        } catch {
            CoreMLDecoder.trace?("compile cache not cleared: \(error)")
            return
        }
        DispatchQueue.global(qos: .utility).async {
            let bytes = allocatedSize(moved)
            try? fm.removeItem(at: moved)
            guard !fm.fileExists(atPath: moved.path) else {
                CoreMLDecoder.trace?("compile cache not cleared: \(moved.path) remains")
                return
            }
            CoreMLDecoder.trace?("compile cache cleared (\(why)): \(bytes >> 20) MB")
            events?.append("compile_cache_cleared", id: 0, ["why": why, "freed_mb": bytes >> 20])
        }
    }

    /// Registers the local engines with VoxtKit and says what the files allow before anything loads. Nothing loads
    /// until a preload or the first recording with engine .local. The 4B loads after recognition when cleanup is
    /// chosen or the settings page asks for it (`LocalEngines.retry`); choosing recognition only does not unload it.
    /// H3: `incoming` is where a package set waits to be installed (Documents/Import); when a part is not ready and it
    /// holds a manifest.json, the next preload (launch, foreground) installs it without a tap.
    /// P0 LOAD: `downloaded` is the in-app download's ready folder (ModelDownloader.readyFolder). A part installs from it
    /// once its manifest.json lists the part: the ASR first, so dictation works before the 4B arrives; the 4B and its
    /// tokenizer together. Each part records its release (the folder's name, ModelDownloader's catalog version; an
    /// import's manifest digest): a downloaded part replaces one of another release, but an installed ASR and 4B of
    /// one release are replaced only all at once, and `problem` keeps a 4B from loading beside an ASR or
    /// tokenizer of another release.
    /// `refused`: why the installed 4B must not load on this launch (ModelDownloader.refusedCleanup), nil when it may.
    /// `compileCache` is deleted after an install that replaced a part (`clearAfterInstall`): the moved-in files have new
    /// inodes, so the entries of the files they replaced can never match again. A part added leaves none behind.
    public static func register(models folder: URL, incoming: URL? = nil, downloaded: URL? = nil, compileCache: URL? = nil,
                                refused: @escaping @Sendable () -> LocalReadiness.Model? = { nil }) {
        let preparer = Preparer(), cache = Cache(installing: { preparer.progress != nil }, refused: refused), disk = status(folder)
        LocalEngines.update {
            $0.asr = onDisk(disk, [asr])
            $0.cleanup = refused() ?? onDisk(disk, cleanParts)
            if $0.cleanup == .released(.idle), let why = killedLoads(folder) { $0.cleanup = .failed(why, retryAt: nil) }
        }
        @Sendable func startInstall(c: LocalCleanupChoice, r: LocalRecognitionChoice, onComplete: @escaping @Sendable ([String]) -> Void) -> (started: Bool, asrNeeded: Bool) {
            let parts = parts(c, r), cleanParts = c.parts
            let notReady = missing(folder, c, r), source: URL, need: [String], from: String
            /// Whether `source` brings part `p`: its manifest lists it and the part is there (an installed part's files have moved out).
            func brings(_ source: URL, _ m: [String: (Int, String)]?, _ p: String) -> Bool {
                !entries(m, p).isEmpty && FileManager.default.fileExists(atPath: source.appendingPathComponent(p).path)
            }
            if !notReady.isEmpty, let incoming, let data = try? Data(contentsOf: incoming.appendingPathComponent("manifest.json")) {
                // a part it brings replaces (or, the same files, re-records) one installed from elsewhere
                from = "import " + SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
                let listed = (try? manifest(incoming)) ?? nil
                (source, need) = (incoming, parts.filter { notReady.contains($0) || (brings(incoming, listed, $0) && release(folder, $0) != from) })
            } else if let downloaded, let listed = (try? manifest(downloaded)) ?? nil {
                from = downloaded.lastPathComponent
                let stale = parts.filter { notReady.contains($0) || release(folder, $0) != from }
                let ready = stale.filter { p in (cleanParts.contains(p) ? cleanParts.filter(stale.contains) : [p]).allSatisfy { brings(downloaded, listed, $0) } }
                // a working set of one release is replaced whole or not at all (its ASR waits for the new 4B)
                let whole = ready == parts || !notReady.isEmpty || Set(parts.map { release(folder, $0) }).count > 1
                (source, need) = (downloaded, whole ? ready : [])
            } else { return (false, false) }
            guard !need.isEmpty else { return (false, false) }
            let asrNeeded = need.contains(asr), cleanupNeeded = need.contains(where: cleanParts.contains)
            let replaces = need.contains { FileManager.default.fileExists(atPath: folder.appendingPathComponent($0).path) }
            preparer.start({ progress in
                // installing from the start: hashing the first file takes seconds, and the card reads notInstalled as stalled
                LocalEngines.update {
                    if asrNeeded { $0.asr = .installing(nil); $0.loadedASR = r }
                    if cleanupNeeded { $0.cleanup = .installing(nil); $0.loadedCleanup = c }
                }
                return try prepare(from: source, to: folder, only: Set(need), keepSource: source == downloaded, release: from) { done in
                    progress(done)
                    LocalEngines.update {
                        if asrNeeded { $0.asr = .installing(done); $0.loadedASR = r }
                        if cleanupNeeded { $0.cleanup = .installing(done); $0.loadedCleanup = c }
                    }
                }
            }) { left in
                CoreMLDecoder.trace?(left.isEmpty ? "import installed: \(need)" : "import waits: \(left.prefix(5))")
                if left.isEmpty, cleanupNeeded { try? FileManager.default.removeItem(at: loadMark(folder, c)) }  // it counted the replaced 4B's loads
                if left.isEmpty, replaces, let compileCache { clearAfterInstall(compileCache, cache: cache) }
                // a source file still copying or damaged stays in Import: the part it belongs to says so
                func after(_ ps: [String]) -> LocalReadiness.Model {
                    let mine = left.filter { l in ps.contains { l == $0 || l.hasPrefix($0 + "/") } || !parts.contains { l.hasPrefix($0) } }
                    return mine.isEmpty ? onDisk(status(folder, c, r), ps) : .damaged("incomplete " + mine.prefix(3).joined(separator: ", "))
                }
                LocalEngines.update {
                    if asrNeeded {
                        $0.asr = after([asr])
                        if !left.isEmpty { $0.loadedASR = r }
                    }
                    if cleanupNeeded {
                        $0.cleanup = after(cleanParts)
                        if $0.cleanup == .released(.idle), c == .qwen3_4B, let why = refused() { $0.cleanup = why }
                        if !left.isEmpty { $0.loadedCleanup = c }
                    }
                }
                onComplete(left)
            }
            return (true, asrNeeded)
        }
        LocalEngines.prepare = { s in
            startInstall(c: s.localCleanupModel, r: s.localRecognition) { left in
                guard left.isEmpty else { return }
                Task { @MainActor in LocalEngines.retry(s, busy: LocalEngines.dictating?() ?? false) }
            }.asrNeeded  // a ready ASR loads now; only the 4B waits for the install
        }
        LocalEngines.forgetFailures = {
            cache.forgetFailures()
            for c in LocalCleanupChoice.allCases { try? FileManager.default.removeItem(at: loadMark(folder, c)) }
        }
        LocalEngines.relieveMemory = { cache.shed() }
        LocalEngines.unloadIdle = { cache.unloadIdle($0) }
        LocalEngines.unloadCleanupOnly = { cache.detachCleanupOnly() }
        LocalEngines.loadCleanupOnly = { choice, busy in
            let install = startInstall(c: choice, r: .qwen3_17B) { left in
                guard left.isEmpty else { return }
                Task { @MainActor in
                    let isBusy = LocalEngines.dictating?() ?? false
                    DispatchQueue.global(qos: .userInitiated).async {
                        cache.preloadCleanupOnly(choice, folder: folder, busy: isBusy)
                    }
                }
            }
            if install.started { return }
            cache.preloadCleanupOnly(choice, folder: folder, busy: busy)
        }
        LocalEngines.factory = { s in
            let models: LocalModels
            do {
                models = try cache.models(
                    folder: folder,
                    cleanup: s.localCleanup,
                    s.localCleanupModel,
                    s.localRecognition,
                    takesTurns: s.memoryMode != .together,
                    unloadsAfterUse: s.memoryMode == .onDemand
                )
            } catch {
                CoreMLDecoder.trace?("load failed: \(error)")  // the raw reason; the user sees what to do (PackageProblem)
                throw error as? LocalEngineError ?? .unavailable("load failed: \(error)")
            }
            let speech: SpeechEngine = models.outside.map { OutsideSpeechEngine(models: models, outside: $0) } ?? LocalSpeechEngine(models: models, cleanup: s.localCleanup)
            return LocalEngines.Loaded(speech: speech, cleanup: models.cleans ? LocalCleanupModel(models: models) : nil,
                                       ended: { models.takeEnded() })
        }
    }

    /// How many 4B loads in a row started and never returned (taking turns: until the 4B left memory). The file is there only while a load runs, so one found
    /// before a load is from a process that ended during it, as when the system ends an app over its memory limit.
    static func loadMark(_ folder: URL, _ c: LocalCleanupChoice = .qwen3_4B) -> URL { folder.appendingPathComponent(c == .qwen3_4B ? ".4b-loads" : ".08b-loads") }
    static func unfinishedLoads(_ folder: URL, _ c: LocalCleanupChoice = .qwen3_4B) -> Int { unfinishedLoads(mark: loadMark(folder, c)) }
    static func unfinishedLoads(mark: URL) -> Int { (try? String(contentsOf: mark, encoding: .utf8)).flatMap { Int($0) } ?? 0 }
    /// Why the 4B is not loaded again without Try again, nil when it may load. After two such loads, not one: a first
    /// load compiles for minutes, and the user or the system may well end the app once in that time.
    static func killedLoads(_ folder: URL, _ c: LocalCleanupChoice = .qwen3_4B) -> String? {
        let n = unfinishedLoads(folder, c)
        return n < 2 ? nil : "load failed: the app was ended during each of the last \(n) \(c == .qwen3_4B ? "4B" : "0.8B") loads"
    }

    /// The parts that are not ready in `folder`.
    static func missing(_ folder: URL, _ c: LocalCleanupChoice = .qwen3_4B, _ r: LocalRecognitionChoice = .qwen3_06B) -> [String] {
        status(folder, c, r).filter { $0.1 != "ready" }.map(\.0)
    }

    /// What `ps` can be from their files' shape alone (no hashing): not installed, damaged, or installed and not loaded.
    static func onDisk(_ disk: [(String, String)], _ ps: [String]) -> LocalReadiness.Model {
        let bad = disk.filter { ps.contains($0.0) && $0.1 != "ready" }
        return bad.isEmpty ? .released(.idle) : LocalReadiness.Model(problem: bad.map { "\($0.0): \($0.1)" }.joined(separator: "; "))
    }

    /// Each part: "ready" when it is complete, "incomplete" when some of it is there, "missing" otherwise.
    /// MEM-04: a part listed in manifest.json reads its first difference from it instead (no hashing here: the
    /// settings page asks every second).
    public static func status(_ folder: URL, _ c: LocalCleanupChoice = .qwen3_4B, _ r: LocalRecognitionChoice = .qwen3_06B) -> [(String, String)] {
        let parts = parts(c, r)
        let listed: [String: (Int, String)]?
        do { listed = try manifest(folder) } catch { return parts.map { ($0, manifestDamaged) } }
        return parts.map { p in
            let want = entries(listed, p)
            return (p, want.isEmpty ? check(folder.appendingPathComponent(p)) : sizes(folder.appendingPathComponent(p), want: want) ?? check(folder.appendingPathComponent(p)))
        }
    }

    /// A Core ML folder is complete when every compiled model in it has its spec, program and weights, and the files a
    /// package needs are there: ASR enc + a decoder + prompt.json, vocab.bin, mel_filters.f32; the 4B six decoder
    /// chunks and the embeddings, or for Core AI its chunks, head.aimodel and the embeddings. A file part (the tokenizer) must not be empty. Checksums stay with the package tool.
    static func check(_ url: URL) -> String {
        let fm = FileManager.default
        var dir: ObjCBool = false
        guard fm.fileExists(atPath: url.path, isDirectory: &dir) else { return "missing" }
        guard dir.boolValue else { return ((try? fm.attributesOfItem(atPath: url.path)[.size] as? Int) ?? 0) > 0 ? "ready" : "incomplete" }
        let names = (try? fm.contentsOfDirectory(atPath: url.path)) ?? []
        let models = names.filter { $0.hasSuffix(".mlmodelc") }
        let whole = models.allSatisfy { m in ["coremldata.bin", "model.mil", "weights"].allSatisfy { fm.fileExists(atPath: url.appendingPathComponent(m).appendingPathComponent($0).path) } }
        let embeds = EmbedTable.files.contains(where: names.contains)
        if names.contains("head.aimodel"), url.lastPathComponent != cleanFolder || CoreMLClean.coreAI4B {
            let packages = names.filter { $0.hasSuffix(".aimodel") }
            let others = url.lastPathComponent.hasPrefix("qasr") ? ["enc.aimodel", "prompt.json", "vocab.bin", "mel_filters.f32"]
                : url.lastPathComponent == LocalCleanupChoice.qwen35_08B.folder ? ["vocab.gguf"] : []
            return embeds && others.allSatisfy(names.contains) && (try? CoreMLDecoder.spans(in: url, prefix: CoreMLClean.isSmall(url) ? "chunk_L" : "chunk_", suffix: ".aimodel", inclusive: true)) != nil
                && packages.allSatisfy { m in ["main.hash", "main.mlirb", "metadata.json"].allSatisfy { fm.fileExists(atPath: url.appendingPathComponent(m).appendingPathComponent($0).path) } }
                ? "ready" : "incomplete"
        }
        let decs = models.filter { $0.hasPrefix("dec_") }.count
        let needs = url.lastPathComponent.hasPrefix("qasr")
            ? ["enc.mlmodelc", "prompt.json", "vocab.bin", "mel_filters.f32"].allSatisfy(names.contains) && decs >= 1
            : embeds && decs == 6
        return whole && needs ? "ready" : "incomplete"
    }

    /// Changes when one of `ps` arrives, goes or is replaced: names, sizes and modification times of their top entries.
    static func fingerprint(_ folder: URL, _ ps: [String] = parts) -> String {
        let fm = FileManager.default
        return ps.map { p -> String in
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
        /// An install (Preparer) is moving files into Models: the 4B is neither judged nor loaded until it ends (its
        /// half-moved files are not damage), and its readiness stays the install's. The install's end loads it.
        private let installing: @Sendable () -> Bool
        /// `register`'s `refused`: a 4B not for this launch is never loaded, and its readiness says why.
        private let refused4B: @Sendable () -> LocalReadiness.Model?
        private func refused() -> LocalReadiness.Model? { choice == .qwen3_4B ? refused4B() : nil }
        /// The clean-up model `cleanup` and the failures below speak of. Under `lock`.
        private var choice = LocalCleanupChoice.qwen3_4B
        init(installing: @escaping @Sendable () -> Bool = { false }, refused: @escaping @Sendable () -> LocalReadiness.Model? = { nil }) {
            self.installing = installing
            self.refused4B = refused
        }
        /// The models in memory, the fingerprint of every part when they were taken and of the ASR they were loaded from.
        /// Any replaced `LocalModels` is unloaded outside `lock` so `OutsideRecognition.wait` never blocks under `Cache.lock`.
        private var loaded: (print: String, asr: String, models: LocalModels)? {
            didSet {
                guard !suppressAsyncLetGo, let old = oldValue?.models, old !== loaded?.models else { return }
                DispatchQueue.global(qos: .utility).async { old.letGo() }
            }
        }
        private var suppressAsyncLetGo = false
        private var recognition = LocalRecognitionChoice.qwen3_06B
        /// Standalone cleanup model loaded explicitly from Manage models while no ASR is loaded.
        private var standaloneCleanup: (choice: LocalCleanupChoice, model: CoreMLClean)?
        /// The 1.7B; tests put their own here.
        var outside = OutsideRecognition.qwen17B
        var outsideInstalled: () -> Bool = { Qwen3ASRANESpeechEngine.shared.store.isDownloaded }
        /// The 4B of `loaded`: out (not loaded, let go or failed), checked and loading on its own thread, attached, or
        /// unusable with these files (damaged or missing: not checked again until they change or Try again).
        private enum Cleanup { case out, loading, attached, unusable }
        private var cleanup = Cleanup.out
        /// H2: a changed package that failed its check while the models in memory kept working: its fingerprint (so the
        /// same files are not checked again on every recording) and why.
        private var rejected: (print: String, why: String)? {
            didSet { LocalEngines.update { $0.refusedUpdate = rejected?.why } }
        }

        /// M2 memory pressure: lets go of the 4B first (attached or still loading; recognition stays), and only with
        /// no 4B of every model. The detach waits for the model call in flight.
        /// Memory pressure also holds the 4B back for the cleanup backoff (15 s, doubling on each warning), so the next
        /// recordings stay recognition only instead of loading it straight back into the same pressure.
        /// Taking turns, only the recognition is in memory between takes, so it goes; a 4B being prepared may bring the
        /// warning itself and goes when it is done.
        func shed() {
            let (models, all) = lock.withLock { () -> (LocalModels?, Bool) in
                if standaloneCleanup != nil {
                    standaloneCleanup = nil
                    LocalEngines.update { $0.cleanup = .released(.memory); $0.loadedCleanup = nil }
                }
                guard let l = loaded else { return (nil, false) }
                if l.models.takesTurns {
                    guard cleanup != .loading else { return (nil, false) }
                    (loaded, rejected, cleanup) = (nil, nil, .out)
                    LocalEngines.update { $0.asr = .released(.memory); if $0.cleanup == .ready { $0.cleanup = .released(.memory) } }
                    return (nil, true)
                }
                generation += 1
                guard cleanup == .loading || cleanup == .attached else {
                    loaded = nil
                    rejected = nil
                    LocalEngines.update { $0.asr = .released(.memory) }
                    return (nil, true)
                }
                cleanup = .out
                let failure = (at: now(), count: max(cleanupFailure?.count ?? 0, 1) + 1, free: Int64?.none)
                cleanupFailure = failure
                LocalEngines.update {  // installed, only unloaded: not "missing"
                    $0.cleanup = .released(.memory)
                    $0.cleanupRetryAt = Cache.retryAt(failure.at, failure.count, nil)
                }
                return (l.models, false)
            }
            CoreMLDecoder.trace?("let go of \(models != nil ? "the 4B" : all ? "every model" : "nothing"): low memory")
            models?.detach()
        }

        /// Nothing was dictated for a while: every model goes, and the next recording loads them. False, and nothing
        /// goes, while the clean-up loads. `still` is asked under the lock, so a recording that begins now keeps them.
        func unloadIdle(_ still: () -> Bool) -> Bool {
            let evicted: LocalModels? = lock.withLock {
                guard cleanup != .loading, !loadInFlight else { return nil }
                if loaded == nil {
                    guard standaloneCleanup != nil, still() else { return nil }
                    generation += 1
                    standaloneCleanup = nil
                    LocalEngines.update { $0.cleanup = .released(.idle); $0.loadedCleanup = nil }
                    return nil
                }
                guard let current = loaded, still() else { return nil }
                current.models.clearCompletedTurnMark()
                generation += 1
                suppressAsyncLetGo = true
                (loaded, rejected, cleanup, standaloneCleanup) = (nil, nil, .out, nil)
                suppressAsyncLetGo = false
                LocalEngines.update { $0.asr = .released(.idle); if $0.cleanup == .ready { $0.cleanup = .released(.idle) } }
                CoreMLDecoder.trace?("let go of every model: idle")
                return current.models
            }
            evicted?.letGo()
            return lock.withLock { cleanup != .loading && !loadInFlight }
        }

        /// Unloads only the cleanup model from RAM while leaving the loaded ASR resident.
        func detachCleanupOnly() {
            let toDetach: LocalModels? = lock.withLock {
                standaloneCleanup = nil
                guard let current = loaded else {
                    generation += 1
                    cleanup = .out
                    LocalEngines.update { $0.cleanup = .released(.idle); $0.loadedCleanup = nil }
                    return nil
                }
                if cleanup == .attached || cleanup == .loading {
                    generation += 1
                    cleanup = .out
                    LocalEngines.update { $0.cleanup = .released(.idle); $0.loadedCleanup = nil }
                    return current.models
                }
                LocalEngines.update { $0.cleanup = .released(.idle); $0.loadedCleanup = nil }
                return nil
            }
            toDetach?.detach()
        }

        /// Explicitly loads (and compiles if needed) one cleanup model into RAM without touching user settings
        /// or forcing an ASR load when none is resident.
        func preloadCleanupOnly(_ choice: LocalCleanupChoice, folder: URL, busy: Bool) {
            guard !busy else { return }
            let toDetach: LocalModels? = lock.withLock { () -> LocalModels? in
                guard !installing() else { return nil }
                rejected = nil
                if cleanup == .unusable { cleanup = .out }
                if let current = loaded {
                    if self.choice == choice && cleanup == .attached {
                        LocalEngines.update { $0.cleanup = .ready; $0.loadedCleanup = choice }
                        return nil
                    }
                    guard !loadInFlight else { return nil }
                    var oldToDetach: LocalModels?
                    if self.choice != choice {
                        if cleanup == .attached { oldToDetach = current.models }
                        self.choice = choice
                        generation += 1
                        cleanup = .out
                        cleanupFailure = nil
                    }
                    startCleanup(current.models, folder: folder, explicit: true)
                    return oldToDetach
                }
                if standaloneCleanup?.choice == choice {
                    LocalEngines.update { $0.cleanup = .ready; $0.loadedCleanup = choice }
                    return nil
                }
                guard !loadInFlight else { return nil }
                standaloneCleanup = nil
                self.choice = choice
                if let why = refused() {
                    let reported: LocalReadiness.Model = (why == .notInstalled)
                        ? .failed("Model is not compatible with this build's catalog", retryAt: nil)
                        : why
                    LocalEngines.update { $0.cleanup = reported; $0.loadedCleanup = choice }
                    return nil
                }
                generation += 1
                loadInFlight = true
                let mine = generation
                LocalEngines.update { $0.cleanup = .loading; $0.loadedCleanup = choice }
                Thread.detachNewThread { [self] in
                    defer { lock.withLock { loadInFlight = false } }
                    if let why = LocalInstall.problem(folder, choice.parts, choice, .qwen3_17B) {
                        let mapped = LocalReadiness.Model(problem: why)
                        let reported: LocalReadiness.Model = (mapped == .notInstalled) ? .failed(why, retryAt: nil) : mapped
                        lock.withLock {
                            guard generation == mine, loaded == nil else { return }
                            LocalEngines.update { $0.cleanup = reported; $0.loadedCleanup = choice }
                        }
                        return
                    }
                    do {
                        let c = try LocalModels.cleanup(folder.appendingPathComponent(choice.folder), vocab: folder.appendingPathComponent(choice.vocab).path)
                        lock.withLock {
                            guard generation == mine, loaded == nil else { return }
                            standaloneCleanup = (choice, c)
                            LocalEngines.update { $0.cleanup = .ready; $0.loadedCleanup = choice }
                        }
                    } catch {
                        let err = LocalEngines.loadFailure(error)
                        lock.withLock {
                            guard generation == mine, loaded == nil else { return }
                            LocalEngines.update { $0.cleanup = .failed("\(err)", retryAt: nil); $0.loadedCleanup = choice }
                        }
                    }
                }
                return nil
            }
            toDetach?.detach()
        }

        /// Item 3: the last failed load (its files) and the failures in a row, and the same for the 4B loaded after
        /// recognition. A request inside the wait gets the error at once, so a bad package is not loaded (or hashed)
        /// again on every dictation, keyboard appearance and foreground; new files or Try again (forgetFailures) skip
        /// the wait.
        /// `free`: the failure was noSpace (LocalEngines.freeWhenFull).
        private var failure: (print: String, error: Error, at: Date, count: Int, free: Int64?)?
        private var cleanupFailure: (at: Date, count: Int, free: Int64?)?
        var now: @Sendable () -> Date = { Date() }
        /// Seconds to wait after `failures` failures in a row: the next request retries once at once, then 15 s doubling
        /// to 10 min. Retries come from requests, and from one host timer when a keyboard appearance meets a backoff that
        /// ends within DictationHost.restoreWindow; nothing loops.
        static func backoff(_ failures: Int) -> TimeInterval { failures <= 1 ? 0 : min(LocalEngines.memoryBackoff * pow(2, Double(failures - 2)), 600) }
        /// A noSpace failure waits instead until free storage has grown by `LocalEngines.spaceToRetry`: a compile that runs out of
        /// storage still leaves ~1.3 GB of system data outside the app, so retrying on a full phone only fills it. While
        /// the free storage cannot be read it keeps the backoff, so the wait always ends.
        private func waiting(_ at: Date, _ count: Int, _ free: Int64?) -> Bool {
            if let free, let left = LocalEngines.freeStorage() { return left < free + LocalEngines.spaceToRetry }
            return now() < at + Cache.backoff(count)
        }
        /// When a request may load again after `count` failures in a row, the last at `at`; nil: at once, or no set
        /// time (noSpace).
        private static func retryAt(_ at: Date, _ count: Int, _ free: Int64?) -> Date? {
            free == nil && backoff(count) > 0 ? at + backoff(count) : nil
        }
        /// Runs `work` under the lock when no model is loaded or loading (an ASR load holds the lock), else skips it;
        /// whether it ran.
        func whenIdle(_ work: () -> Void) -> Bool {
            lock.withLock {
                guard loaded == nil && !loadInFlight else { return false }
                work()
                return true
            }
        }
        func forgetFailures() {
            lock.withLock {
                failure = nil
                cleanupFailure = nil
                rejected = nil
                if cleanup == .unusable { cleanup = .out }
            }
        }

        /// M2 item 3: bumped when a 4B load starts, when the 4B is let go and when every model is. A 4B load that ends
        /// under an older generation neither attaches nor reports, so a late callback cannot overwrite a newer state.
        private var generation = 0
        /// A 4B load thread runs, current or dropped: one copy is near the app's memory limit, so no second starts.
        var loadInFlight = false

        /// APP-02: the 4B on its own thread, checked against manifest.json and attached only if `models` are still the
        /// ones in use. Call with `lock` held.
        private func startCleanup(_ models: LocalModels, folder: URL, explicit: Bool = false) {
            if explicit && cleanup == .unusable { cleanup = .out }
            if cleanup == .attached, !models.cleans {  // taking turns: its load failed in a take
                cleanup = .out
                let why = models.turnFailure.map { "\($0.error)" } ?? "load failed in a take"
                let failure = (at: now(), count: (cleanupFailure?.count ?? 0) + 1, free: models.turnFailure?.free)
                cleanupFailure = failure
                LocalEngines.update { $0.cleanup = .failed(why, retryAt: Cache.retryAt(failure.at, failure.count, failure.free)); $0.loadedCleanup = choice }
            }
            guard cleanup == .out else { return }
            if loadInFlight {  // a load let go by shed() still runs: the next request after it ends loads again
                CoreMLDecoder.trace?("4B load waits: one in flight")
                return
            }
            if installing() {
                CoreMLDecoder.trace?("4B load waits: an install runs")
                return
            }
            if let why = refused() {
                CoreMLDecoder.trace?("4B not loaded: not for this launch's memory")
                let reported: LocalReadiness.Model = (explicit && why == .notInstalled)
                    ? .failed("Model is not compatible with this build's catalog", retryAt: nil)
                    : why
                LocalEngines.update { $0.cleanup = reported; $0.loadedCleanup = (reported == .notInstalled ? nil : choice) }
                return
            }
            if let rejected {  // the files on disk failed their check: do not load the 4B from them
                let mapped = LocalReadiness.Model(problem: rejected.why)
                LocalEngines.update { $0.cleanup = mapped; $0.loadedCleanup = (mapped == .notInstalled ? nil : choice) }
                return
            }
            if let f = cleanupFailure, waiting(f.at, f.count, f.free) {  // item 3: failed lately; recognition only
                CoreMLDecoder.trace?("4B retry waits: failed \(f.count)x")
                return
            }
            if let why = LocalInstall.killedLoads(folder, choice) {
                CoreMLDecoder.trace?("4B not loaded: \(why)")
                LocalEngines.update { $0.cleanup = .failed(why, retryAt: nil); $0.loadedCleanup = choice }
                return
            }
            cleanup = .loading
            generation += 1
            loadInFlight = true
            let mine = generation, choice = choice, recognition = recognition
            LocalEngines.update { $0.cleanup = .loading; $0.loadedCleanup = choice }
            Thread.detachNewThread { [self] in
                // how the load ended, traced once the flag is down: a request that follows the trace may load again
                var ended: String?
                defer { lock.withLock { loadInFlight = false }; ended.map { CoreMLDecoder.trace?($0) } }
                let current = { self.generation == mine && self.loaded?.models === models }
                if let why = LocalInstall.problem(folder, choice.parts, choice, recognition) {
                    let mapped = LocalReadiness.Model(problem: why)
                    let reported: LocalReadiness.Model = (explicit && mapped == .notInstalled) ? .failed(why, retryAt: nil) : mapped
                    lock.withLock {
                        guard current() else { return }
                        cleanup = .unusable
                        LocalEngines.update { $0.cleanup = reported; if reported != .notInstalled { $0.loadedCleanup = choice } }
                    }
                    ended = "4B not loaded: \(why)"
                    return
                }
                let mark = LocalInstall.loadMark(folder, choice)
                if !models.takesTurns { try? "\(LocalInstall.unfinishedLoads(mark: mark) + 1)".write(to: mark, atomically: true, encoding: .utf8) }  // else LocalModels.turn
                defer { if !models.takesTurns { try? FileManager.default.removeItem(at: mark) } }
                do {
                    let c = models.takesTurns ? nil : try LocalModels.cleanup(folder.appendingPathComponent(choice.folder), vocab: folder.appendingPathComponent(choice.vocab).path)
                    if models.takesTurns {
                        let cleanupURL = folder.appendingPathComponent(choice.folder)
                        if ModelLoad.isCompiled(choice) && LocalInstall.unfinishedLoads(mark: mark) == 0 {
                            models.armTurnFolder(cleanupURL)
                        } else {
                            guard try models.prepare(cleanupURL, cancelled: { !lock.withLock(current) }) else {
                                ended = "4B load dropped: ended after a newer state"; return
                            }
                        }
                    }
                    // a load a newer state superseded leaves that state's backoff as it is
                    guard lock.withLock({ () -> Bool in
                        guard current() else { return false }
                        cleanupFailure = nil
                        return true
                    }) else {
                        ended = "4B load dropped: ended after a newer state"; return
                    }
                    if let c { models.attach(c) }
                    // the 4B may have been let go between the check and the attach: report only if still current
                    guard lock.withLock({ () -> Bool in
                        guard current() else { return false }
                        cleanup = .attached
                        LocalEngines.update { $0.cleanup = .ready; $0.loadedCleanup = choice }
                        return true
                    }) else { models.detach(); ended = "4B load dropped: ended after a newer state"; return }
                } catch {
                    let error = LocalEngines.loadFailure(error)
                    let reported = lock.withLock { () -> Bool in
                        guard current() else { return false }
                        let count = (cleanupFailure?.count ?? 0) + 1
                        let free = LocalEngines.freeWhenFull(error)
                        cleanupFailure = (now(), count, free)
                        cleanup = .out  // APP-02: the next recording tries the 4B again
                        LocalEngines.update { $0.cleanup = .failed("\(error)", retryAt: Cache.retryAt(now(), count, free)); $0.loadedCleanup = choice }
                        return true
                    }
                    ended = "4B load failed: \(error)" + (reported ? "" : " (after a newer state: not reported)")
                }
            }
        }

        /// The models in memory for `folder`, loading the ASR when the files changed or nothing is loaded. With
        /// `cleanup` the 4B follows on its own thread; without, a 4B already there stays. Another clean-up choice starts
        /// over: the model in memory goes first, and its failures say nothing about the new one.
        func models(folder: URL, cleanup wanted: Bool, _ choice: LocalCleanupChoice = .qwen3_4B, _ recognition: LocalRecognitionChoice = .qwen3_06B, takesTurns: Bool = LocalEngines.littleMemory, unloadsAfterUse: Bool = false) throws -> LocalModels {
            // Evict any incompatible loaded model outside `lock` strictly before loading the replacement
            // so `OutsideRecognition.wait` never blocks under `Cache.lock` AND `unload()` always completes
            // before the next `load()` or error return.
            let evictedBeforeLoad: LocalModels? = lock.withLock {
                var evicted: LocalModels?
                if let l = loaded, l.models.takesTurns != takesTurns || l.models.unloadsAfterUse != unloadsAfterUse {  // the other mode starts over with the same files
                    evicted = l.models
                    generation += 1
                    suppressAsyncLetGo = true
                    (loaded, rejected, cleanup) = (nil, nil, .out)
                    suppressAsyncLetGo = false
                    LocalEngines.update { if $0.cleanup == .ready || $0.cleanup == .loading { $0.cleanup = .released(.idle) } }
                }
                if choice != self.choice || recognition != self.recognition {
                    if let l = loaded { evicted = l.models }
                    (self.choice, self.recognition) = (choice, recognition)
                    generation += 1
                    suppressAsyncLetGo = true
                    (loaded, rejected, failure, cleanupFailure, cleanup) = (nil, nil, nil, nil, .out)
                    suppressAsyncLetGo = false
                    if !installing() {
                        LocalEngines.update {
                            $0.cleanup = refused() ?? LocalInstall.onDisk(LocalInstall.status(folder, choice), choice.parts)
                            $0.cleanupWasReady = false
                        }
                    }
                }
                return evicted
            }
            evictedBeforeLoad?.letGo()
            return try lock.withLock {
                // the 1.7B's own engine checks its files; here only whether they are there
                let asrPrint = recognition == .qwen3_17B ? "1.7B \(outsideInstalled())" : LocalInstall.fingerprint(folder, [LocalInstall.asr])  // only the ASR's own files reload it
                let print = asrPrint + ";" + LocalInstall.fingerprint(folder, choice.parts)  // a 4B that arrived since, or a replaced package, is looked at
                if let full = loaded?.models.asrFull {  // taking turns: no recognition any more, so load as after a failed load
                    (loaded, rejected, cleanup) = (nil, nil, .out)
                    failure = (print, full.error, now(), 1, full.free)
                }
                if loaded?.print == print { rejected = nil }  // the files in use are back
                if let loaded, loaded.print == print || rejected?.print == print {
                    if wanted { startCleanup(loaded.models, folder: folder) }
                    return loaded.models
                }
                if let f = failure, f.print == print, waiting(f.at, f.count, f.free) {
                    CoreMLDecoder.trace?("load skipped: failed \(f.count)x with these files")
                    LocalEngines.update { $0.asr = LocalReadiness.Model(problem: "\(f.error)", retryAt: Cache.retryAt(f.at, f.count, f.free)) }
                    throw f.error
                }
                let sameASR = loaded?.asr == asrPrint
                if !sameASR { LocalEngines.update { $0.asr = .loading; $0.loadedASR = recognition } }
                do {
                    do {
                        if !sameASR, recognition == .qwen3_06B, let why = LocalInstall.problem(folder, [LocalInstall.asr]) { throw LocalEngineError.unavailable(why) }
                        // H2: a version swap must not take a 4B in use away for a bad copy of it
                        if cleanup == .attached, let why = LocalInstall.problem(folder, choice.parts, choice, recognition) {
                            throw LocalEngineError.unavailable(why)
                        }
                    } catch where loaded != nil {  // H2: a bad or half-copied swap keeps the models in memory and says why
                        rejected = (print, "\(error)")
                        CoreMLDecoder.trace?("package rejected, keeping the models in use: \(error)")
                        LocalEngines.update { $0.asr = .ready }
                        if wanted { startCleanup(loaded!.models, folder: folder) }
                        return loaded!.models
                    }
                    rejected = nil
                    if let l = loaded, sameASR {  // only the 4B's files changed (it installs, or is replaced): the ASR stays
                        loaded = (print, asrPrint, l.models)
                        if cleanup != .loading {
                            if cleanup == .attached { generation += 1; l.models.detach() }  // the new files load instead
                            cleanup = .out
                            if !installing() { LocalEngines.update { $0.cleanup = refused() ?? LocalInstall.onDisk(LocalInstall.status(folder, choice), choice.parts) } }
                        }
                        if wanted { startCleanup(l.models, folder: folder) }
                        return l.models
                    }
                    loaded = nil  // free the old models before loading the new ones
                    standaloneCleanup = nil
                    cleanup = .out
                    // APP-02: recognition first; the 4B (minutes on a first launch) loads after it, off this lock, and
                    // recordings until then are recognised only.
                    let vocab = folder.appendingPathComponent(choice.vocab).path, mark = takesTurns ? LocalInstall.loadMark(folder, choice) : nil
                    let models = recognition == .qwen3_17B ? try LocalModels(outside: outside, vocab: vocab, takesTurns: takesTurns, unloadsAfterUse: unloadsAfterUse, mark: mark)
                        : try LocalModels(asr: folder.appendingPathComponent(LocalInstall.asr), clean: nil, vocab: vocab, takesTurns: takesTurns, unloadsAfterUse: unloadsAfterUse, mark: mark)
                    if !models.takesTurns { models.relay = LocalModels.Relay(earlyPass: true, draft: true, parts: true) }
                    models.earlyParts = { await LocalEngines.earlyParts?($0) }
                    // the settled parts are cleaned apart (relay.parts); the early pass takes the last one
                    models.earlyMessages = { text in await LocalEngines.earlyParts?(text)?.last }
                    loaded = (print, asrPrint, models)
                    failure = nil
                    let disk = installing() ? nil : refused() ?? LocalInstall.onDisk(LocalInstall.status(folder, choice), choice.parts)
                    LocalEngines.update { $0.asr = .ready; $0.loadedASR = recognition; if let disk { $0.cleanup = disk } }
                    if wanted { startCleanup(models, folder: folder) }
                    return models
                } catch {
                    let error = LocalEngines.loadFailure(error)
                    let count = failure?.print == print ? failure!.count + 1 : 1
                    let free = LocalEngines.freeWhenFull(error)
                    failure = (print, error, now(), count, free)
                    LocalEngines.update { $0.asr = LocalReadiness.Model(problem: "\(error)", retryAt: Cache.retryAt(now(), count, free)) }
                    throw error
                }
            }
        }
    }
}
