#if canImport(VoxtLocal)
import CryptoKit
import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtLocal
@testable import VoxtUI

/// MEM-04: a split ASR package (dec_0-14, dec_14-21, dec_21-28, three-byte weights) and Models/manifest.json listing it,
/// as models_manifest.py writes it.
func makeSplitPackage(_ dir: URL) throws {
    let fm = FileManager.default, asr = dir.appendingPathComponent("qasr06am")
    try makeASRPackage(asr)
    for m in ["dec_0-14.mlmodelc", "dec_14-21.mlmodelc", "dec_21-28.mlmodelc"] {
        let d = asr.appendingPathComponent(m)
        try fm.createDirectory(at: d.appendingPathComponent("weights"), withIntermediateDirectories: true)
        for f in ["coremldata.bin", "model.mil"] { try Data([1]).write(to: d.appendingPathComponent(f)) }
        try Data("abc".utf8).write(to: d.appendingPathComponent("weights/weight.bin"))
    }
    var m: [String: [Any]] = [:]
    for p in fm.enumerator(atPath: asr.path)!.compactMap({ $0 as? String }) {
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: asr.appendingPathComponent(p).path, isDirectory: &isDir), !isDir.boolValue else { continue }
        let d = try Data(contentsOf: asr.appendingPathComponent(p))
        m["qasr06am/" + p] = [d.count, SHA256.hash(data: d).map { String(format: "%02x", $0) }.joined()]
    }
    try JSONSerialization.data(withJSONObject: m).write(to: dir.appendingPathComponent("manifest.json"))
}

extension LocalEnginesTests {
    /// MEM-04: before anything loads, the package is held against manifest.json, and each way it can be wrong gets its
    /// own message: an old segment left in, a missing segment, a file cut short, a file changed at the same size, a
    /// package moved away. Put right, it passes again.
    @Test func aPackageIsCheckedAgainstItsManifestBeforeLoading() throws {
        let fm = FileManager.default, dir = scratchDirectory(), asr = dir.appendingPathComponent("qasr06am")
        defer { try? fm.removeItem(at: dir) }
        try makeSplitPackage(dir)
        func state() -> String { LocalInstall.status(dir).first { $0.0 == "qasr06am" }!.1 }
        func planError() -> String? { LocalInstall.problem(dir, [LocalInstall.asr]) }
        #expect(state() == "ready")
        #expect(planError() == nil)
        #expect(fm.fileExists(atPath: dir.appendingPathComponent(".qasr06am.verified").path), "a pass is stamped")

        try fm.copyItem(at: asr.appendingPathComponent("dec_14-21.mlmodelc"), to: asr.appendingPathComponent("dec_14-28.mlmodelc"))
        #expect(state() == "dec_14-28.mlmodelc not in manifest.json (left from another version?)")
        #expect(planError() == "qasr06am: dec_14-28.mlmodelc not in manifest.json (left from another version?)")
        try fm.removeItem(at: asr.appendingPathComponent("dec_14-28.mlmodelc"))

        try fm.moveItem(at: asr.appendingPathComponent("dec_21-28.mlmodelc"), to: dir.appendingPathComponent("aside"))
        #expect(planError() == "qasr06am: missing dec_21-28.mlmodelc")
        try fm.moveItem(at: dir.appendingPathComponent("aside"), to: asr.appendingPathComponent("dec_21-28.mlmodelc"))

        let weight = asr.appendingPathComponent("dec_14-21.mlmodelc/weights/weight.bin")
        try Data("a".utf8).write(to: weight)
        #expect(planError() == "qasr06am: dec_14-21.mlmodelc/weights/weight.bin is 1 of 3 bytes (cut short)")
        try Data("abd".utf8).write(to: weight)
        #expect(state() == "ready", "sizes agree; only the hash at load time can tell")
        #expect(planError() == "qasr06am: dec_14-21.mlmodelc/weights/weight.bin does not match manifest.json (corrupt or another version)")
        try Data("abc".utf8).write(to: weight)
        #expect(planError() == nil)

        try fm.moveItem(at: asr, to: dir.appendingPathComponent("old-qasr06am"))
        #expect(planError() == "qasr06am: not in Models (moved, renamed or not copied)")
    }

    /// MEM-04: a bad package fails the recording with the manifest's reason, and the ASR reads damaged before and after;
    /// no model load is tried (that would fail on the stand-in files with a Core ML error instead).
    /// An install hashes each file in chunks and lets each chunk go: on the phone every hashed 4B file stayed in memory
    /// until the install ended, and the app came within 46 MB of its memory limit. A 512 MiB file must install
    /// without the app's footprint growing by anything near its size.
    @Test func anInstallDoesNotKeepTheFilesItHashesInMemory() throws {
        let fm = FileManager.default, dir = scratchDirectory(), source = dir.appendingPathComponent("Import")
        defer { try? fm.removeItem(at: dir) }
        try fm.createDirectory(at: source, withIntermediateDirectories: true)
        let size = 512 << 20, file = source.appendingPathComponent("q4b.gguf")
        fm.createFile(atPath: file.path, contents: nil)
        let h = try FileHandle(forWritingTo: file)
        try h.truncate(atOffset: UInt64(size))  // sparse: zeros, no disk used
        try h.close()
        let zeros = "9acca8e8c22201155389f65abbf6bc9723edc7384ead80503839f49dcc56d767"  // sha256 of 512 MiB of zeros
        try JSONSerialization.data(withJSONObject: ["q4b.gguf": [size, zeros]]).write(to: source.appendingPathComponent("manifest.json"))
        func footprintMB() -> Int {
            var info = task_vm_info_data_t()
            var n = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<integer_t>.size)
            _ = withUnsafeMutablePointer(to: &info) { $0.withMemoryRebound(to: integer_t.self, capacity: Int(n)) { task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &n) } }
            return Int(info.phys_footprint) >> 20
        }
        let before = footprintMB()
        let left = try LocalInstall.prepare(from: source, to: dir.appendingPathComponent("Models"), only: ["q4b.gguf"])
        let grew = footprintMB() - before
        #expect(left.isEmpty && fm.fileExists(atPath: dir.appendingPathComponent("Models/q4b.gguf").path))
        #expect(grew < 128, "footprint grew \(grew) MB hashing a 512 MB file")
    }

    @Test func aBadPackageFailsWithItsReasonBeforeAnyLoad() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), asr = dir.appendingPathComponent("qasr06am")
        defer { try? fm.removeItem(at: dir) }
        try makeSplitPackage(dir)
        try fm.copyItem(at: asr.appendingPathComponent("dec_14-21.mlmodelc"), to: asr.appendingPathComponent("dec_14-28.mlmodelc"))
        LocalInstall.register(models: dir)
        defer { LocalEngines.factory = nil; LocalEngines.prepare = nil }
        func damaged() -> PackageProblem? { if case .damaged(let why) = LocalEngines.readiness.asr { PackageProblem(why) } else { nil } }
        #expect(damaged() == .versionMismatch)
        var s = AppSettings().speech
        s.engine = .local
        s.localCleanup = false
        let input = SpeechInput(recording: Recording(samples: [0]), language: nil, terms: [])
        let why = "qasr06am: dec_14-28.mlmodelc not in manifest.json (left from another version?)"
        await #expect(throws: LocalEngineError.unavailable(why)) { try await LocalEngines.speech(s).transcribe(input) }
        #expect(damaged() == .versionMismatch)
    }
}

extension LocalEnginesTests {
    /// Item 1: each way the files can be wrong is its own kind, so the settings page and the keyboard can say what to do:
    /// a damaged manifest.json, files missing, a copy cut short, files from another version.
    @Test func aPackageProblemSaysWhatToDo() throws {
        let fm = FileManager.default, dir = scratchDirectory(), asr = dir.appendingPathComponent("qasr06am")
        defer { try? fm.removeItem(at: dir) }
        try makeSplitPackage(dir)
        func kind() -> PackageProblem? { LocalInstall.problem(dir, [LocalInstall.asr]).map(PackageProblem.init) }
        #expect(kind() == nil)
        let weight = asr.appendingPathComponent("dec_14-21.mlmodelc/weights/weight.bin")
        try Data("a".utf8).write(to: weight)
        #expect(kind() == .incomplete)
        try Data("abcd".utf8).write(to: weight)
        #expect(kind() == .versionMismatch, "longer than the manifest says")
        try Data("abd".utf8).write(to: weight)
        #expect(kind() == .versionMismatch, "same size, other content")
        try Data("abc".utf8).write(to: weight)
        try fm.copyItem(at: asr.appendingPathComponent("dec_14-21.mlmodelc"), to: asr.appendingPathComponent("dec_14-28.mlmodelc"))
        #expect(kind() == .versionMismatch, "an old segment left in")
        try fm.removeItem(at: asr.appendingPathComponent("dec_14-28.mlmodelc"))
        try fm.moveItem(at: asr.appendingPathComponent("dec_21-28.mlmodelc"), to: dir.appendingPathComponent("aside"))
        #expect(kind() == .missing)
        try fm.moveItem(at: dir.appendingPathComponent("aside"), to: asr.appendingPathComponent("dec_21-28.mlmodelc"))
        #expect(kind() == nil)

        let manifest = dir.appendingPathComponent("manifest.json"), good = try Data(contentsOf: manifest)
        try good.prefix(good.count / 2).write(to: manifest)  // cut short
        #expect(kind() == .manifestCorrupt)
        #expect(LocalInstall.status(dir).allSatisfy { PackageProblem($0.1) == .manifestCorrupt }, "every row says so")
        try Data(#"{"qasr06am/prompt.json": [1]}"#.utf8).write(to: manifest)  // an entry without its hash
        #expect(kind() == .manifestCorrupt)
        try good.write(to: manifest)
        #expect(kind() == nil)
        try fm.removeItem(at: manifest)
        try fm.createDirectory(at: manifest, withIntermediateDirectories: false)
        #expect(kind() == .manifestCorrupt, "a folder by that name is not a missing manifest")
        try fm.removeItem(at: manifest)
        try good.write(to: manifest)
        try fm.setAttributes([.posixPermissions: 0], ofItemAtPath: manifest.path)
        #expect(kind() == .manifestCorrupt, "an unreadable manifest is not a missing one")
        try fm.setAttributes([.posixPermissions: 0o644], ofItemAtPath: manifest.path)
        #expect(kind() == nil)

        try fm.removeItem(at: dir.appendingPathComponent("manifest.json"))
        try fm.removeItem(at: asr.appendingPathComponent("vocab.bin"))
        #expect(kind() == .incomplete, "no manifest: the shape check")
        try fm.removeItem(at: asr)
        #expect(kind() == .missing)
    }
}

extension StagedModels {
    /// Phone run 12-20: while the 4B's files are being moved into Models, a load (a preload, a recording) neither
    /// calls the half-moved 4B damaged nor loads it; its readiness stays the install's. Once the install ends the
    /// files are checked as before.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func a4BBeingInstalledIsNotCalledDamaged() async throws {
        let src = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!), fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent("installing-\(UUID())")
        try fm.createDirectory(at: folder.appendingPathComponent("coreml-4b-am"), withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: folder) }
        try fm.createSymbolicLink(at: folder.appendingPathComponent("qasr06am"), withDestinationURL: src.appendingPathComponent("qasr06am").resolvingSymlinksInPath())
        try Data([1]).write(to: folder.appendingPathComponent("coreml-4b-am/embed.f16"))  // half moved in, no tokenizer yet
        final class Flag: @unchecked Sendable { let lock = NSLock(); var on = true }
        let install = Flag(), cache = LocalInstall.Cache(installing: { install.lock.withLock { install.on } })
        func damaged() -> Bool { if case .damaged = LocalEngines.readiness.cleanup { true } else { false } }
        LocalEngines.update { $0.cleanup = .installing(0.5) }
        _ = try cache.models(folder: folder, cleanup: true)
        _ = try cache.models(folder: folder, cleanup: true)
        try await Task.sleep(nanoseconds: 300_000_000)
        #expect(LocalEngines.readiness.cleanup == .installing(0.5), "\(LocalEngines.readiness.cleanup)")
        install.lock.withLock { install.on = false }  // the install ended with the files still half there
        _ = try cache.models(folder: folder, cleanup: true)
        for _ in 0..<100 where !damaged() { try await Task.sleep(nanoseconds: 20_000_000) }
        #expect(damaged(), "\(LocalEngines.readiness.cleanup)")
    }

    /// APP-02 on real models (env VOXT_STAGED): a 4B that fails to load leaves recognition working, and the next
    /// recording tries the 4B again instead of staying recognition-only until the app restarts.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func aFailedCleanupModelIsTriedAgainOnTheNextRecording() async throws {
        let src = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("retry-\(UUID())")
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent("qasr06am"), withDestinationURL: src.appendingPathComponent("qasr06am").resolvingSymlinksInPath())
        try makeCleanupPackage(folder)  // passes the shape check, fails in Core ML
        let cache = LocalInstall.Cache()
        func failed() -> Bool { if case .failed = LocalEngines.readiness.cleanup { true } else { false } }
        func waitFailed() async throws {
            for _ in 0..<200 where !failed() { try await Task.sleep(nanoseconds: 25_000_000) }
        }
        let first = try cache.models(folder: folder, cleanup: true)
        try await waitFailed()
        guard failed() else { Issue.record("4B did not fail"); return }
        LocalEngines.update { $0.cleanup = .released(.idle) }  // mark it, to see whether the next recording tries again
        #expect(try cache.models(folder: folder, cleanup: true) === first, "recognition kept")
        try await waitFailed()
        guard failed() else { Issue.record("the next recording did not try the 4B again"); return }
        // item 3: failed twice in a row, the next recordings wait out the backoff (recognition only), until Try again
        LocalEngines.update { $0.cleanup = .released(.idle) }
        #expect(try cache.models(folder: folder, cleanup: true) === first)
        try await Task.sleep(nanoseconds: 500_000_000)
        #expect(LocalEngines.readiness.cleanup == .released(.idle), "no 4B load inside the backoff")
        cache.forgetFailures()
        _ = try cache.models(folder: folder, cleanup: true)
        try await waitFailed()
        guard failed() else { Issue.record("Try again did not load the 4B"); return }
    }
}

extension LocalEnginesTests {
    /// Item 3: after a failed load the next request tries again at once; after that each request inside the backoff
    /// (15 s, doubling to 10 min) gets the error without touching the files. New files, or Try again, skip the wait.
    @Test func aFailedLoadWaitsBeforeTryingAgain() throws {
        let fm = FileManager.default, dir = scratchDirectory()
        defer { try? fm.removeItem(at: dir) }
        try fm.createDirectory(at: dir, withIntermediateDirectories: true)
        final class Box: @unchecked Sendable { let lock = NSLock(); var t = Date(); var skipped = 0 }
        let box = Box(), cache = LocalInstall.Cache()
        cache.now = { box.lock.withLock { box.t } }
        CoreMLDecoder.trace = { line in if line.hasPrefix("load skipped") { box.lock.withLock { box.skipped += 1 } } }
        defer { CoreMLDecoder.trace = nil }
        func tried() -> Bool {  // the loader looked at the files (it did not answer from the last failure)
            let before = box.lock.withLock { box.skipped }
            #expect(throws: LocalEngineError.unavailable("missing qasr06am")) { try cache.models(folder: dir, cleanup: false) }
            return box.lock.withLock { box.skipped } == before
        }
        func wait(_ s: TimeInterval) { box.lock.withLock { box.t += s } }
        #expect(tried())
        #expect(tried(), "the next dictation tries again at once")
        #expect(!tried() && !tried(), "then it waits")
        wait(16)
        #expect(tried())
        wait(16)
        #expect(!tried(), "the wait doubles")
        wait(15)
        #expect(tried())
        try fm.createDirectory(at: dir.appendingPathComponent("qasr06am"), withIntermediateDirectories: true)  // a copy starts
        #expect(throws: LocalEngineError.self) { try cache.models(folder: dir, cleanup: false) }
        try fm.removeItem(at: dir.appendingPathComponent("qasr06am"))
        #expect(tried(), "other files than the failed ones: tried at once, and the count starts again")
        #expect(tried() && !tried())
        let forgot = DispatchSemaphore(value: 0)
        LocalEngines.forgetFailures = { cache.forgetFailures(); forgot.signal() }
        defer { LocalEngines.forgetFailures = nil }
        LocalEngines.retry(AppSettings().speech)  // Try again on the settings page (engine not local: forgets only)
        forgot.wait()
        #expect(tried())
        #expect([1, 2, 3, 4, 9, 50].map(LocalInstall.Cache.backoff) == [0, 15, 30, 60, 600, 600])
    }
}
extension LocalEnginesTests {
    /// H3: a package set in Import installs file by file. A source file that does not match the manifest (cut short,
    /// or changed) stays in Import and is named; the rest move in. The next run takes only what is left, a bad file
    /// already in Models is replaced, and once all is in the import folder goes and the package passes its check.
    @Test func anImportInstallsCheckedFilesAndResumes() throws {
        let fm = FileManager.default, root = scratchDirectory(), src = root.appendingPathComponent("Import"), models = root.appendingPathComponent("Models")
        defer { try? fm.removeItem(at: root) }
        try makeSplitPackage(src)
        let cut = "qasr06am/dec_14-21.mlmodelc/weights/weight.bin", changed = "qasr06am/dec_21-28.mlmodelc/weights/weight.bin"
        try Data("a".utf8).write(to: src.appendingPathComponent(cut))
        try Data("abd".utf8).write(to: src.appendingPathComponent(changed))
        try fm.createDirectory(at: models.appendingPathComponent("qasr06am/dec_0-14.mlmodelc/weights"), withIntermediateDirectories: true)
        try Data("xyz".utf8).write(to: models.appendingPathComponent("qasr06am/dec_0-14.mlmodelc/weights/weight.bin"))  // a bad earlier copy

        var seen: [Double] = []
        #expect(try LocalInstall.prepare(from: src, to: models) { seen.append($0) } == [cut, changed])
        #expect(fm.fileExists(atPath: src.appendingPathComponent(cut).path), "a file that does not match stays in Import")
        #expect(!fm.fileExists(atPath: models.appendingPathComponent(cut).path))
        #expect(!fm.fileExists(atPath: src.appendingPathComponent("qasr06am/vocab.bin").path), "the good files moved in")
        #expect(fm.fileExists(atPath: models.appendingPathComponent("manifest.json").path), "Models had none: the list comes first")
        #expect(LocalInstall.status(models).first { $0.0 == "qasr06am" }!.1 != "ready", "not loadable halfway")
        #expect(seen.last ?? 1 < 1)

        try Data("abc".utf8).write(to: src.appendingPathComponent(cut))  // the copy finished
        try Data("abc".utf8).write(to: src.appendingPathComponent(changed))
        seen = []
        #expect(try LocalInstall.prepare(from: src, to: models) { seen.append($0) } == [])
        #expect(seen.last == 1)
        #expect(!fm.fileExists(atPath: src.path), "nothing left: Import goes")
        #expect(LocalInstall.problem(models, [LocalInstall.asr]) == nil)
        #expect(try Data(contentsOf: models.appendingPathComponent("qasr06am/dec_0-14.mlmodelc/weights/weight.bin")) == Data("abc".utf8))
    }

    /// H3: an import of one part keeps the other parts' manifest entries, so they are still checked byte for byte.
    @Test func anImportKeepsTheOtherPartsInTheManifest() throws {
        let fm = FileManager.default, root = scratchDirectory(), src = root.appendingPathComponent("Import"), models = root.appendingPathComponent("Models")
        defer { try? fm.removeItem(at: root) }
        try makeSplitPackage(src)
        try fm.createDirectory(at: models, withIntermediateDirectories: true)
        try Data(#"{"q4b.gguf": [3, "00"]}"#.utf8).write(to: models.appendingPathComponent("manifest.json"))
        #expect(try LocalInstall.prepare(from: src, to: models) == [])
        let m = try #require(try LocalInstall.manifest(models))
        #expect(m["q4b.gguf"]?.0 == 3 && m["qasr06am/vocab.bin"] != nil)
    }

    /// A new version with other file names (the 4B from Core ML to Core AI) leaves none of the old ones in its part:
    /// one left in makes the part refused. The other parts' files stay.
    @Test func anInstallRemovesWhatTheNewVersionNoLongerHas() throws {
        let fm = FileManager.default, root = scratchDirectory(), src = root.appendingPathComponent("Import"), models = root.appendingPathComponent("Models")
        defer { try? fm.removeItem(at: root) }
        try makeSplitPackage(src)
        for old in ["qasr06am/dec_14-28.mlmodelc/weights/weight.bin", "qasr06am/dec_0-14.mlmodelc/weights/old.bin", "coreml-4b-am/embed.f16"] {
            let url = models.appendingPathComponent(old)
            try fm.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try Data("old".utf8).write(to: url)
        }
        let weight = src.appendingPathComponent("qasr06am/dec_0-14.mlmodelc/weights/weight.bin")
        try Data("a".utf8).write(to: weight)
        #expect(try LocalInstall.prepare(from: src, to: models) == ["qasr06am/dec_0-14.mlmodelc/weights/weight.bin"])
        #expect(fm.fileExists(atPath: models.appendingPathComponent("qasr06am/dec_14-28.mlmodelc").path), "not before the new version is complete")
        try Data("abc".utf8).write(to: weight)
        #expect(try LocalInstall.prepare(from: src, to: models) == [])
        #expect(!fm.fileExists(atPath: models.appendingPathComponent("qasr06am/dec_14-28.mlmodelc").path))
        #expect(LocalInstall.problem(models, [LocalInstall.asr]) == nil)
        #expect(fm.fileExists(atPath: models.appendingPathComponent("coreml-4b-am/embed.f16").path), "a part the install does not bring is not touched")
    }

    /// H3: a file is hashed once per size and modification time. Same bytes count and time, different content: the
    /// stamp answers (so a launch does not re-hash GB); a new time makes it hash again and find the change.
    @Test func aVerifiedFileIsNotHashedAgain() throws {
        let fm = FileManager.default, dir = scratchDirectory()
        defer { try? fm.removeItem(at: dir) }
        try makeSplitPackage(dir)
        let weight = dir.appendingPathComponent("qasr06am/dec_14-21.mlmodelc/weights/weight.bin")
        let time = Date(timeIntervalSince1970: 1_700_000_000)  // whole seconds: setting a Date back can lose precision
        try fm.setAttributes([.modificationDate: time], ofItemAtPath: weight.path)
        #expect(LocalInstall.problem(dir, [LocalInstall.asr]) == nil)
        try Data("abd".utf8).write(to: weight)
        try fm.setAttributes([.modificationDate: time], ofItemAtPath: weight.path)
        #expect(LocalInstall.problem(dir, [LocalInstall.asr]) == nil, "the stamp answered")
        try fm.setAttributes([.modificationDate: time.addingTimeInterval(1)], ofItemAtPath: weight.path)
        #expect(LocalInstall.problem(dir, [LocalInstall.asr]) != nil)
    }
}
extension LocalEnginesTests {
    /// P0 UI: an install from Import says how far it is while it runs, then what it left: the ASR installed and not
    /// loaded, the 4B (not in this set) not installed.
    @Test func anImportSaysHowFarItIsThenWhatItInstalled() throws {
        let fm = FileManager.default, root = scratchDirectory(), models = root.appendingPathComponent("Models"), src = root.appendingPathComponent("Import")
        defer { try? fm.removeItem(at: root) }
        try makeSplitPackage(src)
        final class Seen: @unchecked Sendable { let lock = NSLock(); var asr: [LocalReadiness.Model] = [] }
        let seen = Seen()
        LocalEngines.readinessChanged = { r in seen.lock.withLock { seen.asr.append(r.asr) } }
        LocalInstall.register(models: models, incoming: src)
        defer { LocalEngines.readinessChanged = nil; LocalEngines.factory = nil; LocalEngines.prepare = nil }
        #expect(LocalEngines.readiness.asr == .notInstalled)
        #expect(LocalEngines.prepare?(AppSettings().speech) == true)  // engine not local: the install's end loads nothing
        for _ in 0..<200 where LocalEngines.readiness.asr != .released(.idle) { Thread.sleep(forTimeInterval: 0.01) }
        #expect(LocalEngines.readiness.asr == .released(.idle) && LocalEngines.readiness.cleanup == .notInstalled)
        let shares = seen.lock.withLock { seen.asr }.compactMap { if case .installing(let share) = $0 { share } else { nil } }
        #expect(!shares.isEmpty && shares == shares.sorted() && shares.last == 1, "\(shares)")
    }

    /// P0 LOAD: a load that fails says when a request may load again: at once after the first failure, after the
    /// backoff from the second on; a request inside the wait keeps that time.
    @Test func aFailedLoadSaysWhenItLoadsAgain() throws {
        let dir = scratchDirectory(), t = Date(timeIntervalSince1970: 1_700_000_000)
        defer { try? FileManager.default.removeItem(at: dir) }
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))  // passes the shape check, fails in Core ML
        let cache = LocalInstall.Cache()
        cache.now = { t }
        func retryAt() -> Date?? { if case .failed(_, let at) = LocalEngines.readiness.asr { at } else { nil } }
        #expect(throws: (any Error).self) { try cache.models(folder: dir, cleanup: false) }
        #expect(retryAt() == .some(nil))
        #expect(throws: (any Error).self) { try cache.models(folder: dir, cleanup: false) }
        #expect(retryAt() == t + 15)
        #expect(throws: (any Error).self) { try cache.models(folder: dir, cleanup: false) }
        #expect(retryAt() == t + 15, "inside the wait")
    }

    /// An app ended while the 4B loads (over the memory limit of a phone nobody tested) must not load it again at every
    /// launch. One such load may be the user closing the app during a long first compile, so it is tried again; after
    /// two, the launch leaves the 4B out until Try again.
    @Test func aLaunchAfterTwoKilled4BLoadsLeavesItOut() throws {
        let fm = FileManager.default, dir = scratchDirectory(), clean = dir.appendingPathComponent("coreml-4b-am")
        defer {
            try? fm.removeItem(at: dir)
            LocalEngines.factory = nil; LocalEngines.prepare = nil; LocalEngines.forgetFailures = nil; LocalEngines.relieveMemory = nil
            LocalEngines.update { $0 = LocalReadiness() }
        }
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))
        for i in 0..<6 {
            let d = clean.appendingPathComponent("dec_\(i).mlmodelc")
            try fm.createDirectory(at: d.appendingPathComponent("weights"), withIntermediateDirectories: true)
            for f in ["coremldata.bin", "model.mil"] { try Data([1]).write(to: d.appendingPathComponent(f)) }
        }
        try Data([1]).write(to: clean.appendingPathComponent("embed.f16"))
        try Data([1]).write(to: dir.appendingPathComponent("q4b.gguf"))
        func launch(killed: Int) throws -> LocalReadiness.Model {
            try "\(killed)".write(to: LocalInstall.loadMark(dir), atomically: true, encoding: .utf8)
            LocalInstall.register(models: dir)
            return LocalEngines.readiness.cleanup
        }
        #expect(try launch(killed: 1) == .released(.idle))
        let left = try launch(killed: 2)
        #expect(left.logKey == "failed" && left.reason?.contains("ended during") == true)
        #expect(LocalModelStatus.action(LocalEngines.readiness) == L("Try again"))
        LocalEngines.forgetFailures?()  // Try again
        #expect(LocalInstall.killedLoads(dir) == nil && LocalInstall.unfinishedLoads(dir) == 0)
    }

    /// A larger 4B installed by a build and a launch that could hold it: with little memory it is not this build's 4B, so
    /// it is left out and offered as not installed. The accepted small one replaces it and starts its own count of ended loads.
    @Test func a4BInstalledWithMoreMemoryIsLeftOutWithLittle() async throws {
        let fm = FileManager.default, root = scratchDirectory(), models = root.appendingPathComponent("Models"), src = root.appendingPathComponent("Small")
        defer {
            LocalEngines.littleMemory = false
            LocalEngines.factory = nil; LocalEngines.prepare = nil; LocalEngines.forgetFailures = nil; LocalEngines.relieveMemory = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? fm.removeItem(at: root)
        }
        func pack(_ dir: URL, embed: String) throws -> ModelsFixture {
            try makeSplitPackage(dir)
            try makeCleanupPackage(dir)
            try Data(embed.utf8).write(to: dir.appendingPathComponent("coreml-4b-am/embed.f16"))
            var files: [String: Data] = [:]
            for case let p as String in fm.enumerator(atPath: dir.path)! where p != "manifest.json" {
                if let data = fm.contents(atPath: dir.appendingPathComponent(p).path) { files[p] = data }
            }
            let fixture = try makeModelsFixture(root.appendingPathComponent(embed), files: files)
            try ModelCatalog.manifest(fixture.catalog.files).write(to: dir.appendingPathComponent("manifest.json"))
            return fixture
        }
        let full = try pack(models, embed: "full"), small = try pack(src, embed: "small")
        func launch(_ build: ModelsFixture, little: Bool) throws -> ModelDownloader {
            LocalEngines.littleMemory = little
            let configuration = URLSessionConfiguration.ephemeral
            configuration.protocolClasses = [ChunkServer.self]
            let downloader = try #require(ModelDownloader.forBuild(catalog: build.catalogData, baseURL: build.base.absoluteString,
                                                                   models: models, root: root.appendingPathComponent("staging"), configuration: configuration,
                                                                   freeBytes: unlimitedFreeBytes))
            LocalInstall.register(models: models, downloaded: downloader.readyFolder, refused: { ModelDownloader.refusedCleanup(in: models, catalog: build.catalogData) })
            return downloader
        }
        try launch(full, little: false).invalidate()
        #expect(LocalEngines.readiness.cleanup == .released(.idle))
        // Builds that list no 4B, or cannot download, leave it out too; the matching 4B needs no download address.
        let ownCatalog = full.catalogData
        LocalEngines.littleMemory = true
        let recognition = try makeModelsFixture(root.appendingPathComponent("recognition"), files: ["qasr06am/config.json": Data("{}".utf8)])
        for catalog in [nil, Data("{".utf8), recognition.catalogData] {
            #expect(ModelDownloader.forBuild(catalog: catalog, baseURL: nil, models: models) == nil)
            LocalInstall.register(models: models, refused: { ModelDownloader.refusedCleanup(in: models, catalog: catalog) })
            #expect(LocalEngines.readiness == LocalReadiness(asr: .released(.idle), cleanup: .notInstalled))
        }
        LocalInstall.register(models: models, refused: { ModelDownloader.refusedCleanup(in: models, catalog: ownCatalog) })
        #expect(LocalEngines.readiness.cleanup == .released(.idle))
        let downloader = try launch(small, little: true)
        #expect(LocalEngines.readiness == LocalReadiness(asr: .released(.idle), cleanup: .notInstalled), "the recognition stays")
        #expect(downloader.catalog.isInstalled(in: models) && downloader.snapshot.cleanupBytes > 0, "so the small one is offered")
        #expect(small.site.requests.isEmpty)

        try "2".write(to: LocalInstall.loadMark(models), atomically: true, encoding: .utf8)
        #expect(downloader.addCleanup())
        await waitFor(downloader) { $0.phase == .ready }
        downloader.invalidate()
        _ = LocalEngines.prepare?(AppSettings().speech)
        await waitUntil(seconds: 5) { LocalEngines.readiness.cleanup == .released(.idle) }
        #expect(LocalEngines.readiness.cleanup == .released(.idle) && LocalInstall.unfinishedLoads(models) == 0)
        #expect(fm.contents(atPath: models.appendingPathComponent("coreml-4b-am/embed.f16").path) == Data("small".utf8))
        try launch(small, little: true).invalidate()
        #expect(LocalEngines.readiness.cleanup == .released(.idle), "the small one may load")
    }

    /// The same on real models: the 4B a launch with more memory loaded is never loaded by one with little, whose
    /// recognition works.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func withLittleMemoryTheFull4BIsNeverLoaded() async throws {
        let staged = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let mark = LocalInstall.loadMark(staged)
        defer {
            LocalEngines.littleMemory = false
            LocalEngines.update { $0 = LocalReadiness() }
            try? FileManager.default.removeItem(at: mark)
        }
        for little in [false, true] {
            LocalEngines.littleMemory = little
            let cache = LocalInstall.Cache(refused: { little ? .notInstalled : nil })
            let models = try cache.models(folder: staged, cleanup: true)
            for _ in 0..<12000 where LocalEngines.readiness.cleanup == .loading || cache.loadInFlight { try await Task.sleep(nanoseconds: 5_000_000) }
            #expect(LocalEngines.readiness.asr == .ready && LocalEngines.readiness.cleanup == (little ? .notInstalled : .ready))
            #expect(models.cleans == !little)
            #expect(LocalInstall.unfinishedLoads(staged) == 0)
        }
    }

    /// The same on real models: a load marks itself while it runs and clears the mark when it returns, and a mark of two
    /// keeps the 4B out while recognition loads.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func a4BLoadIsMarkedWhileItRuns() async throws {
        let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!), mark = LocalInstall.loadMark(folder)
        defer { try? FileManager.default.removeItem(at: mark) }
        try "2".write(to: mark, atomically: true, encoding: .utf8)
        let cache = LocalInstall.Cache()
        _ = try cache.models(folder: folder, cleanup: true)
        #expect(LocalEngines.readiness.asr == .ready && LocalEngines.readiness.cleanup.logKey == "failed" && !cache.loadInFlight)
        try "1".write(to: mark, atomically: true, encoding: .utf8)
        _ = try cache.models(folder: folder, cleanup: true)
        var most = 0
        for _ in 0..<12000 where LocalEngines.readiness.cleanup == .loading || cache.loadInFlight {
            most = max(most, LocalInstall.unfinishedLoads(folder))
            try await Task.sleep(nanoseconds: 5_000_000)
        }
        #expect(most == 2 && LocalEngines.readiness.cleanup == .ready)
        #expect(LocalInstall.unfinishedLoads(folder) == 0, "a load that returned leaves no mark")
    }

    /// Little memory, on real models: the recognition and the 4B are never in memory together. The 4B is tried once and
    /// leaves; a take's clean-up brings it in; the end of the take brings the recognition back, and the next recording is
    /// heard whole. A 4B that ended the app in a take counts until a take ends. One that fails to load in a take leaves
    /// the recognised text and the recognition working. When the storage is full, it loads again only after 2 GB are freed.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["VOXT_STAGED"] != nil))
    func withLittleMemoryTheModelsTakeTurns() async throws {
        let fm = FileManager.default, staged = URL(fileURLWithPath: ProcessInfo.processInfo.environment["VOXT_STAGED"]!)
        let folder = scratchDirectory(), four = folder.appendingPathComponent(LocalInstall.cleanFolder)
        for name in try fm.contentsOfDirectory(atPath: staged.path) where !name.hasPrefix(".") {
            try fm.createSymbolicLink(at: folder.appendingPathComponent(name), withDestinationURL: staged.appendingPathComponent(name).resolvingSymlinksInPath())
        }
        LocalEngines.littleMemory = true
        try "1".write(to: LocalInstall.loadMark(folder), atomically: true, encoding: .utf8)  // ended in a take before
        LocalInstall.register(models: folder)
        defer {
            LocalEngines.littleMemory = false
            LocalEngines.factory = nil; LocalEngines.prepare = nil; LocalEngines.forgetFailures = nil; LocalEngines.relieveMemory = nil
            LocalEngines.update { $0 = LocalReadiness() }
            try? fm.removeItem(at: folder)
        }
        var settings = AppSettings()
        settings.speech.engine = .local
        settings.speech.localCleanup = true
        let speech = settings.speech, chosen = settings
        let models = (try await LocalEngines.shared(speech).value.speech as! LocalSpeechEngine).models
        func inMemory() async throws -> [Bool] { try await models.run { [models.asr != nil, models.clean != nil] } }
        for _ in 0..<12000 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(LocalEngines.readiness.asr == .ready && LocalEngines.readiness.cleanup == .ready)
        #expect(try await inMemory() == [true, false], "tried, then gone")
        #expect(LocalInstall.unfinishedLoads(folder) == 1, "the try does not clear a take that ended the app")

        let request = [CoreMessage(role: "system", content: "Repeat the input."), CoreMessage(role: "user", content: "<input>one two</input>")]
        let loaded = try await LocalEngines.shared(speech).value
        let memory = LocalEngines.availableMemory
        defer { LocalEngines.availableMemory = memory }
        nonisolated(unsafe) var waits = 0  // on the models' queue
        LocalEngines.availableMemory = { waits += 1; return 0 }
        #expect(try await loaded.cleanup?.answer(request).finishReason != nil)
        #expect(try await inMemory() == [false, true])
        #expect(waits == 1, "the 4B loads once the recognition's memory is back")
        #expect(LocalInstall.unfinishedLoads(folder) == 2)
        let core = RoutingCore()
        _ = try await LocalSwitchCore(base: core, settings: { chosen }).process(
            ProcessRequest(task: "transcribe", text: "one two", mainLanguage: "en", feature: CoreFeature(cleanup: true), provider: CoreProvider(preset: "custom")))
        #expect(core.answers.count == 1, "the 4B was asked")
        #expect(try await inMemory() == [true, false], "the recognition is back before the next press")
        #expect(waits == 2, "the recognition loads once the 4B's memory is back")
        #expect(LocalInstall.unfinishedLoads(folder) == 0, "a take ended")

        // pressed while the 4B is in memory: the recording waits for the recognition and loses nothing
        _ = try await loaded.cleanup?.answer(request)
        let stream = LocalStream(models: models, cleanup: true)
        for _ in 0..<25 { try await stream.append(ArraySlice([Float](repeating: 0, count: 3200))) }
        _ = try? await stream.finish()
        #expect(try await models.run { stream.live.samples.count } == 80000)
        #expect(try await inMemory() == [true, false])

        let storage = (LocalEngines.freeStorage, LocalEngines.purgeableStorage)
        LocalEngines.freeStorage = { 300 << 20 }
        LocalEngines.purgeableStorage = { nil }
        defer { (LocalEngines.freeStorage, LocalEngines.purgeableStorage) = storage }
        let away = folder.appendingPathComponent("away")
        try fm.moveItem(at: four, to: away)  // its next load fails
        #expect(try await loaded.cleanup?.answer(request).text.isEmpty == true)
        loaded.ended?()
        #expect(try await inMemory() == [true, false] && !models.cleans)
        #expect(LocalInstall.unfinishedLoads(folder) == 0)

        try fm.moveItem(at: away, to: four)
        func nextRecording() async throws -> LocalReadiness.Model {
            _ = try await LocalEngines.shared(speech).value
            return LocalEngines.readiness.cleanup
        }
        for free in [300 << 20, 1536 << 20] as [Int64] {
            LocalEngines.freeStorage = { free }
            let state = try await nextRecording()
            #expect(PackageProblem(state.reason ?? "") == .noSpace, "\(free >> 20) MB free: \(state)")
        }
        LocalEngines.freeStorage = { (300 << 20) + (2 << 30) }
        #expect(try await nextRecording() == .loading)
        for _ in 0..<12000 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
        #expect(LocalEngines.readiness.cleanup == .ready)

        // the recognition fails to come back on a full phone: the rest of the take does not try again, nor do the next
        // recordings until 2 GB are freed
        #expect(try await LocalEngines.shared(speech).value.cleanup?.answer(request).finishReason != nil)
        #expect(try await inMemory() == [false, true])
        LocalEngines.freeStorage = { 300 << 20 }
        let ears = folder.appendingPathComponent(LocalInstall.asr)
        try fm.moveItem(at: ears, to: away)
        await #expect(throws: LocalEngineError.self) { try await models.run { _ = try models.recognizer() } }
        try fm.moveItem(at: away, to: ears)
        await #expect(throws: LocalEngineError.self) { try await models.run { _ = try models.recognizer() } }
        LocalEngines.freeStorage = { 1536 << 20 }
        await #expect(throws: LocalEngineError.self) { try await LocalEngines.shared(speech).value }
        #expect(PackageProblem(LocalEngines.readiness.asr.reason ?? "") == .noSpace, "\(LocalEngines.readiness.asr)")
        LocalEngines.freeStorage = { (300 << 20) + (2 << 30) }
        let back = (try await LocalEngines.shared(speech).value.speech as! LocalSpeechEngine).models
        #expect(LocalEngines.readiness.asr == .ready && back !== models)
        for _ in 0..<12000 where LocalEngines.readiness.cleanup == .loading { try await Task.sleep(nanoseconds: 50_000_000) }
    }

    /// Device 12-21: a compile that runs out of storage still leaves ~1.3 GB of system data outside the app, and retries
    /// on a full phone filled it by ~100 GB over days. After a noSpace failure no request loads again, whatever the
    /// time, until free storage has grown by 2 GB or Try again; other failures keep their backoff.
    @Test func aLoadThatRanOutOfStorageWaitsForSpace() throws {
        let dir = scratchDirectory(), t = Date(timeIntervalSince1970: 1_700_000_000)
        let storage = (LocalEngines.freeStorage, LocalEngines.purgeableStorage)
        defer { try? FileManager.default.removeItem(at: dir); (LocalEngines.freeStorage, LocalEngines.purgeableStorage) = storage }
        LocalEngines.purgeableStorage = { nil }
        try makeASRPackage(dir.appendingPathComponent("qasr06am"))  // passes the shape check, fails in Core ML
        let cache = LocalInstall.Cache()
        cache.now = { t }
        func problem() -> PackageProblem { PackageProblem(LocalEngines.readiness.asr.reason ?? "") }
        func load(free: Int64?, at: Date) -> PackageProblem {
            LocalEngines.freeStorage = { free }
            cache.now = { at }
            #expect(throws: (any Error).self) { try cache.models(folder: dir, cleanup: false) }
            return problem()
        }
        #expect(load(free: 300 << 20, at: t) == .noSpace)
        #expect(LocalEngines.readiness.asr == .failed(LocalEngines.readiness.asr.reason!, retryAt: nil), "no set time")
        #expect(load(free: 1536 << 20, at: t + 3600) == .noSpace)
        #expect(LocalEngines.readiness.asr.reason?.contains("300 MB free") == true, "not loaded: not what it lacks more")
        #expect(load(free: 4 << 30, at: t + 3600) == .loadFailed, "2 GB more, enough for its compile: loaded")
        #expect(load(free: 300 << 20, at: t + 7200) == .noSpace)
        cache.forgetFailures()  // Try again
        #expect(load(free: 1536 << 20, at: t + 7200) == .noSpace)
        #expect(LocalEngines.readiness.asr.reason?.contains("1536 MB free") == true, "loaded again")
        cache.forgetFailures()
        #expect(load(free: 300 << 20, at: t + 7200) == .noSpace)
        #expect(load(free: nil, at: t + 9000) == .loadFailed, "free storage unreadable: the backoff applies, so the wait ends")
    }
}
extension LocalEnginesTests {
    /// Test phone 12-21: Core ML's compile cache reached 7.68 GB, a full copy for each Models path a reinstall moved the
    /// app's container to, never evicted. A launch deletes it when the path or the OS build changed, and keeps it when
    /// both are the same or no launch recorded them, so an ordinary launch compiles nothing again.
    @Test func aLaunchClearsTheCompileCacheOnlyWhenItCannotMatch() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), cache = dir.appendingPathComponent("e5bundlecache")
        let suite = "voxt.tests.\(UUID().uuidString)", defaults = try #require(UserDefaults(suiteName: suite))
        let events = EventStream(url: dir.appendingPathComponent("events-app.jsonl"))
        defer { try? fm.removeItem(at: dir); defaults.removePersistentDomain(forName: suite) }
        func fill() throws {
            try fm.createDirectory(at: cache.appendingPathComponent("25C56/key"), withIntermediateDirectories: true)
            try Data(count: 3 << 20).write(to: cache.appendingPathComponent("25C56/key/config.bundle"))
        }
        func launch(_ path: String, _ build: String) -> Bool {
            LocalInstall.checkCompileCache(models: URL(fileURLWithPath: path), cache: cache, defaults: defaults, osBuild: build, events: events)
            return fm.fileExists(atPath: cache.path)
        }
        try fill()
        #expect(launch("/a/Documents/Models", "Build 1"), "no launch recorded: a delete would make the same path compile again")
        #expect(launch("/a/Documents/Models", "Build 1"), "same path and build: the entries still match")
        #expect(!launch("/a/Documents/Models", "Build 2"), "OS updated")
        // A new launch treats any cache still being removed as a leftover from a killed process.
        // Finish this normal cleanup before simulating the next launch.
        try await require { ((try? String(contentsOf: events.url, encoding: .utf8)) ?? "").split(separator: "\n").count == 1 }
        try fill()
        #expect(!launch("/b/Documents/Models", "Build 2"), "the container moved")
        try await require { ((try? String(contentsOf: events.url, encoding: .utf8)) ?? "").split(separator: "\n").count == 2 }
        let lines = try String(contentsOf: events.url, encoding: .utf8).split(separator: "\n").map { try JSONSerialization.jsonObject(with: Data($0.utf8)) as! [String: Any] }
        #expect(Set(lines.compactMap { $0["why"] as? String }) == ["os_updated", "models_moved"], "each delete logs in the background")
        #expect(lines.allSatisfy { $0["e"] as? String == "compile_cache_cleared" && $0["freed_mb"] as? Int == 3 })
    }

    /// The launch check keys the cache on the OS build id, not the localized version string, so a language change does
    /// not read as an OS update.
    @Test func theCompileCacheCheckKeysOnTheBuildID() throws {
        let suite = "voxt.tests.\(UUID().uuidString)", defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        LocalInstall.checkCompileCache(models: URL(fileURLWithPath: "/a/Documents/Models"), cache: nil, defaults: defaults, events: nil)
        let build = try #require(defaults.string(forKey: "compileCache.osBuild"))
        #expect(build.range(of: "^[0-9]+[A-Z][0-9]+[a-z]?$", options: .regularExpression) != nil, "\(build)")
    }

    /// A launch runs the clear on the main thread and the cache can hold gigabytes: the cache leaves its place at once and
    /// is deleted in the background. What an earlier delete left when the app was killed goes at the next launch, also when
    /// that launch clears nothing (review 9: gigabytes could stay for good).
    @Test func theCompileCacheIsDeletedInTheBackground() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), cache = dir.appendingPathComponent("e5bundlecache")
        let aside = dir.appendingPathComponent("e5bundlecache.deleting"), events = EventStream(url: dir.appendingPathComponent("events-app.jsonl"))
        defer { try? fm.removeItem(at: dir) }
        try fm.createDirectory(at: cache.appendingPathComponent("25C56/key"), withIntermediateDirectories: true)
        LocalInstall.clearCompileCache(cache, why: "test", events: events)
        #expect(!fm.fileExists(atPath: cache.path), "moved aside at once")
        try await require { fm.fileExists(atPath: events.url.path) }
        #expect(try fm.contentsOfDirectory(atPath: aside.path).isEmpty, "the moved cache is gone")

        let suite = "voxt.tests.\(UUID().uuidString)", defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let models = URL(fileURLWithPath: "/a/Documents/Models")
        LocalInstall.checkCompileCache(models: models, cache: nil, defaults: defaults, osBuild: "25C56", events: nil)
        try fm.createDirectory(at: aside.appendingPathComponent("killed/25C56"), withIntermediateDirectories: true)
        LocalInstall.checkCompileCache(models: models, cache: cache, defaults: defaults, osBuild: "25C56", events: events)
        try await require { try! fm.contentsOfDirectory(atPath: aside.path).isEmpty }
    }

    /// Device 12-21: three interrupted compiles left 477 MB of half-written `*.tmp.<pid>_<n>.bundle` folders in the cache,
    /// which nothing reads or deletes. A launch deletes them, sparing finished entries and this process's own compiles.
    @Test func aLaunchDeletesHalfFinishedCompiles() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), cache = dir.appendingPathComponent("e5bundlecache")
        let suite = "voxt.tests.\(UUID().uuidString)", defaults = try #require(UserDefaults(suiteName: suite))
        let events = EventStream(url: dir.appendingPathComponent("events-app.jsonl"))
        defer { try? fm.removeItem(at: dir); defaults.removePersistentDomain(forName: suite) }
        let key = cache.appendingPathComponent("25C56/key"), pid = ProcessInfo.processInfo.processIdentifier
        let done = key.appendingPathComponent("model.bundle"), killed = key.appendingPathComponent("model.tmp.123_1.bundle")
        let mine = key.appendingPathComponent("model.tmp.\(pid)_1.bundle")
        for folder in [done, killed, mine] { try fm.createDirectory(at: folder, withIntermediateDirectories: true) }
        try Data(count: 3 << 20).write(to: killed.appendingPathComponent("weights"))
        LocalInstall.checkCompileCache(models: URL(fileURLWithPath: "/a/Documents/Models"), cache: cache, defaults: defaults, osBuild: "25C56", events: events)
        try await require { fm.fileExists(atPath: events.url.path) }
        #expect(!fm.fileExists(atPath: killed.path))
        #expect(fm.fileExists(atPath: done.path) && fm.fileExists(atPath: mine.path))
        let line = try JSONSerialization.jsonObject(with: Data(contentsOf: events.url)) as! [String: Any]
        #expect(line["e"] as? String == "compile_cache_cleared" && line["why"] as? String == "tmp_leftovers" && line["freed_mb"] as? Int == 3)
        try? fm.removeItem(at: events.url)
        LocalInstall.checkCompileCache(models: URL(fileURLWithPath: "/a/Documents/Models"), cache: cache, defaults: defaults, osBuild: "25C56", events: events)
        try await Task.sleep(for: .milliseconds(200))
        #expect(!fm.fileExists(atPath: events.url.path), "nothing found: nothing logged")
    }

    /// A reinstalled pack moves in files with new inodes, so the cache's entries for the files they replaced can never
    /// match again: the install's end deletes the cache while nothing is loaded. A part added replaces nothing: on a phone
    /// (12-21) adding the 4B cost the next launch its valid cache, and both models compiled again for three minutes.
    @Test(arguments: [true, false]) func onlyAnInstallThatReplacesAPartClearsTheCompileCache(replaces: Bool) throws {
        let fm = FileManager.default, root = scratchDirectory(), models = root.appendingPathComponent("Models"), src = root.appendingPathComponent("Import")
        let cache = root.appendingPathComponent("e5bundlecache")
        defer { try? fm.removeItem(at: root) }
        try makeSplitPackage(src)
        if replaces { try makeSplitPackage(models) }
        try fm.createDirectory(at: cache.appendingPathComponent("25C56/key"), withIntermediateDirectories: true)
        LocalInstall.register(models: models, incoming: src, compileCache: cache)
        defer { LocalEngines.factory = nil; LocalEngines.prepare = nil }
        #expect(LocalEngines.prepare?(AppSettings().speech) == true)  // engine not local: the install's end loads nothing
        for _ in 0..<200 where LocalEngines.readiness.asr != .released(.idle) || LocalInstall.release(models, LocalInstall.asr).isEmpty {
            Thread.sleep(forTimeInterval: 0.01)
        }
        #expect(LocalEngines.readiness.asr == .released(.idle))
        #expect(fm.fileExists(atPath: cache.path) != replaces)
    }

    /// An install that ends while a model is loaded or loading (an update downloaded during use) cannot delete the
    /// cache: it forgets the launch check's Models path instead, so the next launch deletes it.
    @Test func anInstallDuringUseLeavesTheCompileCacheToTheNextLaunch() async throws {
        let fm = FileManager.default, dir = scratchDirectory(), cache = dir.appendingPathComponent("e5bundlecache")
        let suite = "voxt.tests.\(UUID().uuidString)", defaults = try #require(UserDefaults(suiteName: suite))
        let events = EventStream(url: dir.appendingPathComponent("events-app.jsonl"))
        defer { try? fm.removeItem(at: dir); defaults.removePersistentDomain(forName: suite) }
        let models = URL(fileURLWithPath: "/a/Documents/Models")
        LocalInstall.checkCompileCache(models: models, cache: cache, defaults: defaults, osBuild: "25C56", events: nil)
        try fm.createDirectory(at: cache.appendingPathComponent("25C56/key"), withIntermediateDirectories: true)
        let inUse = LocalInstall.Cache()
        inUse.loadInFlight = true
        LocalInstall.clearAfterInstall(cache, cache: inUse, defaults: defaults, events: events)
        #expect(fm.fileExists(atPath: cache.path), "a model in use may hold its entries")
        LocalInstall.checkCompileCache(models: models, cache: cache, defaults: defaults, osBuild: "25C56", events: events)
        #expect(!fm.fileExists(atPath: cache.path), "the next launch deletes it")
        try await require { ((try? String(contentsOf: events.url, encoding: .utf8)) ?? "").contains("compile_cache_cleared") }
        #expect(try String(contentsOf: events.url, encoding: .utf8).split(separator: "\n").contains { $0.contains("compile_cache_cleared") && $0.contains("\"pack_installed\"") })
        #expect(try String(contentsOf: events.url, encoding: .utf8).contains("compile_cache_kept"))
    }
}

#endif
