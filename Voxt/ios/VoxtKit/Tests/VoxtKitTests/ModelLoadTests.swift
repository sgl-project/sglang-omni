import Foundation
import Testing
@testable import VoxtKit
@testable import VoxtUI
#if canImport(VoxtLocal)
@testable import VoxtLocal
#endif

extension LocalEnginesTests {
    private struct Broken: Error {}

    /// A phone with this much storage (MB), its own record of compiled models and an empty compile cache.
    private final class Phone: @unchecked Sendable {
        let suite = "voxt.tests.\(UUID().uuidString)", cache = scratchDirectory()
        private let old = (LocalEngines.freeStorage, LocalEngines.purgeableStorage, ModelLoad.defaults, ModelLoad.caches, ModelLoad.pause, ModelLoad.again, ModelLoad.claim)
        private let lock = NSLock()
        private var _free: Int64, claims: [(file: Int32, free: Int64)] = []
        /// What iOS deletes (MB) each time something takes the free storage down to 1 GB.
        var purges: Int64 = 0
        /// iOS makes this much room once the free storage was read `reads` more times.
        var later: (reads: Int, free: Int64)?
        var free: Int64 {
            get {
                lock.withLock {
                    var s = stat()
                    claims.removeAll { claim in  // a closed file gives its storage back
                        guard fstat(claim.file, &s) != 0 || s.st_nlink != 0 else { return false }
                        _free += claim.free
                        return true
                    }
                    if let l = later { if l.reads == 0 { (_free, later) = (l.free, nil) } else { later?.reads -= 1 } }
                    return _free
                }
            }
            set { lock.withLock { _free = newValue } }
        }

        init(free: Int64, withPurgeable: Int64) {
            _free = free
            LocalEngines.purgeableStorage = { withPurgeable << 20 }
            (ModelLoad.defaults, ModelLoad.caches, ModelLoad.pause) = (UserDefaults(suiteName: suite)!, [cache], 0.01)
            LocalEngines.freeStorage = { [unowned self] in self.free << 20 }
            ModelLoad.claim = { [unowned self] file, bytes in
                self.lock.withLock { self.claims.append((file, bytes >> 20)); self._free -= bytes >> 20; if self._free <= 1024 { self._free += self.purges } }
                return true
            }
        }

        func end() {
            (LocalEngines.freeStorage, LocalEngines.purgeableStorage, ModelLoad.defaults, ModelLoad.caches, ModelLoad.pause, ModelLoad.again, ModelLoad.claim) = old
            UserDefaults.standard.removePersistentDomain(forName: suite)
            try? FileManager.default.removeItem(at: cache)
            LocalEngines.update { $0 = LocalReadiness() }
        }
    }

    /// The compile writes into what is free now; the value with purgeable files read 21 GB on an iPhone with 1.9 GB.
    @Test func freeStorageLeavesOutWhatIOSCouldDelete() throws {
        var s = statfs()
        #expect(statfs(NSHomeDirectory(), &s) == 0)
        let now = Int64(s.f_bavail) * Int64(s.f_bsize)
        #expect(abs(try #require(LocalEngines.freeStorage()) - now) < 512 << 20)
    }

    /// A first compile that cannot fit whatever iOS deletes does not start, and the message names the model and what is
    /// missing. One that fits, or a model compiled before, is tried.
    @Test func aCompileThatCannotFitDoesNotStart() throws {
        let phone = Phone(free: 1000, withPurgeable: 3000)
        defer { phone.end() }
        var ran = 0
        let error = #expect(throws: LocalEngineError.self) { try ModelLoad.run(LocalCleanupChoice.qwen3_4B) { ran += 1 } }
        #expect(ran == 0)
        let problem = VoiceSession.problem(core: try #require(error))
        #expect(problem == .noStorage("Qwen3-4B", 2448 << 20))
        #expect(VoiceSession.problem(speech: try #require(error)) == problem)
        let text = L("Not enough free storage to prepare %@. Free up %@ more, then try again.", "Qwen3-4B", LocalSetup.bytes(2448 << 20))
        #expect(problem.message == text)
        #expect(LocalModelStatus.advice(LocalReadiness(asr: .ready, cleanup: .init(problem: "\(error!)"))) == text)
        #expect(VoxtErrorDisplay.message(for: error!.localizedDescription) == text)
        // the user frees what the message asked for: that much is enough for the next try
        #expect(LocalEngines.freeWhenFull(error!) == 1000 << 20, "2 GB more, and then it asks again")

        try ModelLoad.run(LocalCleanupChoice.qwen35_08B) { ran += 1 }
        #expect(ran == 1, "2.8 GB fit")
        ModelLoad.defaults.set(Qwen3ASRANEModelStore.currentInstall, forKey: "modelLoad.compiled.qwen3-4b")
        try ModelLoad.run(LocalCleanupChoice.qwen3_4B) { ran += 1 }
        #expect(ran == 2, "a warm load needs no room")
    }

    /// What each model's compile took on an iPhone, and 2 GB that stay free beside it.
    @Test func eachModelAsksForItsOwnPeakAnd2GB() {
        let models: [any LocalModelChoice] = [LocalRecognitionChoice.qwen3_06B, LocalRecognitionChoice.qwen3_17B, LocalCleanupChoice.qwen35_08B, LocalCleanupChoice.qwen3_4B]
        let peaks: [Int64] = [3200, 3900, 800, 3400]
        #expect(models.map { $0.compileSpace >> 20 } == peaks.map { $0 + 2048 })
    }

    /// Room only in purgeable files: iOS is made to delete them before the first compile, which then starts with all the
    /// room it needs. A compiled model does not wait.
    @Test func iOSMakesRoomBeforeTheCompile() async throws {
        let phone = Phone(free: 2600, withPurgeable: 21000)
        defer { phone.end() }
        phone.purges = 1500
        var free: [Int64] = []
        try ModelLoad.run(LocalCleanupChoice.qwen3_4B) { free.append(phone.free) }
        #expect(free[0] >= 5448, "started with \(free[0]) MB")
        phone.free = 2600
        try await ModelLoad.run(LocalRecognitionChoice.qwen3_17B) { free.append(phone.free) }
        #expect(free[1] >= 5948, "started with \(free[1]) MB")
        phone.free = 2600
        try ModelLoad.run(LocalCleanupChoice.qwen3_4B) { free.append(phone.free) }
        #expect(free[2] == 2600)
    }

    /// The file that makes iOS delete takes real storage, and none once it is closed.
    @Test func theClaimTakesStorage() {
        var path = Array((NSTemporaryDirectory() + "claim.XXXXXX").utf8CString), s = stat()
        let file = mkstemp(&path)
        defer { close(file); unlink(path) }
        #expect(ModelLoad.claim(file, 64 << 20) && fstat(file, &s) == 0 && s.st_blocks * 512 >= 64 << 20)
    }

    /// iOS made room only after the compile had failed: it runs once more, on both paths, and only once.
    @Test func aCompileRunsAgainOnceIOSMadeRoom() async throws {
        let phone = Phone(free: 1900, withPurgeable: 21000)
        defer { phone.end() }
        var runs = 0
        try ModelLoad.run(LocalCleanupChoice.qwen3_4B) {
            runs += 1
            guard runs == 1 else { return }
            phone.later = (5, 10700)
            throw Broken()
        }
        #expect(runs == 2)

        phone.free = 1900
        try await ModelLoad.run(LocalRecognitionChoice.qwen3_17B) {
            runs += 1
            guard runs == 3 else { return }
            phone.free = 10700
            throw Broken()
        }
        #expect(runs == 4)

        phone.free = 700
        #expect(throws: Broken.self, "room, and it failed again: not the storage") {
            try ModelLoad.run(LocalCleanupChoice.qwen35_08B) { runs += 1; phone.free = 10700; throw Broken() }
        }
        #expect(runs == 6)
    }

    /// No room came: one run, and the error says what is missing. An error on a phone with room is passed on at once.
    @Test func aCompileThatGetsNoRoomSaysWhatIsMissing() {
        let phone = Phone(free: 700, withPurgeable: 21000)
        defer { phone.end() }
        var runs = 0
        let error = #expect(throws: LocalEngineError.self) { try ModelLoad.run(LocalRecognitionChoice.qwen3_06B) { runs += 1; throw Broken() } }
        #expect(runs == 1 && error.map { VoiceSession.problem(core: $0) } == .noStorage("Qwen3-ASR 0.6B", (5248 - 700) << 20))
        phone.free = 30000
        #expect(throws: Broken.self) { try ModelLoad.run(LocalRecognitionChoice.qwen3_06B) { runs += 1; throw Broken() } }
        #expect(runs == 2)
    }

    /// iOS threw a compiled model away: once its load takes longer than a warm one, the settings and the keyboard say
    /// that it is prepared again, with the share done. A first compile says what it said before.
    @Test func aModelCompiledAgainSaysSo() {
        let phone = Phone(free: 30000, withPurgeable: 30000), language = UILanguage.current
        defer { phone.end(); UILanguage.current = language }
        UILanguage.current = "zh-Hans"
        ModelLoad.again = 0.05
        LocalEngines.update { $0 = LocalReadiness(asr: .ready, cleanup: .ready) }
        var speech = AppSettings().speech
        speech.engine = .local
        func load(_ seconds: Double) -> LocalReadiness {
            var seen = LocalReadiness()
            try? ModelLoad.run(LocalCleanupChoice.qwen3_4B) {
                Thread.sleep(forTimeInterval: seconds)
                LocalEngines.update { $0.cleanupLoaded = 0.5 }
                seen = LocalEngines.readiness
            }
            return seen
        }
        #expect(!load(0.3).preparingAgain, "a first compile")
        #expect(!load(0).preparingAgain, "a warm load")
        let again = load(0.3)
        #expect(LocalModelStatus.stage(again) == .init(step: 3, text: "正在重新准备模型", fraction: 0.5))
        #expect(LocalModelStatus.waiting(again, speech) == "正在重新准备模型")
        #expect(!LocalEngines.readiness.preparingAgain && LocalEngines.readiness.cleanupLoaded == nil)
    }

    /// Every load leaves the storage before it, whether iOS compiled, how long it took and how it ended.
    @Test func aLoadLeavesItsStorageAndWhetherItCompiled() throws {
        let phone = Phone(free: 6000, withPurgeable: 21000), file = phone.cache.appendingPathExtension("jsonl"), log = TakeLog.shared
        defer { phone.end(); TakeLog.shared = log; try? FileManager.default.removeItem(at: file) }
        TakeLog.shared = TakeLog(file: file, facts: [:])
        try ModelLoad.run(LocalCleanupChoice.qwen3_4B) { try Data("x".utf8).write(to: phone.cache.appendingPathComponent("program")) }
        Thread.sleep(forTimeInterval: 0.05)
        try ModelLoad.run(LocalCleanupChoice.qwen3_4B) {}
        #expect(throws: Broken.self) { try ModelLoad.run(LocalCleanupChoice.qwen3_4B) { throw Broken() } }
        let lines = try String(contentsOf: file, encoding: .utf8).split(separator: "\n")
            .map { try #require(try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
        #expect(lines.map { $0["event"] as? String } == Array(repeating: "load.qwen3-4b", count: 3))
        #expect(lines.map { $0["compiled"] as? Int } == [1, 0, 0] && lines.map { $0["failed"] as? Int } == [0, 0, 1])
        #expect(lines.allSatisfy { $0["freeMB"] as? Int == 6000 && $0["withPurgeableMB"] as? Int == 21000 && $0["ms"] is Int })
    }

    #if canImport(CoreAI)
    /// The 1.7B's own loader too.
    @available(iOS 27.0, macOS 27.0, *)
    @Test func the17BIsWeighedBeforeItsFirstLoad() async {
        let phone = Phone(free: 100, withPurgeable: 200)
        defer { phone.end() }
        let error = await #expect(throws: LocalEngineError.self) {
            try await Qwen3ASRANERuntime().warmLoad(store: Qwen3ASRANEModelStore(rootDirectory: phone.cache))
        }
        #expect(error.flatMap { PackageProblem.shortage("\($0)")?.model } == "Qwen3-ASR 1.7B")
    }
    #endif

    #if canImport(VoxtLocal)
    /// Each loader goes through ModelLoad: on a phone with no room none starts, and each names its own model.
    @Test func everyModelIsWeighedBeforeItsFirstLoad() async {
        let phone = Phone(free: 100, withPurgeable: 200), nowhere = URL(fileURLWithPath: "/nowhere")
        defer { phone.end() }
        func model(_ load: () throws -> Void) -> String? {
            do { try load() } catch { return PackageProblem.shortage("\(error)")?.model }
            return nil
        }
        #expect(model { _ = try LocalModels(asr: nowhere, clean: nil, vocab: "") } == "Qwen3-ASR 0.6B")
        for choice in LocalCleanupChoice.allCases {
            #expect(model { _ = try LocalModels.cleanup(nowhere.appendingPathComponent(choice.folder), vocab: "") } == choice.name)
        }
    }

    /// A recording made while its recognition is compiled again waits for it and is recognised.
    @Test func aRecordingDuringACompileIsRecognised() async throws {
        let phone = Phone(free: 30000, withPurgeable: 30000)
        defer { phone.end() }
        ModelLoad.again = 0.05
        let calls = StagedModels.OutsideCalls(), compiled = AsyncStream<Void>.makeStream()
        let outside = OutsideRecognition(engine: calls, load: {
            // the first load is quick; the one after it lasts until the test ends it
            try await ModelLoad.run(LocalRecognitionChoice.qwen3_17B) { if calls.all.contains("load") { for await _ in compiled.stream { break } } }
            calls.add("load")
        }, unload: { calls.add("unload") })
        let models = try LocalModels(outside: outside, vocab: "/nowhere", takesTurns: true)
        Thread.detachNewThread { _ = try? models.prepare(URL(fileURLWithPath: "/nowhere")) { false } }  // it fails, and the recognition comes back
        await waitUntil { LocalEngines.readiness.preparingAgain }
        #expect(LocalEngines.readiness.preparingAgain && calls.all == ["load", "unload"])
        async let heard = OutsideSpeechEngine(models: models, outside: outside).transcribe(SpeechInput(recording: Recording(samples: [0]), language: nil, terms: []))
        compiled.continuation.yield()
        let text = try await heard
        #expect(text == "one two" && calls.all == ["load", "unload", "load", "transcribe"])
    }
    #endif
}
