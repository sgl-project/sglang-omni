import Foundation
import Testing
@testable import VoxtKit

extension LocalEnginesTests {
    /// A dictation leaves one line that names its models, their frameworks and the memory mode, with every phase
    /// measured and none of its text; what a model did during it is on that line, and between dictations on its own.
    @MainActor @Test func aDictationLeavesOneMeasuredLine() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { TakeLog.shared = nil; try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("dictations.jsonl"), log = TakeLog(file: file, facts: ["commit": "abc"])
        TakeLog.shared = log
        var settings = AppSettings()
        settings.speech.engine = .local
        settings.speech.localRecognition = .qwen3_17B
        settings.speech.localMemory = .turns
        let chosen = settings
        let env = SessionEnvironment(core: FakeCore(), recorder: FakeRecorder(), keys: MemoryKeyStore(), history: HistoryStore(directory: dir),
                                     speech: { _, _ in FakeSpeech("a private sentence") }, microphoneAllowed: { true })
        let session = VoiceSession(environment: env, settings: { chosen })
        await session.start()
        log.event("cleanup.turn", ["loadMs": 7])
        session.stop()
        await session.settled()
        #expect(session.state == .done)
        log.event("recognition.load", ["ms": 3])
        await session.start()
        session.cancel()
        await session.settled()

        let text = try String(contentsOf: file, encoding: .utf8)
        #expect(!text.contains("private"))
        let lines = try text.split(separator: "\n").map { try #require(try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
        #expect(lines.count == 3)
        let take = lines[0]
        for (key, value) in ["asr": "Qwen3-ASR 1.7B", "asrFramework": "Core ML encoder + Core AI decoder", "cleanup": "Qwen3-4B", "cleanupFramework": "Core ML",
                             "memoryMode": "turns", "result": "done", "commit": "abc"] {
            #expect(take[key] as? String == value, "\(key)")
        }
        #expect(take["cleanup.turn.loadMs"] as? Int == 7)
        for phase in ["record", "recognize", "cleanup"] {
            for value in ["Ms", "CpuMs", "GpuMs", "EnergyMJ", "PeakMB", "EndMB"] { #expect(take[phase + value] is Int, "\(phase)\(value)") }
        }
        #expect(take["recordPeakMB"] as? Int ?? 0 > 0 && take["thermalStart"] is String && take["batteryStart"] is Int && take["power"] is String)
        #expect(lines[1]["event"] as? String == "recognition.load" && lines[2]["result"] as? String == "cancelled")
    }
}
