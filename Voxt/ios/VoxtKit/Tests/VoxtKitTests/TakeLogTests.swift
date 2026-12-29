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
        log.flush()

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

    /// The battery and the process's totals get a line of their own, also in the middle of a take, and the file stops
    /// growing: the older half is kept next to it.
    @MainActor @Test func theBatteryHasItsOwnLinesAndTheFileStaysSmall() throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let file = dir.appendingPathComponent("dictations.jsonl"), old = dir.appendingPathComponent("dictations.old.jsonl")
        let log = TakeLog(file: file, facts: [:], maxBytes: 2_000)
        func lines(_ url: URL) throws -> [[String: Any]] {
            try String(contentsOf: url, encoding: .utf8).split(separator: "\n").map { try #require(try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
        }
        log.enter("record") { [:] }
        log.status("timer")
        log.end(["result": "done"])
        log.flush()
        let first = try lines(file)
        #expect(first.count == 2 && first[0]["why"] as? String == "timer" && first[0]["taking"] as? Bool == true && first[1]["result"] as? String == "done")
        for key in ["battery", "cpuMs", "gpuMs", "energyMJ", "footprintMB", "pid"] { #expect(first[0][key] is Int, "\(key)") }
        #expect(first[0]["thermal"] is String && first[0]["power"] is String && first[0]["background"] is Bool)
        for _ in 0..<40 { log.status("timer") }
        log.flush()
        #expect(try lines(old).count > 1)
        for url in [file, old] where FileManager.default.fileExists(atPath: url.path) {
            #expect(try #require(try url.resourceValues(forKeys: [.fileSizeKey]).fileSize) < 3_000)
        }
    }

    /// A local clean-up that kept the recognised words says which rule or error it was, the audio's length and where the
    /// models ran, for every choice of models: these are what the comparison groups and explains lines by.
    @MainActor @Test func aLineSaysWhyTheCleanupWasNotUsed() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("\(UUID().uuidString).jsonl")
        defer { try? FileManager.default.removeItem(at: file) }
        let log = TakeLog(file: file, facts: [:])
        var speech = AppSettings().speech
        speech.engine = .local
        let choices: [(LocalRecognitionChoice, LocalCleanupChoice, String, String)] = [
            (.qwen3_06B, .qwen35_08B, "Core ML", "Core AI"), (.qwen3_17B, .qwen3_4B, "Core ML encoder + Core AI decoder", "Core ML"),
        ]
        for (recognition, cleanup, _, _) in choices {
            (speech.localRecognition, speech.localCleanup, speech.localCleanupModel, speech.localMemory) = (recognition, true, cleanup, .together)
            let outcome = LocalOutcome(source: "recognised", skip: .refused(.meaning), cleanup: nil, why: "question dropped")
            for state in [SessionState.recording, .recognizing, .composing, .done] {
                log.moved(to: state, speech: speech, feature: .transcribe, seconds: 4.26, outcome: state == .done ? outcome : nil)
            }
        }
        log.flush()
        let lines = try String(contentsOf: file, encoding: .utf8).split(separator: "\n")
            .map { try #require(try JSONSerialization.jsonObject(with: Data($0.utf8)) as? [String: Any]) }
        #expect(lines.count == choices.count)
        for (line, choice) in zip(lines, choices) {
            #expect(line["asrFramework"] as? String == choice.2 && line["cleanupFramework"] as? String == choice.3)
            for (key, value) in ["skip": "refused:meaning", "skipWhy": "question dropped", "kept": "recognised", "memoryMode": "together", "result": "done"] {
                #expect(line[key] as? String == value, "\(key)")
            }
            #expect(line["audioSeconds"] as? Double == 4.3)
            for key in ["thermalStart", "thermalEnd", "power", "at"] { #expect(line[key] is String, "\(key)") }
            #expect(line["batteryStart"] is Int && line["batteryEnd"] is Int && line["lowPower"] is Bool)
        }
    }

    /// `-localEncoder gpu` moves the encoder of both recognition models, and the dictation's line says where it ran.
    @Test func theEncoderRunsWhereTheLaunchArgumentSays() {
        defer { LocalEngines.encoderUnits = .cpuAndNeuralEngine }
        var speech = AppSettings().speech
        speech.engine = .local
        for (argument, name) in [(nil, "cpuAndNeuralEngine"), ("other", "cpuAndNeuralEngine"), ("gpu", "cpuAndGPU")] as [(String?, String)] {
            LocalEngines.encoderUnits = LocalEngines.encoderUnits(argument)
            for recognition in LocalRecognitionChoice.allCases {
                speech.localRecognition = recognition
                #expect(TakeLog.models(speech, feature: .transcribe)["asrEncoderUnits"] as? String == name)
            }
        }
    }

    @Test func takeLogRecordsOnDemandMemoryModeAccurately() {
        var speech = AppSettings().speech
        speech.engine = .local
        speech.localCleanup = true
        speech.localCleanupModel = .qwen35_08B

        speech.localMemory = .onDemand
        #expect(TakeLog.models(speech, feature: .transcribe)["memoryMode"] as? String == "on_demand")

        speech.localMemory = .turns
        #expect(TakeLog.models(speech, feature: .transcribe)["memoryMode"] as? String == "turns")

        speech.localMemory = .together
        #expect(TakeLog.models(speech, feature: .transcribe)["memoryMode"] as? String == "together")

        speech.localCleanup = false
        speech.localMemory = .onDemand
        #expect(TakeLog.models(speech, feature: .transcribe)["memoryMode"] as? String == "recognition only")
    }
}
