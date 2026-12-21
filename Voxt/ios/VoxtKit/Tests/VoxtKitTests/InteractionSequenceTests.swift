import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// Seeded random interaction sequences over the keyboard, the app and a controllable clock: presses, taps, cancels,
/// field switches, rebuilt and second keyboards, late starts, late answers, stale commands, idle and the deadline
/// boundaries. After each sequence the take invariants hold and a fresh take still works.
///
/// VOXT_SEQ_COUNT sets how many sequences run (default 40), VOXT_SEQ_SEED the first seed, and a failure prints the
/// seed and its shrunk steps; VOXT_SEQ_SEED=<seed> VOXT_SEQ_COUNT=1 replays it.
@MainActor
@Suite(.timeLimit(.minutes(60))) struct InteractionSequenceTests {  // VOXT_SEQ_COUNT in the thousands runs minutes
    @Test func randomSequencesKeepEveryTakeInItsOwnField() async throws {
        let env = ProcessInfo.processInfo.environment
        let count = env["VOXT_SEQ_COUNT"].flatMap(Int.init) ?? 40
        let first = env["VOXT_SEQ_SEED"].flatMap(UInt64.init) ?? 202_612_202_325
        var failures = 0
        for seed in first..<first + UInt64(count) {
            let steps = SequenceWorld.generate(seed: seed)
            guard let problem = await SequenceWorld.run(steps, seed: seed) else { continue }
            failures += 1
            let shrunk = await SequenceWorld.shrink(steps, seed: seed)
            let shrunkProblem = await SequenceWorld.run(shrunk, seed: seed) ?? problem
            Issue.record("""
                seed \(seed): \(problem)
                steps: \(steps.map(\.description).joined(separator: " "))
                shrunk (\(shrunk.count)): \(shrunk.map(\.description).joined(separator: " ")) -> \(shrunkProblem)
                """)
            if failures >= 3 { break }
        }
        if env["VOXT_SEQ_VERBOSE"] != nil { print("sequences \(count) stats \(SequenceWorld.stats)") }
    }
}

/// One step a user, the app or time takes.
enum SeqStep: Hashable, CustomStringConvertible {
    /// The main keyboard, as its screen allows: a finger on the orb and its lift, Finish and Cancel while listening (or
    /// Cancel while waking), Cancel while processing, Open Voxt.
    case press, release, finish, cancel, cancelProcessing, openVoxt
    /// The main keyboard's text field: A <-> B in the same app.
    case switchField
    /// The keyboard process is rebuilt; ghost keeps the old one (not yet gone) reading.
    case rebuild(ghost: Bool)
    case ghostRefresh
    /// A second keyboard, in another app's field C: its steps do something only while that app is in front.
    case otherPress, otherRelease, otherFinish, otherCancel, otherRefresh
    /// The user switches between the main app and the other app: one keyboard leaves the screen, the other comes on.
    case switchApp
    /// The app reads the command file (a notification), or a whole heartbeat.
    case hostRead, beat
    /// The main keyboard reads the app's state.
    case refresh
    /// Time moves by ms.
    case advance(Int)
    /// The app is left alone for s seconds between two beats.
    case idle(Int)
    /// iOS suspends the app for s seconds: no beat, its heartbeat goes stale while the keyboard on screen polls.
    case suspend(Int)
    /// The app the keyboard types into is relaunched: its fields come back under new document ids, the keyboard rebuilt.
    case hostRelaunch
    /// The recorder's next start waits (startedLate), and lets go.
    case holdStart, finishStart
    /// The model answers the oldest waiting request.
    case answer
    /// A stale keyboard's stop or cancel for the take before the last one arrives.
    case staleStop, staleCancel
    /// The next takes are silence, or the model answers nothing.
    case silence(Bool), emptyAnswer(Bool)
    /// Voxt clears the answer on its side first (History cleared).
    case hostClears
    /// The main keyboard leaves the screen and comes back; its proxy detaches (window nil) and attaches again.
    case disappear, appear, detach, attach
    /// The mode pill: translate or transcribe.
    case translate(Bool)
    /// Voxt opened (comes to the foreground), relaunched (a new session), an interruption ends the recording, the
    /// microphone is lost.
    case voxtOpened, relaunch, interruption, micLost
    /// The microphone will not open again in the background (holdError), or the recorder fails to start; off again.
    case micRefused(Bool), startFails(Bool)

    var description: String {
        switch self {
        case .press: "press"
        case .release: "release"
        case .finish: "finish"
        case .openVoxt: "openVoxt"
        case .otherFinish: "otherFinish"
        case .cancel: "cancel"
        case .cancelProcessing: "cancelProcessing"
        case .switchField: "switchField"
        case .rebuild(let ghost): ghost ? "rebuild+ghost" : "rebuild"
        case .ghostRefresh: "ghostRefresh"
        case .otherPress: "otherPress"
        case .otherRelease: "otherRelease"
        case .otherCancel: "otherCancel"
        case .otherRefresh: "otherRefresh"
        case .switchApp: "switchApp"
        case .hostRead: "hostRead"
        case .beat: "beat"
        case .refresh: "refresh"
        case .advance(let ms): "+\(ms)ms"
        case .idle(let s): "idle\(s)s"
        case .suspend(let s): "suspend\(s)s"
        case .hostRelaunch: "hostRelaunch"
        case .holdStart: "holdStart"
        case .finishStart: "finishStart"
        case .answer: "answer"
        case .staleStop: "staleStop"
        case .staleCancel: "staleCancel"
        case .silence(let on): on ? "silence" : "speech"
        case .emptyAnswer(let on): on ? "emptyAnswer" : "realAnswer"
        case .hostClears: "hostClears"
        case .disappear: "disappear"
        case .appear: "appear"
        case .detach: "detach"
        case .attach: "attach"
        case .translate(let on): on ? "translate" : "transcribe"
        case .voxtOpened: "voxtOpened"
        case .relaunch: "relaunch"
        case .interruption: "interruption"
        case .micLost: "micLost"
        case .micRefused(let on): on ? "micRefused" : "micBack"
        case .startFails(let on): on ? "startFails" : "startWorks"
        }
    }
}

/// SplitMix64: the same seed gives the same sequence on every machine.
struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

/// The model: every request waits until the test answers it, and each answer is a unique word, so a typed word names
/// its take.
final class GatedCore: CoreService, @unchecked Sendable {
    private let lock = NSLock()
    private var calls = 0
    private var gates: [CheckedContinuation<Void, Never>] = []
    var empty = false
    var waiting: Int { lock.withLock { gates.count } }

    func open() {
        lock.withLock { gates.isEmpty ? nil : gates.removeFirst() }?.resume()
    }

    func openAll() {
        while waiting > 0 { open() }
    }

    func process(_ request: ProcessRequest) async throws -> ProcessResult {
        let (n, empty) = lock.withLock { calls += 1; return (calls, self.empty) }
        await withCheckedContinuation { c in lock.withLock { gates.append(c) } }
        return ProcessResult(text: empty ? "" : "w\(n)", latencyMillis: 1)
    }

    func transcribe(_ request: SpeechRequest) async throws -> SpeechResult { SpeechResult(text: "remote", latencyMillis: 1) }
    func testProvider(_ provider: CoreProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func testSpeech(_ provider: SpeechProvider) async throws -> TestResult { TestResult(latencyMillis: 1) }
    func presets() async throws -> [Preset] { [] }
    func speechPresets() async throws -> [SpeechPreset] { [] }
    func languages() async throws -> [Language] { [] }
}

/// The text fields of one app the keyboard types into; each insert is logged with its field.
@MainActor
final class SeqFields: TextInput {
    struct Field { var text: [Character]; var caret: Int; var selection: Range<Int>? }
    var fields: [UUID: Field] = [:]
    var current: UUID
    var inserts: [(field: UUID, text: String)] = []
    var isReadyForInput = true

    init(_ ids: [UUID], rng: inout SeededGenerator) {
        current = ids[0]
        for id in ids {
            // the CSV's field states: empty, text before, a selection replaced, the caret in the middle
            switch Int.random(in: 0..<4, using: &rng) {
            case 0: fields[id] = Field(text: [], caret: 0)
            case 1: fields[id] = Field(text: Array("Earlier text."), caret: 13)
            case 2: fields[id] = Field(text: Array("keep OLD keep"), caret: 5, selection: 5..<8)
            default: fields[id] = Field(text: Array("前文后文"), caret: 2)
            }
        }
    }

    var documentIdentifier: UUID? { isReadyForInput ? current : nil }
    var documentContextBeforeInput: String? {
        guard isReadyForInput else { return nil }
        let f = fields[current]!
        return String(f.text.prefix(f.selection?.lowerBound ?? f.caret))
    }
    var documentContextAfterInput: String? {
        guard isReadyForInput else { return nil }
        let f = fields[current]!
        return String(f.text.dropFirst(f.selection?.upperBound ?? f.caret))
    }
    var selectedText: String? { !isReadyForInput ? nil : fields[current]!.selection.map { String(fields[current]!.text[$0]) } }

    func insertText(_ text: String) {
        guard isReadyForInput else { return }
        var f = fields[current]!
        let range = f.selection ?? f.caret..<f.caret
        f.text.replaceSubrange(range, with: Array(text))
        f.caret = range.lowerBound + text.count
        f.selection = nil
        fields[current] = f
        inserts.append((current, text))
    }

    /// The app is relaunched: each field keeps its text under a new document id.
    func relaunch(_ ids: [UUID: UUID]) {
        fields = Dictionary(uniqueKeysWithValues: fields.map { (ids[$0.key] ?? $0.key, $0.value) })
        current = ids[current] ?? current
    }

    func deleteBackward() {
        var f = fields[current]!
        let range = f.selection ?? max(0, f.caret - 1)..<f.caret
        f.text.removeSubrange(range)
        f.caret = range.lowerBound
        f.selection = nil
        fields[current] = f
    }
}

/// A keyboard, the app and a clock both read, driven one step at a time.
@MainActor
final class SequenceWorld {
    let k: KeyboardAndHost
    let core: GatedCore
    var now: Date
    var up: ContinuousClock.Instant
    var fieldA = UUID(), fieldB = UUID()
    /// The main app's document ids before each hostRelaunch.
    var relaunchedFields: [UUID] = []
    let fieldC = UUID()
    let main: SeqFields
    let otherFields: SeqFields
    var keyboard: KeyboardModel
    var ghost: KeyboardModel?
    let other: KeyboardModel

    /// The takes: who pressed, in which field, and what became of them.
    /// field: nil when the press found no field (the proxy detached while focus moves): the field it lands in is the take's.
    /// cancelled: a cancel the app read, or not yet replaced; asked: any cancel sent for it (the user gave it up).
    struct Take {
        var keyboard: String
        var field: UUID?
        var cancelled = false
        var asked = false
        /// How many inserts there were when it was cancelled: only a later one is typed for a cancelled take.
        var cancelledAt = Int.max
        var answer: String?
        var expired = false
    }
    var takes: [String: Take] = [:]
    var order: [String] = []
    var lastCommand = 0
    var offered: Set<String> = []
    var cleared = false
    var problems: [String] = []
    var stepIndex = 0

    init(rng: inout SeededGenerator) async {
        core = GatedCore()
        k = await KeyboardAndHost(core: core)
        k.channel.muted = true  // each side reads only when a step says so
        now = Date()
        up = .now
        main = SeqFields([fieldA, fieldB], rng: &rng)
        otherFields = SeqFields([fieldC], rng: &rng)
        keyboard = k.keyboard
        other = KeyboardModel(channel: k.channel, input: otherFields, openApp: { _ in })
        other.clock = { [unowned self] in self.now }
        other.poll = .seconds(3600)
        k.host.clock = { [unowned self] in self.now }
        k.host.uptime = { [unowned self] in self.up }
        keyboard = makeKeyboard()
        k.channel.published = { [weak self] state in
            MainActor.assumeIsolated { self?.published(state) }
        }
        lastCommand = k.channel.command()?.id ?? 0
    }

    func makeKeyboard() -> KeyboardModel {
        let kb = KeyboardModel(channel: k.channel, input: main, openApp: { [unowned self] _ in self.opened = true },
                               clock: { [unowned self] in self.now })
        kb.poll = .seconds(3600)  // reads only when a step says so
        return kb
    }

    static let trace = ProcessInfo.processInfo.environment["VOXT_SEQ_TRACE"] != nil

    func published(_ state: DictationState) {
        if Self.trace, state.phase == .done || state.listening != nil {
            print("  [\(stepIndex)] app \(state.phase) cmd \(state.command) listening \(state.listening?.prefix(4) ?? "-") for \(state.resultFor?.prefix(4) ?? "-") \(state.result)")
        }
        if state.result.isEmpty, let shown = shownAnswer, shown.id == state.resultID, k.channel.acknowledgedResultID() < shown.id {
            // the app dropped an answer nobody read (its retention ran out): by design, unless the keyboard that waits for
            // it was on screen and polling all that time
            let owner = takes[shown.request]?.keyboard
            let polling = owner == "main" ? front == "main" && mainOnScreen && main.isReadyForInput : front == "other"
            if !(live && polling) { takes[shown.request]?.expired = true }
        }
        shownAnswer = state.result.isEmpty ? nil : state.resultFor.map { (state.resultID, $0) }
        guard state.phase == .done, let request = state.resultFor, !state.result.isEmpty, takes[request] != nil else { return }
        takes[request]?.answer = state.result.trimmingCharacters(in: .whitespaces)
    }

    var shownAnswer: (id: Int, request: String)?
    /// Time runs live (idle): the app beats every 2 s and the keyboard on screen polls every second.
    var live = false
    var mainOnScreen = true
    /// The app in front: "main" (fields A and B) or "other" (field C). Only its keyboard is on screen.
    var front = "main"

    func fail(_ text: String) { problems.append("step \(stepIndex): \(text)") }

    /// Reads the command file after a step: each start names its keyboard and field, each cancel its take.
    /// user: false for a cancel no user step asked for (a rebuilt keyboard's).
    func noteCommand(by keyboard: String, field: UUID?, user: Bool = true) {
        guard let command = k.channel.command(), command.id > lastCommand else { return }
        if let replaced = unreadCancel, (k.channel.state()?.command ?? 0) < replaced.id {
            takes[replaced.request]?.cancelled = false  // another keyboard's command replaced it before the app read it
            takes[replaced.request]?.cancelledAt = .max
        }
        unreadCancel = command.action == .cancel ? command.request.map { (command.id, $0) } : nil
        lastCommand = command.id
        if Self.trace { print("  [\(stepIndex)] \(keyboard) \(command.action) id \(command.id) \(command.request?.prefix(4) ?? "-")") }
        guard let request = command.request else { return }
        switch command.action {
        case .start:
            takes[request] = Take(keyboard: keyboard, field: field)
            order.append(request)
        case .cancel:
            takes[request]?.cancelled = true
            takes[request]?.asked = user
            let inserts = main.inserts.count + otherFields.inserts.count, at = takes[request]?.cancelledAt ?? .max
            takes[request]?.cancelledAt = min(at, inserts)
        default: break
        }
    }

    var unreadCancel: (id: Int, request: String)?

    /// The keyboard reads; listening may only show for a recording the app really runs.
    func read(_ kb: KeyboardModel) {
        let before = kb.isRecording
        kb.refresh()
        noteOffers()
        if !before && kb.isRecording && (k.session.state != .recording || k.channel.state()?.listening == nil) {
            fail("listening shown with no recording (session \(k.session.state))")
        }
    }

    func noteOffers() {
        for kb in [keyboard, other] + (ghost.map { [$0] } ?? []) {
            if let text = kb.recoveryText { offered.insert(text.trimmingCharacters(in: .whitespaces)) }
        }
    }

    /// Lets the app's tasks run until it waits on the test (a held start, the model) or rests.
    func settle() async {
        let stable: () -> Bool = { [self] in
            let s = k.session.state
            if k.host.pendingStart != nil && !k.recorder.isHolding { return false }
            switch s {
            case .idle, .recording, .done, .failed: return true
            case .starting: return k.recorder.isHolding
            case .composing: return core.waiting > 0
            case .recognizing: return false
            }
        }
        for _ in 0..<5 { await Task.yield() }
        if k.session.state != .composing { core.openAll() }  // requests of cancelled takes: they end without effect
        await waitUntil(seconds: 5, stable)
        if !stable() { fail("the app never settled (session \(k.session.state))") }
        for _ in 0..<5 { await Task.yield() }
    }

    /// Fingers on each keyboard's orb.
    var touching: Set<ObjectIdentifier> = []
    /// The keyboard opened Voxt: it comes to the foreground and turns the session on.
    var opened = false

    /// What the user can do on kb's screen now (KeyboardView): a control that is not shown does nothing.
    func tap(_ step: SeqStep, on kb: KeyboardModel) {
        let id = ObjectIdentifier(kb)
        let listening = kb.stage == .listening
        var processing = false
        if case .processing = kb.status { processing = true }
        let orb = !listening && !processing && kb.status != .off && kb.status != .needsFullAccess
        switch step {
        case .press where orb && !touching.contains(id):
            touching.insert(id)
            kb.press()
        case .release where touching.contains(id):
            touching.remove(id)
            kb.release()
        case .finish where listening:
            kb.finish()
        case .cancel where listening || kb.status == .waking:
            kb.cancel()
        case .cancelProcessing where !listening && processing:
            kb.cancelProcessing()
        case .openVoxt where kb.status == .off:
            kb.activateApp()
        default: break
        }
    }

    func move(ms: Int) {
        now += Double(ms) / 1000
        up = up.advanced(by: .milliseconds(ms))
    }

    func apply(_ step: SeqStep) async {
        let mainSteps: [SeqStep] = [.press, .release, .finish, .cancel, .cancelProcessing, .openVoxt, .switchField, .rebuild(ghost: false),
                                    .rebuild(ghost: true), .hostRelaunch, .refresh, .disappear, .appear, .detach, .attach, .translate(true), .translate(false)]
        let onScreenOnly: [SeqStep] = [.press, .release, .finish, .cancel, .cancelProcessing, .openVoxt, .refresh, .translate(true), .translate(false)]
        if onScreenOnly.contains(step) && !mainOnScreen { return }  // the keyboard is not on screen: nothing to tap or read
        if mainSteps.contains(step) && front != "main" || [.otherPress, .otherRelease, .otherFinish, .otherCancel, .otherRefresh].contains(step) && front != "other" {
            return  // that app is not in front
        }
        switch step {
        case .press, .release, .finish, .cancel, .cancelProcessing, .openVoxt:
            tap(step, on: keyboard)
            noteCommand(by: "main", field: step == .press ? main.documentIdentifier : main.current)
            if opened {
                opened = false
                await k.host.activate()
            }
        case .switchField:
            main.current = main.current == fieldA ? fieldB : fieldA
            keyboard.fieldChanged()
        case .rebuild(let keep):
            ghost = keep ? keyboard : nil
            keyboard = makeKeyboard()
            noteCommand(by: "main", field: main.current, user: false)
            if mainOnScreen { show(keyboard, "main") } else { read(keyboard) }
        case .hostRelaunch:
            let a = UUID(), b = UUID()
            main.relaunch([fieldA: a, fieldB: b])
            relaunchedFields += [fieldA, fieldB]
            (fieldA, fieldB) = (a, b)
            ghost = nil
            keyboard = makeKeyboard()
            noteCommand(by: "main", field: main.current, user: false)
            if mainOnScreen { show(keyboard, "main") } else { read(keyboard) }
        case .ghostRefresh:
            if let ghost { read(ghost) }
            noteCommand(by: "main", field: main.current)
        case .otherPress, .otherRelease, .otherFinish, .otherCancel:
            tap([.otherPress: .press, .otherRelease: .release, .otherFinish: .finish, .otherCancel: .cancel][step]!, on: other)
            noteCommand(by: "other", field: fieldC)
        case .otherRefresh:
            read(other)
            noteCommand(by: "other", field: fieldC)
        case .switchApp:
            if front == "main" {
                if mainOnScreen { keyboard.disappear() }
                noteCommand(by: "main", field: main.current)
                mainOnScreen = false
                front = "other"
                show(other, "other")
            } else {
                other.disappear()
                noteCommand(by: "other", field: fieldC)
                front = "main"
                mainOnScreen = true
                show(keyboard, "main")
            }
        case .hostRead:
            k.host.handleCommand()
        case .beat:
            k.host.beatOnce()
        case .refresh:
            read(keyboard)
            noteCommand(by: "main", field: main.current)
        case .advance(let ms):
            move(ms: ms)
        case .idle(let s):
            // live: the app beats every 2 s, the keyboard on screen polls every second
            live = true
            k.host.beatOnce()
            for t in 1...s {
                move(ms: 1000)
                if t % 2 == 0 || t == s { k.host.beatOnce() }
                if front == "main" && mainOnScreen { read(keyboard); noteCommand(by: "main", field: main.current) }
                if front == "other" { read(other); noteCommand(by: "other", field: fieldC) }
                if t % 30 == 0 { await settle() }
            }
            live = false
        case .suspend(let s):
            for t in 1...s {
                move(ms: 1000)
                if front == "main" && mainOnScreen { read(keyboard); noteCommand(by: "main", field: main.current) }
                if front == "other" { read(other); noteCommand(by: "other", field: fieldC) }
                if t % 30 == 0 { await settle() }
            }
        case .holdStart:
            k.recorder.holds = true
        case .finishStart:
            k.recorder.holds = false
            k.recorder.finishStart()
        case .answer:
            core.open()
        case .staleStop, .staleCancel:
            // the take before the last one: a keyboard that is gone sends its Finish or Cancel late
            // Only once the app read the last command: one slot holds one command, so any command written before the
            // app reads replaces the one there (a known limit, not what this step tests).
            guard order.count >= 2, (k.channel.state()?.command ?? 0) >= (k.channel.command()?.id ?? 0) else { return }
            let request = order[order.count - 2]
            let id = max(k.channel.command()?.id ?? 0, k.channel.state()?.command ?? 0) + 1
            _ = try? k.channel.send(DictationCommand(id: id, action: step == .staleStop ? .stop : .cancel, request: request))
            lastCommand = max(lastCommand, id)
        case .silence(let on):
            k.recorder.stopSamples = on ? [] : nil
        case .emptyAnswer(let on):
            core.empty = on
        case .hostClears:
            cleared = true
            k.host.clearResult()
        case .disappear:
            mainOnScreen = false
            keyboard.disappear()
            noteCommand(by: "main", field: main.current)
        case .appear:
            mainOnScreen = true
            show(keyboard, "main")
        case .detach:
            main.isReadyForInput = false
        case .attach:
            main.isReadyForInput = true
        case .translate(let on):
            keyboard.select(on ? .translate : .transcribe)
        case .voxtOpened:
            await k.host.activate()
        case .relaunch:
            k.host.end()
            await k.host.activate()
        case .interruption:
            k.recorder.triggerInterruption()
        case .micLost:
            k.recorder.loseMicrophone()
        case .micRefused(let on):
            k.recorder.holdError = on ? RecorderError.noInput : nil
        case .startFails(let on):
            k.recorder.startError = on ? RecorderError.noInput : nil
        }
        await settle()
    }

    /// kb comes on screen; listening may only show for a recording the app really runs.
    func show(_ kb: KeyboardModel, _ name: String) {
        let before = kb.isRecording
        kb.appear()
        noteOffers()
        if !before && kb.isRecording && (k.session.state != .recording || k.channel.state()?.listening == nil) {
            fail("listening shown with no recording on appear (session \(k.session.state))")
        }
        noteCommand(by: name, field: name == "other" ? fieldC : main.current)
    }

    /// The user and time carry every take to its end: holds let go, the model answers, the app beats, the keyboards
    /// read, a recording is finished, a press runs out its deadline.
    func drain() async {
        k.recorder.holds = false
        k.recorder.finishStart()
        k.recorder.stopSamples = nil
        k.recorder.holdError = nil
        k.recorder.startError = nil
        core.empty = false
        main.isReadyForInput = true
        for kb in [keyboard, other] { tap(.release, on: kb) }  // every finger lifts
        if front == "main" && !mainOnScreen { await apply(.appear) }
        // 8 s on the app in front: past a press's 6 s deadline, within an answer's 15 s retention, so the keyboard in the
        // other app can still type one; then the user goes to the other app and back
        for count in [4, 8] {
            let name = front, kb = front == "main" ? keyboard : other
            await rounds(count, on: kb, field: { [self] in name == "main" ? main.current : fieldC }, name: name)
            checkSettled(kb, name == "main" ? "keyboard" : "other")
            await apply(.switchApp)
        }
        if front != "main" { await apply(.switchApp) }
    }

    /// Time runs with the app beating; only kb, on screen, reads, and the user finishes what it shows.
    private func rounds(_ count: Int, on kb: KeyboardModel, field: () -> UUID, name: String) async {
        for _ in 0..<count {
            core.openAll()
            k.host.beatOnce()
            await settle()
            read(kb)
            noteCommand(by: name, field: field())
            if kb.isRecording {
                tap(.release, on: kb)
                tap(.finish, on: kb)
                noteCommand(by: name, field: field())
            }
            move(ms: 2000)
        }
    }

    /// After its rounds on screen: the app's take ended and kb shows no take in progress.
    func checkSettled(_ kb: KeyboardModel, _ name: String) {
        if k.session.isBusy { fail("the app's take never ended (session \(k.session.state))") }
        if kb.isRecording { fail("\(name) still shows listening") }
        switch kb.status {
        case .waking, .recording, .processing: fail("\(name) stuck in \(kb.status)")
        default: break
        }
    }

    var insertIndex: [String: Int] = [:]

    func checkEnd() {
        var typed: [String: [UUID]] = [:]
        for (i, insert) in (main.inserts + otherFields.inserts).enumerated() {
            let word = insert.text.trimmingCharacters(in: .whitespaces)
            if word.isEmpty { fail("typed nothing (\"\(insert.text)\")") }
            typed[word, default: []].append(insert.field)
            insertIndex[word] = insertIndex[word] ?? i
        }
        let answers = Dictionary(takes.compactMap { r, t in t.answer.map { ($0, r) } }, uniquingKeysWith: { a, _ in a })
        for (word, fields) in typed {
            guard let request = answers[word], let take = takes[request] else {
                fail("typed \(word), which no take answered")
                continue
            }
            if fields.count > 1 { fail("\(word) typed \(fields.count) times") }
            let home = take.keyboard == "other" ? [fieldC] : [fieldA, fieldB] + relaunchedFields
            if fields.contains(where: { typedIn in take.field.map { typedIn != $0 } ?? !home.contains(typedIn) }) { fail("\(word) typed into another field") }
            if take.cancelled && insertIndex[word]! >= take.cancelledAt { fail("\(word) typed for a cancelled take") }
        }
        for (_, take) in takes {
            guard let word = take.answer, !take.asked, !take.expired, !cleared, typed[word] == nil, !offered.contains(word) else { continue }
            fail("\(word) (\(take.keyboard)'s take) was neither typed nor offered")
        }
    }

    /// A fresh take after the sequence: pressed in the current field, recorded, typed there once.
    func probe() async {
        let before = main.inserts.count
        await apply(.refresh)
        if keyboard.status == .off {  // Open Voxt shows (a press nobody took): the user opens Voxt
            await apply(.openVoxt)
            await apply(.beat)  // Voxt on screen beats again (its heartbeat's sleep ran out while it was suspended)
            await apply(.refresh)
        }
        await apply(.press)
        await apply(.hostRead)
        await apply(.refresh)
        guard keyboard.isRecording else {
            fail("the next take does not record (keyboard \(keyboard.status), session \(k.session.state))")
            return
        }
        await apply(.release)
        await apply(.finish)
        await apply(.hostRead)
        core.openAll()
        await settle()
        await apply(.refresh)
        let words = main.inserts.dropFirst(before).map(\.text)
        if words.count != 1 || main.inserts.last?.field != main.current {
            fail("the next take typed \(words) (keyboard \(keyboard.status), session \(k.session.state))")
        }
    }

    static var stats = (takes: 0, answers: 0, typed: 0, offered: 0)

    static func generate(seed: UInt64) -> [SeqStep] {
        var rng = SeededGenerator(state: seed)
        let weighted: [(Int, () -> SeqStep)] = [
            (8, { .press }), (7, { .release }), (4, { .finish }), (3, { .cancel }), (2, { .cancelProcessing }), (1, { .openVoxt }),
            (3, { .switchField }), (1, { .otherFinish }),
            (1, { .rebuild(ghost: false) }), (1, { .rebuild(ghost: true) }), (1, { .ghostRefresh }),
            (3, { .otherPress }), (2, { .otherRelease }), (1, { .otherCancel }), (2, { .otherRefresh }), (4, { .switchApp }),
            (10, { .hostRead }), (3, { .beat }), (10, { .refresh }), (2, { .holdStart }), (2, { .finishStart }),
            (5, { .answer }), (1, { .staleStop }), (1, { .staleCancel }), (1, { .silence(true) }), (1, { .silence(false) }),
            (1, { .emptyAnswer(true) }), (1, { .emptyAnswer(false) }), (1, { .hostClears }),
            (2, { .disappear }), (2, { .appear }), (1, { .detach }), (1, { .attach }), (1, { .translate(true) }),
            (1, { .translate(false) }), (1, { .voxtOpened }), (1, { .relaunch }), (1, { .interruption }), (1, { .micLost }),
            (1, { .micRefused(true) }), (1, { .micRefused(false) }), (1, { .startFails(true) }), (1, { .startFails(false) }),
            (1, { .hostRelaunch }),
        ]
        // each side's configured time, a moment before, at and after: warmQuiet, keptNotice, the handshake and a beat's
        // life, the answer's retention, staleGrace; idle: idleTimeout and the recording limit
        let times = [299, 300, 301, 3999, 4000, 4001, 5999, 6000, 6001, 14999, 15000, 15001, 29999, 30000, 30001, 1000]
        let idles = [299, 300, 301, 330, 599, 600, 601]
        let total = weighted.reduce(0) { $0 + $1.0 } + 5 + 1 + 1
        var steps: [SeqStep] = []
        for _ in 0..<Int.random(in: 6...24, using: &rng) {
            var pick = Int.random(in: 0..<total, using: &rng)
            if pick < 5 {
                steps.append(.advance(times.randomElement(using: &rng)!))
                continue
            }
            pick -= 5
            if pick < 1 {
                steps.append(.idle(idles.randomElement(using: &rng)!))
                continue
            }
            pick -= 1
            if pick < 1 {
                steps.append(.suspend(idles.randomElement(using: &rng)!))
                continue
            }
            pick -= 1
            for (w, make) in weighted {
                if pick < w { steps.append(make()); break }
                pick -= w
            }
        }
        return steps
    }

    /// Runs steps in a fresh world; the first problem, or nil.
    /// probeFirst: the fresh take comes right after the steps, before the user and time carry the earlier takes to their end.
    static func run(_ steps: [SeqStep], seed: UInt64, probeFirst: Bool = false) async -> String? {
        var rng = SeededGenerator(state: ~seed)  // the fields' first text: from the seed, so a shrunk sequence keeps them
        let world = await SequenceWorld(rng: &rng)
        defer { world.k.host.end(); world.core.openAll(); world.k.recorder.finishStart() }
        for (i, step) in steps.enumerated() {
            world.stepIndex = i
            await world.apply(step)
            if let first = world.problems.first { return first }
        }
        world.stepIndex = steps.count
        if probeFirst {
            await world.probe()
            if let first = world.problems.first { return "first take: \(first)" }
        }
        await world.drain()
        world.checkEnd()
        if world.problems.isEmpty { await world.probe() }
        SequenceWorld.stats.takes += world.takes.count
        SequenceWorld.stats.answers += world.takes.values.filter { $0.answer != nil }.count
        SequenceWorld.stats.typed += world.main.inserts.count + world.otherFields.inserts.count
        SequenceWorld.stats.offered += world.offered.count
        return world.problems.first
    }

    /// Removes steps while the sequence still fails.
    static func shrink(_ steps: [SeqStep], seed: UInt64) async -> [SeqStep] {
        var steps = steps
        var changed = true
        while changed {
            changed = false
            var i = 0
            while i < steps.count {
                var shorter = steps
                shorter.remove(at: i)
                if await run(shorter, seed: seed) != nil {
                    steps = shorter
                    changed = true
                } else {
                    i += 1
                }
            }
        }
        return steps
    }
}

/// Shrunk sequences the generator found, kept as regressions.
extension InteractionSequenceTests {
    /// Seed 202612214104: the keyboard gives up a take whose recording the app has not reported yet (the field changed)
    /// and presses again while the app's beats are late: the press's start replaces the unread cancel in the one command
    /// slot. The app, still recording the given-up take, ignored the start, so it recorded for nobody until its limit.
    @Test func aPressWhoseStartReplacedTheCancelOfTheTakeStillRecordingEndsThatTake() async {
        let problem = await SequenceWorld.run([.press, .hostRead, .release, .advance(6000), .switchField, .refresh, .press],
                                              seed: 202_612_214_104)
        #expect(problem == nil, "\(problem ?? "")")
    }

    /// Seed 202612224800 (shrunk further by hand): the keyboard on screen shows another press's take (attached) and
    /// finishes it, and Voxt turns its session off and on before it read that stop. The new session skips the stop but
    /// said it had not reached it, so the keyboard showed the answer being written until the user cancelled.
    @Test func aStopTheNewSessionSkipsDoesNotLeaveTheKeyboardWaiting() async {
        let problem = await SequenceWorld.run([.switchApp, .otherPress, .hostRead, .switchApp, .finish, .relaunch], seed: 202_612_224_800)
        #expect(problem == nil, "\(problem ?? "")")
    }

    /// Seed 202612225128: a keyboard showing another keyboard's take (attached) cancels it after the app had answered but
    /// before it read that answer. The app read the cancel and kept the answer for its owner, which typed it when it
    /// read before the cancelling keyboard had acknowledged it.
    @Test func aCancelForAnAnsweredTakeDropsTheAnswer() async {
        let problem = await SequenceWorld.run([.switchApp, .otherPress, .hostRead, .otherRefresh, .switchApp, .interruption, .cancel, .answer,
                                               .hostRead, .switchApp], seed: 202_612_225_128)
        #expect(problem == nil, "\(problem ?? "")")
    }
}

extension InteractionSequenceTests {
    /// Seed 202612232224: as above, but the app reads the start only after its deadline (its beats were late for 12 s):
    /// the app ignored the expired start, and the take whose cancel it replaced recorded for nobody.
    @Test func anExpiredStartThatReplacedACancelStillEndsTheTakeRecording() async {
        let problem = await SequenceWorld.run([.press, .release, .hostRead, .disappear, .advance(6000), .appear, .press, .advance(6001)],
                                              seed: 202_612_232_224)
        #expect(problem == nil, "\(problem ?? "")")
    }

    /// Seed 202612236198: a take ended by an interruption (no Finish, so the press's start is still the last command) and
    /// answered; the keyboard is rebuilt before it reads the answer. The rebuilt keyboard took the start for a press the
    /// app was still waking for and cancelled it, and the cancel dropped the take's answer.
    @Test func aKeyboardRebuiltAfterItsTakeEndedDoesNotCancelIt() async {
        let problem = await SequenceWorld.run([.press, .hostRead, .interruption, .answer, .rebuild(ghost: false)], seed: 202_612_236_198)
        #expect(problem == nil, "\(problem ?? "")")
    }
}

extension InteractionSequenceTests {
    /// VOXT_SEQ_STEPS="press hostRead ..." replays steps (with VOXT_SEQ_SEED for the fields).
    @Test func replay() async throws {
        let env = ProcessInfo.processInfo.environment
        guard let text = env["VOXT_SEQ_STEPS"] else { return }
        let all: [SeqStep] = [.press, .release, .finish, .cancel, .cancelProcessing, .openVoxt, .switchField, .rebuild(ghost: false),
                              .rebuild(ghost: true), .ghostRefresh, .otherPress, .otherRelease, .otherFinish, .otherCancel, .otherRefresh,
                              .hostRead, .beat, .refresh, .holdStart, .finishStart, .answer, .staleStop, .staleCancel, .silence(true),
                              .silence(false), .emptyAnswer(true), .emptyAnswer(false), .hostClears, .disappear, .appear, .detach, .attach,
                              .translate(true), .translate(false), .voxtOpened, .relaunch, .interruption, .micLost, .switchApp,
                              .micRefused(true), .micRefused(false), .startFails(true), .startFails(false), .hostRelaunch]
        let steps = text.split(separator: " ").map { word -> SeqStep in
            if word.hasPrefix("+"), word.hasSuffix("ms") { return .advance(Int(word.dropFirst().dropLast(2))!) }
            if word.hasPrefix("idle") { return .idle(Int(word.dropFirst(4).dropLast())!) }
            if word.hasPrefix("suspend") { return .suspend(Int(word.dropFirst(7).dropLast())!) }
            return all.first { $0.description == word }!
        }
        let problem = await SequenceWorld.run(steps, seed: env["VOXT_SEQ_SEED"].flatMap(UInt64.init) ?? 0)
        #expect(problem == nil, "\(problem ?? "")")
    }
}

extension InteractionSequenceTests {
    /// Phone run 12-21: with Voxt in the background 330 s and the other app in front, its field showed the system
    /// keyboard. Each way back from such an idle (the keyboard rebuilt, Voxt suspended, the field's focus lost, the
    /// keyboard switched away, the other app or Voxt relaunched), with or without a take before it: the first take after
    /// it records, is typed once into the field on screen, and nothing is typed anywhere else.
    @Test func theFirstTakeAfterAnIdleTypesOnceInItsField() async {
        let take: [SeqStep] = [.press, .hostRead, .refresh, .release, .finish, .hostRead, .answer, .refresh]
        let ways: [[SeqStep]] = [[], [.rebuild(ghost: false)], [.rebuild(ghost: true), .ghostRefresh], [.suspend(330)],
                                 [.detach, .refresh, .attach], [.disappear, .appear], [.switchApp, .switchApp], [.hostRelaunch],
                                 [.relaunch], [.voxtOpened], [.disappear, .rebuild(ghost: false), .appear],
                                 [.suspend(330), .rebuild(ghost: false)], [.disappear, .hostRelaunch, .appear]]
        for before in [[], take] {
            for idle in [SeqStep.idle(330), .suspend(330), .idle(601)] {
                for way in ways {
                    let steps = before + [idle] + way
                    let problem = await SequenceWorld.run(steps, seed: 202_612_210_330, probeFirst: true)
                    #expect(problem == nil, "\(steps.map(\.description).joined(separator: " ")): \(problem ?? "")")
                }
            }
        }
    }
}
