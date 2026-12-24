import CoreGraphics
import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// screen.target's and screen.act's rules on pretend trees: the cases of
/// SGLive's Python tests (examples/sglive/tests/test_desktop.py), and what a
/// stop, the user's input and a press do to each other.
final class ScreenPressTests: XCTestCase {
    struct Node {
        var role: String
        var name: String?
        var parent: String?
        var rect = CGRect(x: 100, y: 100, width: 40, height: 20)
        var actions = PressActions.names([])
        var children: [String] = []
        var enabled = 1
        var subrole = ""
        var titled: String?
        var value: String?
        var url: String?
    }

    struct Tree: PressTree {
        var nodes: [String: Node]

        func string(_ e: String, _ attribute: String) -> String? {
            switch attribute {
            case "AXRole": return nodes[e]?.role
            case "AXSubrole": return nodes[e]?.subrole
            case "AXTitle": return nodes[e]?.name
            case "AXValue": return nodes[e]?.value
            default: return nil
            }
        }
        func number(_ e: String, _ attribute: String) -> Int? { attribute == "AXEnabled" ? nodes[e]?.enabled : nil }
        func elements(_ e: String, _ attribute: String) -> [String]? { attribute == "AXChildren" ? nodes[e]?.children : nil }
        func element(_ e: String, _ attribute: String) -> String? {
            switch attribute {
            case "AXTitleUIElement": return nodes[e]?.titled
            case "AXParent": return nodes[e]?.parent
            default: return nil
            }
        }
        func rect(_ e: String) -> CGRect? { nodes[e]?.rect }
        func parent(_ e: String) -> String? { nodes[e]?.parent }
        func same(_ a: String, _ b: String) -> Bool { a == b }
        func actions(_ e: String) -> PressActions { nodes[e]?.actions ?? .unreadable }
        func url(_ e: String) -> String? { nodes[e]?.url }
    }

    private let display = CGRect(x: 0, y: 0, width: 800, height: 600)

    /// A page with a Send button, its text and icon, and the row around it.
    private var page: [String: Node] {
        [
            "window": Node(role: "AXWindow"),
            "web": Node(role: "AXWebArea", parent: "window"),
            "row": Node(role: "AXGroup", parent: "web"),
            "send": Node(role: "AXButton", name: "Send", parent: "row", actions: .names(["AXPress"])),
            "text": Node(role: "AXStaticText", name: "Send now", parent: "send"),
            "other": Node(role: "AXButton", name: "Delete", parent: "row"),
        ]
    }

    private func find(_ element: String, role: String = "button", name: String = "Send", hit: String?,
                      in nodes: [String: Node], inPage: Bool = false, chromium: Bool = false) -> Result<PressFound, ScreenMiss> {
        let listed = ListedControl(control: ScreenControl(role: role, name: name, rect: [0, 0, 1, 1]), element: element, inPage: inPage)
        return PressRules.find(listed, in: Tree(nodes: nodes), display: display, chromium: chromium, hit: { _ in hit })
    }

    private func edit(_ element: String, _ change: (inout Node) -> Void) -> [String: Node] {
        var nodes = page
        change(&nodes[element]!)
        return nodes
    }

    // MARK: What a press reaches

    func testAControlThatIsFree() {
        XCTAssertEqual(find("send", hit: "send", in: page, inPage: true, chromium: true),
                       .success(PressFound(labels: ["Send"], point: CGPoint(x: 120, y: 110), via: ScreenVia.mouse)))
        XCTAssertEqual(find("send", hit: "send", in: page),
                       .success(PressFound(labels: ["Send"], point: CGPoint(x: 120, y: 110), via: ScreenVia.ax)))
        XCTAssertEqual(try? find("send", hit: "text", in: page).get().labels, ["Send", "Send now"], "the text in it is judged too")
        XCTAssertEqual(try? find("send", hit: "row", in: page).get().via, ScreenVia.ax, "an app may answer with the group around it")
    }

    /// Chromium answers a press of a page's button with success and may do nothing, so the mouse presses it.
    func testAButtonOfAChromiumPageTakesTheMouse() {
        var nodes = page
        nodes["icon"] = Node(role: "AXImage", parent: "send")
        nodes["label"] = Node(role: "AXGroup", parent: "send", actions: .names(["AXShowMenu"]))
        nodes["inner"] = Node(role: "AXStaticText", name: "Send", parent: "label")
        nodes["picture"] = Node(role: "AXImage", parent: "label")
        nodes["link"] = Node(role: "AXLink", name: "Send", parent: "row", actions: .names(["AXPress"]))
        func via(_ hit: String, of element: String = "send", role: String = "button", label: PressActions? = nil,
                 inPage: Bool = true, chromium: Bool = true) -> String? {
            var nodes = nodes
            if let label { nodes["label"]!.actions = label }
            return try? find(element, role: role, hit: hit, in: nodes, inPage: inPage, chromium: chromium).get().via
        }
        for hit in ["send", "text", "icon", "inner"] {
            XCTAssertEqual(via(hit), ScreenVia.mouse, hit)
            XCTAssertEqual(via(hit, inPage: false), ScreenVia.ax, "the toolbar: \(hit)")
            XCTAssertEqual(via(hit, chromium: false), ScreenVia.ax, "Safari or a native app: \(hit)")
        }
        XCTAssertEqual(via("inner", label: .names(["AXPress"])), ScreenVia.ax, "a control inside the button")
        XCTAssertEqual(via("inner", label: .unreadable), ScreenVia.ax)
        XCTAssertEqual(via("label"), ScreenVia.ax)
        XCTAssertEqual(via("picture"), ScreenVia.ax)
        XCTAssertEqual(via("row"), ScreenVia.ax, "the group around it")
        XCTAssertEqual(via("link", of: "link", role: "link"), ScreenVia.ax, "only buttons")
    }

    /// The switch is found again, and its name is judged, although only the text beside it has the name.
    func testASwitchNamedByTheTextBesideIt() {
        var nodes = edit("send") { ($0.name, $0.subrole, $0.titled) = (nil, "AXSwitch", "beside") }
        nodes["beside"] = Node(role: "AXStaticText", name: "Hide the Dock", parent: "row")
        XCTAssertEqual(try? find("send", role: "checkbox", name: "Hide the Dock", hit: "send", in: nodes).get().labels, ["Hide the Dock"])
        nodes["beside"]?.name = "Erase the disk"
        XCTAssertEqual(find("send", role: "checkbox", name: "Hide the Dock", hit: "send", in: nodes), .failure(.moved))
    }

    /// A look names a row and the switch in it by the row's text, so a press finds both by it again.
    func testARowAndItsSwitchNamedByTheTextInTheRow() {
        let long = "Open at Login " + String(repeating: "a", count: ScreenRules.maxName) + " Delete"
        let name = ScreenRules.oneLine(long, limit: ScreenRules.maxName)
        var nodes = [
            "window": Node(role: "AXWindow"),
            "row": Node(role: "AXRow", parent: "window", actions: .names(["AXShowMenu"]), children: ["cell"]),
            "cell": Node(role: "AXCell", parent: "row", children: ["text", "switch"]),
            "text": Node(role: "AXStaticText", parent: "cell", value: long),
            "switch": Node(role: "AXCheckBox", parent: "cell", actions: .names(["AXPress"])),
        ]
        let row = try? find("row", role: "row", name: name, hit: "text", in: nodes).get()
        XCTAssertEqual(row?.labels, [long])
        XCTAssertEqual(row?.via, ScreenVia.mouse, "a row has no press action")
        let toggle = try? find("switch", role: "checkbox", name: name, hit: "switch", in: nodes).get()
        XCTAssertEqual(toggle?.labels, [long])
        XCTAssertEqual(toggle?.via, ScreenVia.ax)
        nodes["text"]?.value = "Erase All Content"
        XCTAssertEqual(find("row", role: "row", name: name, hit: "text", in: nodes), .failure(.moved))
        XCTAssertEqual(find("switch", role: "checkbox", name: name, hit: "switch", in: nodes), .failure(.moved))
    }

    /// Chromium answers with what was there at an earlier hit test.
    func testAnOldAnswerOfChromiumIsNotPressed() {
        func settled(_ answers: String?...) -> String? {
            var left = answers
            return PressRules.settled(in: Tree(nodes: page), hit: { left.removeFirst() }, wait: { !left.isEmpty })
        }
        XCTAssertEqual(settled("send", "other", "other"), "other", "a dialog covers the button now")
        XCTAssertEqual(settled("send", "send", "other", "other"), "other", "the page answered late")
        XCTAssertEqual(settled("send", "send", "send"), "send")
        XCTAssertEqual(settled("send", "web", "web", "send", "send"), "send", "the whole page is no answer yet")
        XCTAssertNil(settled("send", "web", "web", "web"))
        XCTAssertNil(settled("send", "send", "other", "send", nil), "it keeps changing")
        XCTAssertNil(settled("send", "send"), "one answer is not enough")
    }

    func testAllOfALongNameIsJudged() {
        let start = String(repeating: "a", count: ScreenRules.maxName), long = start + " Delete"
        XCTAssertEqual(try? find("send", name: start, hit: "send", in: edit("send") { $0.name = long }).get().labels, [long])
        XCTAssertEqual(try? find("send", hit: "text", in: edit("text") { $0.name = long }).get().labels, ["Send", long])
    }

    func testAControlThatIsCovered() {
        XCTAssertEqual(find("send", hit: "other", in: page), .failure(.covered))
        XCTAssertEqual(find("send", hit: nil, in: page), .failure(.covered))
        XCTAssertEqual(find("send", hit: "web", in: page), .failure(.covered), "the bare page: the control moved away")
        XCTAssertEqual(find("send", hit: "window", in: page), .failure(.covered))
    }

    func testAControlThatChanged() {
        XCTAssertEqual(find("send", hit: "send", in: edit("send") { $0.name = "Delete" }), .failure(.moved))
        XCTAssertEqual(find("send", hit: "send", in: edit("send") { $0.role = "AXLink" }), .failure(.moved))
        XCTAssertEqual(find("send", hit: "send", in: edit("send") { $0.rect.size.width = 0 }), .failure(.moved))
        XCTAssertEqual(find("send", hit: "send", in: edit("send") { $0.rect.origin.x = 900 }), .failure(.moved), "scrolled off the display")
        XCTAssertEqual(find("send", hit: "send", in: edit("send") { $0.enabled = 0 }), .failure(.disabled))
        XCTAssertEqual(find("gone", hit: "send", in: page), .failure(.moved))
    }

    func testHowItIsPressed() {
        XCTAssertEqual(try? find("send", hit: "send", in: edit("send") { $0.actions = .names(["AXShowMenu"]) }).get().via, ScreenVia.mouse)
        XCTAssertEqual(try? find("send", hit: "send", in: edit("send") { $0.actions = .notImplemented }).get().via, ScreenVia.mouse)
        XCTAssertEqual(find("send", hit: "send", in: edit("send") { $0.actions = .unreadable }), .failure(.noPress))
    }

    /// A styled web radio hides its input; the label it draws takes the click.
    func testAStyledRadio() {
        var nodes = page
        nodes["choice"] = Node(role: "AXGroup", parent: "web")
        nodes["radio"] = Node(role: "AXRadioButton", name: "Green", parent: "choice", actions: .names(["AXPress"]))
        nodes["drawn"] = Node(role: "AXStaticText", name: "Green", parent: "choice")
        nodes["blue"] = Node(role: "AXStaticText", name: "Blue", parent: "choice")
        XCTAssertEqual(try? find("radio", role: "radio", name: "Green", hit: "drawn", in: nodes).get().via, ScreenVia.ax)
        XCTAssertEqual(find("radio", role: "radio", name: "Green", hit: "blue", in: nodes), .failure(.covered))
        nodes["radio"]?.actions = .names([])
        XCTAssertEqual(find("radio", role: "radio", name: "Green", hit: "drawn", in: nodes), .failure(.noPress), "a click would land on the label")
    }

    /// Chrome's empty group over its tabs lets a press through; the same
    /// group in a page or a sheet is a dialog's backdrop.
    func testAnEmptyLayer() {
        var nodes = page
        nodes["tab"] = Node(role: "AXRadioButton", name: "Inbox", parent: "window", actions: .names(["AXPress"]))
        nodes["layer"] = Node(role: "AXGroup", parent: "window")
        XCTAssertNotNil(try? find("tab", role: "radio", name: "Inbox", hit: "layer", in: nodes).get())
        for (why, change) in [
            ("in a page", { $0.parent = "web" }), ("named", { $0.name = "Ad" }), ("with content", { $0.children = ["text"] }),
            ("takes clicks", { $0.actions = .names(["AXPress"]) }), ("of another window", { $0.parent = nil }),
        ] as [(String, (inout Node) -> Void)] {
            var changed = nodes
            change(&changed["layer"]!)
            XCTAssertEqual(find("tab", role: "radio", name: "Inbox", hit: "layer", in: changed), .failure(.covered), why)
        }
    }

    func testEveryLabelMustHaveBeenJudged() {
        XCTAssertTrue(PressRules.judged(["Send"], by: ["Send", "Send now"]))
        XCTAssertFalse(PressRules.judged(["Send", "Delete"], by: ["Send"]))
    }

    // MARK: The user's own input

    func testWhoseInputCounts() {
        func counts(_ type: CGEventType, userData: Int64 = 0, key: UInt16 = 0, to target: Int = 5, momentum: Int64 = 0, ignore: Int = 9, over owner: Int? = 5) -> Bool {
            PressRules.counts(type, userData: userData, keyCode: key, targetPid: target, momentum: momentum, ignore: ignore, owner: { owner })
        }
        for type in [CGEventType.leftMouseDown, .rightMouseDown, .otherMouseDown, .scrollWheel] {
            XCTAssertTrue(counts(type))
            XCTAssertTrue(counts(type, over: nil), "no window is known there")
            XCTAssertFalse(counts(type, over: 9), "on Voxt's window")
            XCTAssertFalse(counts(type, userData: InjectedEvent.marker), "the helper's own")
        }
        XCTAssertFalse(counts(.scrollWheel, momentum: 2), "the rest of a flick from before")
        XCTAssertTrue(counts(.leftMouseDown, momentum: 2), "another event has no such phase")
        XCTAssertTrue(counts(.keyDown))
        XCTAssertFalse(counts(.keyDown, to: 9), "typed into Voxt")
        XCTAssertFalse(counts(.keyDown, key: KeyCode.globe))
        XCTAssertFalse(counts(.keyDown, userData: InjectedEvent.marker))
        XCTAssertFalse(counts(.mouseMoved))
        XCTAssertTrue(counts(.leftMouseDown, ignore: 0, over: 0))
    }

    // MARK: PressGate

    private final class Act {
        /// Whether macOS shows a dialog of its own.
        var asks = false
        private(set) lazy var gate = PressGate(prompt: { self.asks })
        var answers: [ScreenActResult] = []
        var released = 0
        var posted = 0

        init(watch: Bool = true) {
            gate.watch(watch)
        }
        func begin(_ job: String = "a") throws { try gate.begin(job) { self.answers.append($0) } }
        func press() -> ScreenActResult? {
            gate.post("a", via: ScreenVia.mouse, release: { self.released += 1 }, event: { self.posted += 1 })
        }
    }

    private let done = ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.mouse)

    /// The dialog came after the last check of the control.
    func testNothingIsPressedWhileMacOSAsksTheUser() throws {
        let act = Act()
        try act.begin()
        act.asks = true
        let refused = act.press()
        XCTAssertEqual(refused, ScreenActResult(.systemPrompt))
        XCTAssertEqual(refused?.result, ScreenOutcome.viewChanged)
        XCTAssertEqual(act.posted, 0)
        XCTAssertTrue(act.gate.userInput())
        XCTAssertEqual(act.press()?.reason, ScreenReason.userInput, "the user's input comes first")
    }

    /// The click went out, so it is done; the next look ends the task.
    func testADialogThatComesAfterThePressLeavesItDone() throws {
        let act = Act()
        try act.begin()
        XCTAssertNil(act.press())
        act.asks = true
        act.gate.letGo("a")
        act.gate.deliver("a", done)
        act.gate.finish("a", done.compared { act.gate.stopped("a") == nil ? ScreenChange(change: ScreenChanged.seen, checked: ScreenChecked.control) : nil })
        XCTAssertEqual(act.released, 1)
        XCTAssertEqual(act.answers.map(\.result), [ScreenOutcome.done])
        XCTAssertEqual(act.answers.first?.change, ScreenChanged.seen)
    }

    func testAPressIsReleasedAndAnsweredOnce() throws {
        let act = Act()
        try act.begin()
        XCTAssertThrowsError(try act.begin("b"), "one at a time")
        XCTAssertNil(act.press())
        act.gate.finish("a", done)
        act.gate.finish("a", done)
        XCTAssertFalse(act.gate.cancel("a"))
        XCTAssertEqual(act.answers, [done])
        XCTAssertEqual(act.released, 1)
        try act.begin("b")
    }

    func testACancelBeforeThePress() throws {
        let act = Act()
        try act.begin()
        XCTAssertTrue(act.gate.cancel("a"))
        XCTAssertNotNil(act.press())
        act.gate.finish("a", done)
        XCTAssertEqual(act.posted, 0)
        XCTAssertEqual(act.answers.map(\.reason), [ScreenReason.cancelled])
    }

    /// The control may have been pressed, so it is never refused.
    func testACancelAfterThePress() throws {
        let act = Act()
        try act.begin()
        XCTAssertNil(act.press())
        XCTAssertTrue(act.gate.cancel("a"))
        act.gate.finish("a", done)
        XCTAssertEqual(act.answers.map(\.result), [ScreenOutcome.unsure])
        XCTAssertEqual(act.released, 1)
    }

    /// The press is known to be done, and only its change is not.
    func testACancelWhileAChangeIsLookedFor() throws {
        let act = Act()
        try act.begin()
        XCTAssertNil(act.press())
        act.gate.deliver("b", done)
        act.gate.deliver("a", done)
        XCTAssertTrue(act.gate.cancel("a"))
        XCTAssertEqual(act.answers, [done])
        try act.begin()
        XCTAssertNil(act.press())
        XCTAssertTrue(act.gate.cancel("a"))
        XCTAssertEqual(act.answers.last?.result, ScreenOutcome.unsure, "nothing is left of the act before")
    }

    /// A button that only takes the focus did nothing, but a text field did.
    func testTheFocusThatAClickMovesByItself() {
        var tree = Tree(nodes: page)
        for (id, role) in [("page", "AXWebArea"), ("around", "AXGroup"), ("button", "AXButton"), ("text", "AXTextField"), ("dialog", "AXTextField")] {
            tree.nodes[id] = Node(role: role, parent: ["button": "around", "text": "around", "around": "page"][id])
        }
        func takes(_ focus: String, _ pressed: String) -> Bool { ChangeRules.takesFocus(focus, pressed: pressed, in: tree) }
        XCTAssertTrue(takes("button", "button"))
        XCTAssertTrue(takes("page", "button"), "a button that takes no focus")
        XCTAssertFalse(takes("text", "text"))
        XCTAssertFalse(takes("dialog", "button"))
        XCTAssertFalse(takes("text", "around"), "it leads into the field")
    }

    /// The button comes up before the helper looks for a change, and a stop
    /// or an exit meanwhile neither waits nor lets it up again.
    func testTheButtonIsUpWhileAChangeIsLookedFor() throws {
        for exits in [false, true] {
            let act = Act()
            try act.begin()
            XCTAssertNil(act.press())
            act.gate.letGo("b")
            XCTAssertEqual(act.released, 0, "another job's")
            act.gate.letGo("a")
            XCTAssertEqual(act.released, 1)
            XCTAssertNil(act.gate.stopped("a"), "it still looks")
            if exits { act.gate.close() } else { XCTAssertTrue(act.gate.cancel("a")) }
            XCTAssertNotNil(act.gate.stopped("a"))
            XCTAssertEqual(act.answers.map(\.result), exits ? [] : [ScreenOutcome.unsure])
            act.gate.letGo("a")
            act.gate.finish("a", done)
            XCTAssertEqual(act.released, 1)
        }
    }

    func testTheUsersInput() throws {
        let act = Act()
        try act.begin()
        XCTAssertTrue(act.gate.userInput())
        XCTAssertFalse(act.gate.userInput(), "told once per watch")
        XCTAssertEqual(act.press()?.reason, ScreenReason.userInput)
        act.gate.finish("a", ScreenActResult(.unanswered))
        XCTAssertEqual(act.answers.map(\.reason), [ScreenReason.userInput])
        XCTAssertEqual(act.posted, 0)

        act.gate.watch(true)
        try act.begin()
        XCTAssertNil(act.press(), "a new watch forgets it")
        _ = act.gate.userInput()
        act.gate.finish("a", done)
        XCTAssertEqual(act.answers.last, done, "input after the press does not undo it")
    }

    func testNothingWithoutAWatch() throws {
        XCTAssertThrowsError(try Act(watch: false).begin())
        for on in [false, true] {
            let act = Act()
            try act.begin()
            act.gate.watch(on)
            XCTAssertEqual(act.press()?.result, ScreenOutcome.failed, "the watch it began with is over")
            XCTAssertEqual(act.posted, 0)
        }
    }

    func testAnExitReleasesTheButton() throws {
        let act = Act()
        try act.begin()
        XCTAssertNil(act.press())
        act.gate.close()
        XCTAssertEqual(act.released, 1)
        XCTAssertNotNil(act.press())
        act.gate.finish("a", done)
        XCTAssertEqual(act.released, 1)
    }

    /// Many stops against a press: whoever is first, the answer fits.
    func testAStopAndAPressAtOnce() throws {
        for _ in 0..<500 {
            let gate = PressGate()
            let lock = NSLock()
            nonisolated(unsafe) var answers: [ScreenActResult] = []
            nonisolated(unsafe) var posted = 0
            nonisolated(unsafe) var released = 0
            gate.watch(true)
            try gate.begin("a") { r in lock.withLock { answers.append(r) } }
            DispatchQueue.concurrentPerform(iterations: 2) { i in
                if i == 0 { _ = gate.cancel("a") } else {
                    let why = gate.post("a", via: ScreenVia.mouse, release: { released += 1 }, event: { posted += 1 })
                    gate.finish("a", why ?? ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.mouse))
                }
            }
            XCTAssertEqual(answers.count, 1)
            XCTAssertEqual(released, posted)
            XCTAssertEqual(answers.first?.result == ScreenOutcome.refused, posted == 0)
        }
    }
}
