import CoreGraphics
import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// screen.look's rules on pretend trees and displays: the cases of SGLive's
/// Python tests (examples/sglive/tests/test_desktop.py) and the limits.
final class ScreenRulesTests: XCTestCase {
    struct Node {
        var role = "AXGroup"
        var title: String?
        var rect: CGRect? = CGRect(x: 10, y: 10, width: 20, height: 20)
        var children: [String]?
        var visible: [String]?
        var strings: [String: String] = [:]
        var numbers: [String: Int] = ["AXEnabled": 1]
        var links: [String: String] = [:]
        /// AXVisibleRows of a list.
        var rows: [String]?
    }

    struct Tree: ScreenTree {
        var nodes: [String: Node]

        func string(_ e: String, _ attribute: String) -> String? {
            switch attribute {
            case "AXRole": return nodes[e]?.role
            case "AXTitle": return nodes[e]?.title
            default: return nodes[e]?.strings[attribute]
            }
        }
        func number(_ e: String, _ attribute: String) -> Int? { nodes[e]?.numbers[attribute] }
        func elements(_ e: String, _ attribute: String) -> [String]? {
            switch attribute {
            case "AXVisibleChildren": return nodes[e]?.visible
            case "AXVisibleRows": return nodes[e]?.rows
            default: return nodes[e]?.children
            }
        }
        func element(_ e: String, _ attribute: String) -> String? {
            attribute == "AXParent" ? nodes.first { $0.value.children?.contains(e) == true }?.key : nodes[e]?.links[attribute]
        }
        func rect(_ e: String) -> CGRect? { nodes[e]?.rect }
    }

    let display = CGRect(x: 0, y: 0, width: 800, height: 600)

    private func button(_ title: String?, _ rect: CGRect? = CGRect(x: 10, y: 10, width: 20, height: 20)) -> Node {
        Node(role: "AXButton", title: title, rect: rect)
    }

    private func look(_ nodes: [String: Node], on display: CGRect? = nil,
                      now: () -> Double = { 0 }) -> (listed: [ListedControl<String>], cut: Bool) {
        ScreenRules.controls(of: "window", in: Tree(nodes: nodes), display: display ?? self.display, now: now)
    }

    /// A task begins in the app that the user spoke in, and never on Voxt.
    func testWhichAppALookRefuses() {
        func refuses(_ pid: Int, front: Int? = nil) -> Bool { ScreenLookParams(hide: 9, front: front).refuses(pid) != nil }
        XCTAssertFalse(refuses(5))
        XCTAssertFalse(refuses(5, front: 0))
        XCTAssertFalse(refuses(5, front: 5))
        XCTAssertEqual(ScreenLookParams(hide: 9, front: 6).refuses(5)?.data, .object(["reason": .string("another_app")]), "the app tells the user why")
        XCTAssertEqual(ScreenTargetResult(.anotherApp).reason, "another_app", "a spoken key")
        XCTAssertEqual(ScreenTargetResult(.systemPrompt).reason, "system_prompt")
        XCTAssertNil(ScreenTargetResult(.anotherView).reason)
        XCTAssertTrue(refuses(9), "Voxt itself")
        XCTAssertTrue(refuses(0))
    }

    /// The model sees only number, role and name, so two "Call mom" links
    /// come in the order the screen shows; a page's come before the browser's.
    func testSameNamesReadTopToBottom() {
        for (content, want) in [("AXWebArea", ["link1", "link2", "toolbar"]), ("AXGroup", ["toolbar", "link1", "link2"])] {
            func link(_ y: CGFloat) -> Node { Node(role: "AXLink", title: "Call mom", rect: CGRect(x: 60, y: y, width: 65, height: 18)) }
            let found = look([
                "window": Node(role: "AXWindow", children: ["toolbar", "content"]),
                "toolbar": link(8),
                "content": Node(role: content, children: ["top", "bottom"]),
                // A breadth-first walk reaches the bottom link first.
                "top": Node(children: ["span"]),
                "span": Node(children: ["link1"]),
                "link1": link(98),
                "bottom": Node(children: ["link2"]),
                "link2": link(138),
            ])
            XCTAssertEqual(found.listed.map(\.element), want, content)
            XCTAssertEqual(found.listed.map(\.inPage), want.map { content == "AXWebArea" && $0 != "toolbar" }, content)
            XCTAssertFalse(found.cut)
        }
    }

    /// System Settings names its switches and pop-up buttons only by the text beside them.
    func testATextBesideAControlNamesIt() {
        func named(_ role: String, _ y: CGFloat, by title: String, own: String? = nil, subrole: String = "", value: Int = 1) -> Node {
            Node(role: role, title: own, rect: CGRect(x: 60, y: y, width: 40, height: 20), strings: ["AXSubrole": subrole],
                 numbers: ["AXEnabled": 1, "AXValue": value], links: ["AXTitleUIElement": title])
        }
        let found = look([
            "window": Node(role: "AXWindow", children: ["hide", "size", "button", "own", "field", "gone"]),
            "text": Node(role: "AXStaticText", strings: ["AXValue": "Hide  the Dock"]),
            "titled": Node(role: "AXStaticText", title: "Size"),
            "secret": Node(role: "AXTextField", strings: ["AXValue": "what the user wrote"]),
            "hide": named("AXCheckBox", 10, by: "text", subrole: "AXSwitch"),
            "size": named("AXPopUpButton", 40, by: "titled"),
            "button": named("AXButton", 70, by: "text", subrole: "AXSwitch", value: 0),
            "own": named("AXCheckBox", 100, by: "text", own: "Own name"),
            "field": named("AXCheckBox", 130, by: "secret"),
            "gone": named("AXCheckBox", 160, by: "missing"),
        ])
        let want = [("checkbox", "Hide the Dock", "checked"), ("dropdown", "Size", ""), ("checkbox", "Hide the Dock", "unchecked"),
                    ("checkbox", "Own name", "checked")]
        XCTAssertEqual(found.listed.map(\.element), ["hide", "size", "button", "own"])
        XCTAssertEqual(found.listed.map { "\($0.control.role) \($0.control.name) \($0.control.state)" }, want.map { "\($0.0) \($0.1) \($0.2)" })
    }

    /// System Settings as it answers: rows and switches have no title and
    /// do not say whether they are enabled.
    private func settings(_ content: String, switchRole: String = "AXCheckBox", subrole: String = "") -> [String: Node] {
        var nodes = [
            "window": Node(role: "AXWindow", children: ["content"]),
            "content": Node(role: content, children: ["list", "add"]),
            "list": Node(role: "AXOutline", children: ["general row", "login row", "secret row", "icon row", "file row"]),
            "add": button("Add"),
            "general": Node(role: "AXStaticText", strings: ["AXValue": "Appearance"]),
            "login": Node(role: "AXStaticText", strings: ["AXValue": "Open  at Login"]),
            "secret": Node(role: "AXTextField", strings: ["AXSubrole": "AXSecureTextField", "AXValue": "hunter2"], numbers: ["AXEnabled": 0]),
            "icon": Node(role: "AXImage"),
            "file": Node(role: "AXTextField", strings: ["AXValue": "notes.txt"], numbers: ["AXEnabled": 0]),
            "switch": Node(role: switchRole, rect: CGRect(x: 80, y: 12, width: 10, height: 6), strings: ["AXSubrole": subrole], numbers: ["AXValue": 1]),
        ]
        for (i, name) in ["general", "login", "secret", "icon", "file"].enumerated() {
            nodes["\(name) row"] = Node(role: "AXRow", rect: CGRect(x: 0, y: 10 * i, width: 100, height: 10), children: ["\(name) cell"], numbers: [:])
            nodes["\(name) cell"] = Node(role: "AXCell", children: name == "login" ? ["login", "switch"] : [name])
        }
        return nodes
    }

    func testARowAndItsSwitchAreNamedByTheTextInTheRow() {
        for (role, subrole) in [("AXCheckBox", ""), ("AXButton", "AXSwitch")] {
            func listed(_ content: String) -> [String] {
                look(settings(content, switchRole: role, subrole: subrole)).listed.map { "\($0.control.role) \($0.control.name) \($0.control.state)" }.sorted()
            }
            XCTAssertEqual(listed("AXGroup"), ["button Add ", "checkbox Open at Login checked", "row Appearance ", "row Open at Login ", "row notes.txt "])
            XCTAssertEqual(listed("AXWebArea"), ["button Add "], "a page's rows and checkboxes need a name of their own")
        }
    }

    func testTheNearestNameOfASwitchWins() {
        var nodes = settings("AXGroup")
        func name() -> String? { look(nodes).listed.first { $0.element == "switch" }?.control.name }
        nodes["login row"]?.title = "Login items"
        XCTAssertEqual(name(), "Login items")
        nodes["switch"]?.links["AXTitleUIElement"] = "general"
        XCTAssertEqual(name(), "Appearance", "the text that the app says is its title")
        nodes["switch"]?.title = "Own name"
        XCTAssertEqual(name(), "Own name")
    }

    /// Only the rows on screen are visited, and they are cut before the buttons.
    func testALongListKeepsPlacesForTheButtons() {
        let rows = (0..<ScreenRules.maxElements * 2).map { "row\($0)" }
        for shown in [10, 70] {
            var nodes = Dictionary(uniqueKeysWithValues: rows.map { ($0, Node(role: "AXRow", title: $0)) })
            nodes["window"] = Node(role: "AXWindow", children: ["list", "group"])
            nodes["list"] = Node(role: "AXTable", children: rows + ["header"], links: ["AXHeader": "header"], rows: rows.suffix(shown))
            nodes["header"] = Node(children: ["sort"])
            nodes["sort"] = button("Date")
            nodes["group"] = Node(children: ["reply"])
            nodes["reply"] = button("Reply")
            let found = look(nodes)
            XCTAssertEqual(Set(found.listed.prefix(2).map(\.control.name)), ["Date", "Reply"])
            XCTAssertEqual(found.listed.dropFirst(2).map(\.control.name), Array(rows.suffix(shown).prefix(ScreenRules.maxControls - 2)))
            XCTAssertEqual(found.cut, shown == 70)
        }
    }

    func testAPageComesFirstAndAFullToolbarCannotCrowdItOut() {
        let tools = (0..<ScreenRules.maxControls + 10).map { "tool\($0)" }
        var nodes = Dictionary(uniqueKeysWithValues: tools.map { ($0, button($0)) })
        nodes["window"] = Node(role: "AXWindow", children: tools + ["web"])
        nodes["web"] = Node(role: "AXWebArea", children: ["buy", "buy twice"])
        nodes["buy"] = button("buy")
        nodes["buy twice"] = button("buy") // Chromium lists it again under another element
        let found = look(nodes)
        XCTAssertEqual(found.listed.prefix(2).map(\.control.name), ["buy", "tool0"])
        XCTAssertEqual(found.listed.count, ScreenRules.maxControls)
        XCTAssertTrue(found.cut, "the toolbar's last controls are missing")
    }

    func testLimits() {
        func page(_ count: Int) -> [String: Node] {
            let names = (0..<count).map { "b\($0)" }
            var nodes = Dictionary(uniqueKeysWithValues: names.map { ($0, button($0)) })
            nodes["window"] = Node(role: "AXWebArea", children: names)
            return nodes
        }
        let full = look(page(ScreenRules.maxControls))
        XCTAssertEqual(full.listed.count, ScreenRules.maxControls)
        XCTAssertFalse(full.cut, "every control is listed")
        let over = look(page(ScreenRules.maxControls + 1))
        XCTAssertEqual(over.listed.count, ScreenRules.maxControls)
        XCTAssertTrue(over.cut)

        // The last of many elements is a button that no visit reaches.
        let groups = (0..<ScreenRules.maxElements).map { "g\($0)" }
        var many = Dictionary(uniqueKeysWithValues: groups.map { ($0, Node()) })
        many["window"] = Node(role: "AXWindow", children: groups + ["last"])
        many["last"] = button("Last")
        let long = look(many)
        XCTAssertEqual(long.listed.count, 0)
        XCTAssertTrue(long.cut)

        // Each reading of the clock takes 100 ms: two elements fit in 250 ms.
        var t = -100.0
        let slow = look(page(10), now: { t += 100; return t })
        XCTAssertEqual(slow.listed.map(\.element), ["b0"])
        XCTAssertTrue(slow.cut)
    }

    func testWhatIsNoControl() {
        let found = look([
            "window": Node(role: "AXWindow", children: ["hidden", "disabled", "password", "unnamed", "flat", "off", "group", "table"]),
            "hidden": Node(role: "AXGroup", children: ["inside"], numbers: ["AXHidden": 1]),
            "inside": button("Inside a hidden group"),
            "disabled": Node(role: "AXButton", title: "Disabled", numbers: ["AXEnabled": 0]),
            "password": Node(role: "AXTextField", title: "Password", strings: ["AXSubrole": "AXSecureTextField"]),
            "unnamed": button(nil),
            "flat": button("Flat", CGRect(x: 10, y: 10, width: 20, height: -5)),
            "off": button("Off the display", CGRect(x: 790, y: 10, width: 40, height: 20)),
            "group": Node(title: "A group"),
            // Only the rows in view, though the table has more.
            "table": Node(role: "AXTable", children: ["row1", "row2"], visible: ["row2"]),
            "row1": Node(role: "AXRow", title: "Row 1"),
            "row2": Node(role: "AXRow", title: "Row 2"),
        ])
        XCTAssertEqual(found.listed.map(\.element), ["row2"])
    }

    /// The document in TextEdit is a text area without AXEnabled.
    func testAControlWithoutAnEnabledStateIsListed() {
        let found = look([
            "window": Node(role: "AXWindow", children: ["document"]),
            "document": Node(role: "AXTextArea", numbers: [:]),
        ])
        XCTAssertEqual(found.listed.map(\.element), ["document"])
    }

    func testNamesAndStates() {
        let found = look([
            "window": Node(role: "AXWindow", children: ["close", "field", "menu", "long", "on", "off", "mixed", "box"]),
            "close": Node(role: "AXButton", strings: ["AXSubrole": "AXCloseButton"]),
            "field": Node(role: "AXTextField"),
            "menu": Node(role: "AXPopUpButton", title: " \n", strings: ["AXDescription": "Paper  \n size"]),
            "long": button(String(repeating: "x", count: 150)),
            "on": Node(role: "AXCheckBox", title: "On", numbers: ["AXEnabled": 1, "AXValue": 1]),
            "off": Node(role: "AXRadioButton", title: "Off", numbers: ["AXEnabled": 1, "AXValue": 0]),
            "mixed": Node(role: "AXCheckBox", title: "Mixed", numbers: ["AXEnabled": 1, "AXValue": 2]),
            "box": Node(role: "AXTextArea", title: "Box", numbers: ["AXEnabled": 1, "AXValue": 1]),
        ])
        XCTAssertEqual(found.listed.map(\.control.role), ["button", "field", "dropdown", "button", "checkbox", "radio", "checkbox", "text"])
        XCTAssertEqual(found.listed.map(\.control.name),
                       ["Close window", "Text field", "Paper size", String(repeating: "x", count: 100), "On", "Off", "Mixed", "Box"])
        XCTAssertEqual(found.listed.map(\.control.state), ["", "", "", "", "checked", "unchecked", "", ""])
    }

    /// Places are from the display's corner, also left of the main display.
    func testPlacesOnASecondDisplay() {
        let found = look([
            "window": Node(role: "AXWindow", children: ["here", "there"]),
            "here": button("Here", CGRect(x: -1900, y: 120, width: 50, height: 20.5)),
            "there": button("There", CGRect(x: 10, y: 120, width: 50, height: 20)),
        ], on: CGRect(x: -1920, y: 100, width: 1920, height: 1080))
        XCTAssertEqual(found.listed.map(\.control.rect), [[20, 20, 70, 40.5]])
    }

    func testHasPage() {
        var nodes = ["window": Node(role: "AXWindow", children: ["group"]), "group": Node(children: ["web"]), "web": Node(role: "AXWebArea")]
        XCTAssertFalse(ScreenRules.hasPage("window", in: Tree(nodes: nodes)), "the page has no content yet")
        nodes["web"]?.children = ["text"]
        XCTAssertTrue(ScreenRules.hasPage("window", in: Tree(nodes: nodes)))
    }

    // MARK: ScreenTarget

    private let left: (id: UInt32, bounds: CGRect) = (id: 1, bounds: CGRect(x: 0, y: 0, width: 1440, height: 900))
    private let right: (id: UInt32, bounds: CGRect) = (id: 2, bounds: CGRect(x: 1440, y: 0, width: 1920, height: 1080))

    private func target(_ windows: [(id: UInt32, bounds: CGRect)], focused: CGRect? = nil,
                        displays: [(id: UInt32, bounds: CGRect)]? = nil, last: UInt32 = 0) -> ScreenTarget? {
        ScreenTarget(pid: 9, windows: windows, focused: focused, displays: displays ?? [left, right], last: last)
    }

    func testTheFocusedWindowIsTheTarget() {
        let page = CGRect(x: 100, y: 100, width: 800, height: 600)
        let suggestions = CGRect(x: 200, y: 150, width: 400, height: 200)
        XCTAssertEqual(target([(id: 5, bounds: suggestions), (id: 4, bounds: page)], focused: page)?.window, 4)
        XCTAssertEqual(target([(id: 5, bounds: suggestions), (id: 4, bounds: page)])?.window, 5, "else the frontmost")
    }

    func testTheDisplayWithMostOfTheWindow() {
        XCTAssertEqual(target([(id: 4, bounds: CGRect(x: 1300, y: 0, width: 600, height: 400))])?.displayID, 2)
        XCTAssertEqual(target([(id: 4, bounds: CGRect(x: 1000, y: 0, width: 600, height: 400))])?.displayID, 1)
        XCTAssertNil(target([(id: 4, bounds: CGRect(x: 3360, y: 0, width: 600, height: 400))]), "still slides in")
        XCTAssertNil(target([], displays: []))
        XCTAssertNil(target([], displays: [(id: 1, bounds: .zero)]), "just unplugged")
        let none = target([])
        XCTAssertEqual(none?.window, 0, "an app without a window")
        XCTAssertEqual(none?.displayID, 1)
    }

    /// A click on the wallpaper brings Finder to the front without a window.
    func testAnAppWithoutAWindowKeepsTheDisplayOfTheLastLook() {
        for displays in [[left, right], [right, left]] {
            for last in [left, right] {
                let kept = target([], displays: displays, last: last.id)
                XCTAssertEqual(kept?.displayID, last.id)
                XCTAssertEqual(kept?.display, last.bounds)
            }
        }
        XCTAssertEqual(target([], displays: [left], last: 2)?.displayID, 1, "unplugged")
        XCTAssertEqual(target([(id: 4, bounds: left.bounds)], last: 2)?.displayID, 1, "a window decides itself")
    }

    func testTheWindowIdChangesWithWindowPlaceAndDisplay() {
        let at = CGRect(x: 100, y: 100, width: 800, height: 600)
        let first = target([(id: 4, bounds: at)])
        XCTAssertNotNil(first)
        XCTAssertEqual(first?.id, target([(id: 4, bounds: at)])?.id)
        XCTAssertNotEqual(first?.id, target([(id: 5, bounds: at)])?.id)
        XCTAssertEqual(first.map { $0.id.hasPrefix("\($0.pid)/4/") }, true, "SGLive's gateway takes the window from it")
        XCTAssertNotEqual(first?.id, target([(id: 4, bounds: at.offsetBy(dx: 1, dy: 0))])?.id)
        XCTAssertNotEqual(first?.id, target([(id: 4, bounds: at)], displays: [right, (id: 3, bounds: left.bounds)])?.id)
    }

    func testThePictureIs1280Wide() {
        let size = target([])?.imageSize
        XCTAssertEqual(size?.width, 1280)
        XCTAssertEqual(size?.height, 800)
    }
}
