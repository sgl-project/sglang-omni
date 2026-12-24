import CoreGraphics
import Foundation
import XCTest
@testable import VoxtNewHelperKit

/// The rules of screen.act's "type", "key" and "open_app", without a screen.
final class InputRulesTests: XCTestCase {
    // MARK: Fields

    private struct Field: FieldReader {
        var strings: [String: FieldAnswer<String>] = [:]
        var flags: [String: FieldAnswer<Bool>] = [:]
        var named: Set<String> = []
        var writable: Set<String> = []

        init(_ role: String, subrole: FieldAnswer<String> = .missing, flags: [String: FieldAnswer<Bool>] = [:], named: Set<String> = [],
             writable: Set<String> = []) {
            strings = ["AXRole": .value(role), "AXSubrole": subrole]
            (self.flags, self.named, self.writable) = (flags, named, writable)
        }

        func string(_ attribute: String) -> FieldAnswer<String> { strings[attribute] ?? .missing }
        func flag(_ attribute: String) -> FieldAnswer<Bool> { flags[attribute] ?? .missing }
        func has(_ attribute: String) -> Bool { named.contains(attribute) }
        func settable(_ attribute: String) -> Bool { writable.contains(attribute) }
    }

    func testWhatTakesText() {
        let takes: [(Field, Bool)] = [
            (Field("AXTextField", writable: ["AXValue"]), true), (Field("AXTextArea"), false),
            (Field("AXTextField", flags: ["AXEditable": .unanswered]), false),
            (Field("AXTextField", flags: ["AXIsEditable": .value(true)]), true),
            (Field("AXGroup", named: ["AXEditableAncestor"]), true),
        ]
        for (field, chromium) in takes { XCTAssertNil(FieldRules.refusal(field, chromium: chromium)) }
        for role in ["AXWebArea", "AXButton", "AXLink", "AXList", "AXCheckBox", "AXStaticText", "AXGroup"] {
            XCTAssertEqual(FieldRules.refusal(Field(role), chromium: false), .noField, role)
        }
        XCTAssertEqual(FieldRules.refusal(Field("AXTextField"), chromium: true), .noField, "a page's read-only field")
        XCTAssertEqual(FieldRules.refusal(Field("AXTextField", flags: ["AXEnabled": .value(false)], writable: ["AXValue"]), chromium: false), .noField)
        XCTAssertEqual(FieldRules.refusal(Field("AXTextArea", flags: ["AXEditable": .value(false)]), chromium: false), .noField)
    }

    func testPasswordFields() {
        let secret = Field("AXTextField", subrole: .value("AXSecureTextField"), writable: ["AXValue"])
        XCTAssertEqual(FieldRules.refusal(secret, chromium: false), .secure)
        XCTAssertFalse(FieldRules.isEditable(secret))
        let silent = Field("AXTextField", subrole: .unanswered, writable: ["AXValue"])
        XCTAssertEqual(FieldRules.refusal(silent, chromium: false), .unknownField)
        XCTAssertFalse(FieldRules.isEditable(silent))
    }

    func testOnlyASureFieldExemptsADelete() {
        XCTAssertTrue(FieldRules.isEditable(Field("AXTextField", writable: ["AXValue"])))
        XCTAssertFalse(FieldRules.isEditable(Field("AXTextField")))
        XCTAssertFalse(FieldRules.isEditable(Field("AXTextField", flags: ["AXEnabled": .unanswered], writable: ["AXValue"])))
        XCTAssertFalse(FieldRules.isEditable(Field("AXList", writable: ["AXValue"])))
    }

    func testTheFocusOfALookOrOfVoxtsOwnAct() {
        var trail = FocusTrail<String>("list")
        XCTAssertNil(refusal(trail, "list"))
        XCTAssertEqual(refusal(trail, "field"), .focusMoved, "the page moved it")
        XCTAssertEqual(refusal(trail, nil), .focusMoved)
        XCTAssertFalse(trail.mayPass(.noField))
        XCTAssertTrue(trail.mayPass(.voxtFocus))
        XCTAssertNil(refusal(FocusTrail(nil), nil))

        trail.acted(settled: 80) // Voxt pressed Command+l
        XCTAssertNil(refusal(trail, "field"))
        XCTAssertFalse(trail.mayMove(from: "list", same: ==), "keys have their own time to settle")
        XCTAssertTrue(trail.mayPass(.noField))
        XCTAssertFalse(trail.mayPass(.secure))
        let read = trail
        trail.moved(to: "field", read: read)
        XCTAssertNil(refusal(trail, "field"))
        XCTAssertEqual(refusal(trail, "list"), .focusMoved, "one act explains one move")

        trail.acted(settled: 200)
        trail.moved(to: "old", read: read)
        XCTAssertNil(refusal(trail, "new"), "an act that ended meanwhile keeps its effect")
    }

    private func refusal(_ trail: FocusTrail<String>, _ now: String?) -> ScreenMiss? {
        trail.refusal(now, within: { $0.hasPrefix($1) }, same: ==)
    }

    func testTheFocusAfterAClick() {
        var trail = FocusTrail<String>("body")
        trail.clicked(settled: 80, field: nil) // a button that may open a field
        XCTAssertTrue(trail.mayMove(from: "body", same: ==))
        XCTAssertFalse(trail.mayMove(from: "search", same: ==))
        XCTAssertNil(refusal(trail, "body"), "a button need not take the focus")

        trail.clicked(settled: 80, field: "search")
        XCTAssertEqual(refusal(trail, "body"), .notFocused, "the click missed, and the old field would take the text")
        XCTAssertEqual(refusal(trail, nil), .notFocused)
        XCTAssertTrue(trail.mayPass(.notFocused))
        XCTAssertNil(refusal(trail, "search"))
        XCTAssertNil(refusal(trail, "search/line"))
        XCTAssertFalse(trail.mayMove(from: "body", same: ==))

        trail.moved(to: "search", read: trail)
        XCTAssertFalse(trail.mayMove(from: "search", same: ==))
        trail.clicked(settled: 90, field: "search")
        trail.acted(settled: 200) // Tab
        XCTAssertNil(refusal(trail, "next"), "a later act can leave the clicked field")
    }

    func testWhereTheKeyboardGoes() {
        func found(_ own: FieldAnswer<String>, _ system: (element: String, pid: Int)?) -> String {
            switch FocusFound(app: 7, own: own, system: system, voxt: [1, 2]) {
            case .element(let e): e ?? "nothing"
            case .voxt: "voxt"
            case .elsewhere: "elsewhere"
            case .unanswered: "unanswered"
            }
        }
        XCTAssertEqual(found(.value("to"), nil), "to")
        XCTAssertEqual(found(.value("to"), ("to", 9)), "to", "a page's process")
        XCTAssertEqual(found(.value("to"), ("other", 9)), "elsewhere")
        XCTAssertEqual(found(.missing, nil), "nothing")
        XCTAssertEqual(found(.missing, ("to", 7)), "to")
        XCTAssertEqual(found(.missing, ("other", 9)), "elsewhere")
        XCTAssertEqual(found(.unanswered, nil), "unanswered", "a busy app may have the focus on Delete")
        XCTAssertEqual(found(.unanswered, ("other", 9)), "unanswered")
        XCTAssertEqual(found(.unanswered, ("to", 7)), "to")
        XCTAssertEqual(found(.unanswered, ("panel", 1)), "voxt")
    }

    // MARK: Labels

    private struct Tree: PressTree {
        var nodes: [String: (role: String, name: String, parent: String?)]
        var defaults: [String: String] = [:]
        var subroles: [String: String] = [:]

        func string(_ e: String, _ attribute: String) -> String? {
            attribute == "AXRole" ? nodes[e]?.role : attribute == "AXTitle" ? nodes[e]?.name : attribute == "AXSubrole" ? subroles[e] : nil
        }
        func number(_: String, _: String) -> Int? { nil }
        func elements(_ e: String, _ attribute: String) -> [String]? {
            attribute == "AXChildren" ? nodes.filter { $0.value.parent == e }.map(\.key).sorted() : nil
        }
        func rect(_: String) -> CGRect? { nil }
        func parent(_ e: String) -> String? { nodes[e]?.parent }
        func same(_ a: String, _ b: String) -> Bool { a == b }
        func actions(_: String) -> PressActions { .names([]) }
        func url(_: String) -> String? { nil }
        func element(_ e: String, _ attribute: String) -> String? { attribute == "AXDefaultButton" ? defaults[e] : nil }
    }

    func testWhatReturnPresses() {
        var tree = Tree(nodes: ["window": ("AXWindow", "Mail", nil), "to": ("AXTextField", "To", "window"), "send": ("AXButton", "Send", "window"),
                                "sheet": ("AXSheet", "", "window"), "ok": ("AXButton", "Delete", "sheet"), "cancel": ("AXButton", "Cancel", "sheet")])
        XCTAssertEqual(KeyRules.labels(focus: "to", window: "window", in: tree), ["To"], "no default button")
        tree.defaults = ["window": "send"]
        XCTAssertEqual(KeyRules.labels(focus: "to", window: "window", in: tree), ["To", "Send"])
        XCTAssertEqual(KeyRules.labels(focus: "to", window: nil, in: tree), ["To", "Send"], "the window around the focus")
        tree.defaults = ["window": "send", "sheet": "ok"]
        XCTAssertEqual(KeyRules.labels(focus: "cancel", window: "window", in: tree), ["Cancel", "Send", "Delete"])
        XCTAssertEqual(KeyRules.labels(focus: nil, window: "window", in: tree), ["Send", "Delete"], "a sheet takes Return without a focus too")
    }

    func testCommandBackspaceInADialog() throws {
        var tree = Tree(nodes: ["window": ("AXWindow", "Notes", nil), "text": ("AXTextArea", "", "window"),
                                "sheet": ("AXSheet", "", "window"), "name": ("AXTextField", "Save As", "sheet")])
        func editable(_ key: String, _ focus: String) throws -> Bool {
            KeyRules.find(try XCTUnwrap(KeyCombo(key, layout: nil)), focus: focus, window: "window", editable: true, in: tree).editable
        }
        XCTAssertTrue(try editable("Command+Backspace", "text"))
        XCTAssertFalse(try editable("Command+Backspace", "name"), "it presses Don't Save")
        XCTAssertTrue(try editable("Backspace", "name"))
        tree.subroles = ["window": "AXDialog"]
        XCTAssertFalse(try editable("Command+Backspace", "text"))
    }

    func testAKeyIsJudgedOnce() {
        func found(_ labels: [String] = ["Email"], page: String? = nil, editable: Bool = true) -> KeyFound {
            var found = KeyFound()
            (found.labels, found.editable) = (labels, editable)
            found.presses = page.map { [ScreenPressed(control: "field", name: "Email", pages: [$0])] } ?? []
            return found
        }
        let cart = found(page: "https://shop.test/cart")
        XCTAssertTrue(cart.judged(by: cart))
        XCTAssertTrue(found([]).judged(by: cart))
        XCTAssertTrue(found().judged(by: found(editable: false)))
        XCTAssertFalse(found(["Email", "Send"]).judged(by: cart))
        XCTAssertFalse(found(page: "https://shop.test/checkout").judged(by: cart), "the page became a checkout")
        XCTAssertFalse(cart.judged(by: found()), "the page had no address")
        XCTAssertFalse(found(editable: false).judged(by: cart), "Command+Backspace does more outside a field")
    }

    // MARK: Typed text

    func testReadingTheTextBack() {
        func at(_ location: Int?, _ text: String, in value: String?, ranges: Bool = true) -> Bool? {
            TypedText.isAt(location, text, byRange: { r in
                guard ranges, let value = value as NSString?, value.length >= r.location + r.length else { return nil }
                return value.substring(with: NSRange(location: r.location, length: r.length))
            }, value: { value })
        }
        XCTAssertEqual(at(2, "早👋", in: "a 早👋 b"), true)
        XCTAssertEqual(at(2, "早👋", in: "a 早👋 b", ranges: false), true)
        XCTAssertEqual(at(0, "a b\nc", in: "a\u{a0}b\rc"), true)
        XCTAssertEqual(at(0, "hello", in: "Hello"), false)
        XCTAssertEqual(at(0, "hello", in: "hel"), false)
        XCTAssertNil(at(0, "hello", in: nil))
        XCTAssertNil(at(nil, "hello", in: "hello"))
        XCTAssertNil(at(NSNotFound, "hello", in: "hello"), "an app without a selection")
        XCTAssertEqual(at(NSNotFound - 1, "hello", in: "hello", ranges: false), false)
        XCTAssertNil(TypedText.isAt(0, "hi", byRange: { _ in "" }, value: { nil }), "an app that answers nothing useful")
    }

    func testTheResultOfTyping() {
        let done = ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.key, change: "seen", checked: "value")
        XCTAssertEqual(TypedText.outcome(there: true, wasThere: false, inserted: false), done)
        XCTAssertEqual(TypedText.outcome(there: true, wasThere: nil, inserted: false), done)
        XCTAssertEqual(TypedText.outcome(there: true, wasThere: true, inserted: true), done)
        XCTAssertEqual(TypedText.outcome(there: true, wasThere: true, inserted: false).result, ScreenOutcome.unsure, "it stood there before")
        XCTAssertEqual(TypedText.outcome(there: false, wasThere: false, inserted: true).result, ScreenOutcome.unsure)
        XCTAssertEqual(TypedText.outcome(there: nil, wasThere: nil, inserted: true).result, ScreenOutcome.unsure)
    }

    // MARK: Apps

    func testAppNames() {
        let apps = [
            AppInfo(bundleId: "a.notes", name: "Notes", running: true, pid: 1, path: "/Applications/Fake/Notes.app"),
            AppInfo(bundleId: "com.apple.Notes", name: "备忘录", running: false, path: "/System/Applications/Notes.app"),
            AppInfo(bundleId: "com.google.Chrome", name: "Google Chrome", running: true, pid: 2, path: "/Applications/Google Chrome.app"),
            AppInfo(bundleId: "com.mega.slay", name: "Slay the Spire 2", running: false, path: "/Applications/SlayTheSpire2.app"),
            AppInfo(bundleId: "x.old", name: "Slack", running: false, path: "/Applications/Old/Slack.app"),
            AppInfo(bundleId: "x.new", name: "Slack", running: true, pid: 3, path: "/Applications/Slack.app"),
        ]
        let cases = ["notes": "com.apple.Notes", "备忘录": "com.apple.Notes", " Chrome ": "com.google.Chrome", "googlechrome": "com.google.Chrome",
                     "Slay The Spire 2.app": "com.mega.slay", "slack": "x.new"]
        for (name, id) in cases { XCTAssertEqual(AppName.find(name, in: apps)?.bundleId, id, name) }
        for name in ["", " ", "Safari", "Sla", "/Applications/Slack.app", "../Slack"] { XCTAssertNil(AppName.find(name, in: apps), name) }
        XCTAssertEqual(AppName.lookups(" Slay the Spire 2 "), ["Slay the Spire 2", "SlaytheSpire2"])
        XCTAssertEqual(AppName.lookups("Slack"), ["Slack"])
        for name in ["", " ", "/tmp/Slack.app", "../Slack"] { XCTAssertEqual(AppName.lookups(name), [], name) }
    }
}
