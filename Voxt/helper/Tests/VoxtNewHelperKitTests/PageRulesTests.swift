import CoreGraphics
import XCTest
@testable import VoxtNewHelperKit

/// What a press reaches in a web page, and what of the page's address leaves the helper.
final class PageRulesTests: XCTestCase {
    private typealias Node = ScreenPressTests.Node
    private typealias Tree = ScreenPressTests.Tree

    private let display = CGRect(x: 0, y: 0, width: 800, height: 600)
    private let shop = "https://checkout.shop.test/start", frame = "https://card.bank.test/form"

    /// A checkout page with a button in it and one in a frame, in a browser with a button of its own.
    private var nodes: [String: Node] {
        [
            "window": Node(role: "AXWindow"),
            "reload": Node(role: "AXButton", name: "Reload", parent: "window", actions: .names(["AXPress"])),
            "address": Node(role: "AXTextField", name: "Address", parent: "window"),
            "web": Node(role: "AXWebArea", parent: "window", url: shop + "?token=secret"),
            "group": Node(role: "AXGroup", name: "Order", parent: "web"),
            "start": Node(role: "AXButton", name: "Start", parent: "group", actions: .names(["AXPress"])),
            "text": Node(role: "AXStaticText", name: "Start", parent: "start"),
            "link": Node(role: "AXLink", name: "Terms", parent: "group"),
            "email": Node(role: "AXTextField", name: "Email", parent: "group"),
            "card": Node(role: "AXRadioButton", name: "Credit card", parent: "group"),
            "agree": Node(role: "AXCheckBox", name: "I agree", parent: "group"),
            "notes": Node(role: "AXTextArea", name: "Notes", parent: "group"),
            "inner": Node(role: "AXWebArea", parent: "group", url: frame),
            "next": Node(role: "AXButton", parent: "inner"),
        ]
    }

    private func pressed(_ elements: String..., submits: Bool = false) -> [ScreenPressed] {
        PageRules.pressed(elements, submits: submits, in: Tree(nodes: nodes))
    }

    private func button(_ name: String, _ pages: String...) -> ScreenPressed { ScreenPressed(control: "button", name: name, pages: pages) }

    func testAButtonOfAPage() {
        XCTAssertEqual(pressed("start"), [button("Start", shop)])
        XCTAssertEqual(pressed("start", "text"), [button("Start", shop)], "the text in it is the same button")
        XCTAssertEqual(pressed("group", "start"), [button("Start", shop)], "an app may answer with the group around it")
        XCTAssertEqual(pressed("next"), [button("", frame, shop)], "a frame, and the page around it")
        for other in ["link", "group", "web", "email", "reload", "address"] { XCTAssertEqual(pressed(other), [], other) }
    }

    func testReturnInAField() {
        XCTAssertEqual(pressed("email", submits: true), [ScreenPressed(control: "field", name: "Email", pages: [shop])])
        for (element, name) in ["card": "Credit card", "agree": "I agree"] {
            XCTAssertEqual(pressed(element, submits: true), [ScreenPressed(control: "field", name: name, pages: [shop])], "a browser submits the form there too")
            XCTAssertEqual(pressed(element), [], "Space and a click only choose it")
        }
        XCTAssertEqual(pressed("start", submits: true), [button("Start", shop)])
        XCTAssertEqual(pressed("notes", submits: true), [], "Return makes a new line there")
        XCTAssertEqual(pressed("address", submits: true), [], "the browser's own")
        for (key, submits) in ["Enter": true, "return": true, "NumpadEnter": true, "ArrowRight+Enter": true, "Space": false, "Tab": false] {
            XCTAssertEqual(KeyCombo(key, layout: nil)?.submits, submits, key)
        }
    }

    func testAPageWithoutAnAddress() {
        for url in [nil, "", "about:blank", "file:///Users/me/checkout.html", "chrome-extension://abc/pay"] {
            var nodes = nodes
            nodes["web"]!.url = url
            XCTAssertEqual(PageRules.pressed(["start"], in: Tree(nodes: nodes)), [], url ?? "none")
        }
    }

    func testOnlyWhatIsNeededOfAnAddress() {
        for (url, kept) in [
            ("https://www.shop.test/order/payment?step=2&token=a/b#top", "https://www.shop.test/order/payment"),
            ("HTTPS://ann:word@shop.test:8443/pay;jsessionid=1A.2/x;y", "https://shop.test/pay/x"),
            ("https://shop.test/#/checkout;s=1/a?card=1", "https://shop.test/#/checkout/a"),
            ("https://shop.test?next=/a@b#!/payment", "https://shop.test#!/payment"),
            ("https://shop.test/a#access_token=1/2", "https://shop.test/a"),
            ("http://[::1]:80/pay", "http://[::1]/pay"),
        ] {
            XCTAssertEqual(PageRules.address(url), kept)
        }
    }

    // MARK: The check at the press

    private func click(_ nodes: [String: Node]) throws -> PressFound {
        let listed = ListedControl(control: ScreenControl(role: "button", name: "Start", rect: [100, 100, 140, 120]), element: "start")
        return try PressRules.find(listed, in: Tree(nodes: nodes), display: display, hit: { _ in "text" }).get()
    }

    /// The names stay the same, but the page is another one than the app judged.
    func testAPageThatBecameAnotherOne() throws {
        for (why, url, allowed) in [("the same", shop + "?token=other", true), ("another", "https://shop.test/checkout", false), ("none by now", nil, true)] {
            var after = nodes
            after["web"]!.url = url
            XCTAssertEqual(try click(nodes).presses, [button("Start", shop)])
            XCTAssertEqual(PressRules.judged(try click(after).presses, by: try click(nodes).presses), allowed, why)
        }
        var before = nodes
        before["web"]!.url = nil
        XCTAssertFalse(PressRules.judged(try click(nodes).presses, by: try click(before).presses), "it had no address")
        XCTAssertTrue(PressRules.judged([ScreenPressed](), by: []))
    }

    // MARK: What the app gets to judge

    func testTheAnswerHasThePresses() throws {
        let clicked = ScreenTargetResult(target: "t", try click(nodes))
        XCTAssertEqual(clicked.labels, ["Start"])
        XCTAssertEqual(clicked.presses, [button("Start", shop)])
        for (key, focus, presses) in [
            ("Enter", "email", [ScreenPressed(control: "field", name: "Email", pages: [shop])]), ("Space", "email", nil),
            ("Space", "start", [button("Start", shop)]), ("Tab", "start", nil),
        ] as [(String, String, [ScreenPressed]?)] {
            let combo = KeyCombo(key, layout: nil)
            let found = KeyRules.find(try XCTUnwrap(combo), focus: focus, window: "window", editable: true, in: Tree(nodes: nodes))
            let answer = ScreenTargetResult(target: "t", found)
            XCTAssertEqual(answer.presses, presses, "\(key) in \(focus)")
            XCTAssertEqual(answer.labels == nil, key == "Tab", key)
            XCTAssertEqual(answer.editable, true)
        }
    }
}
