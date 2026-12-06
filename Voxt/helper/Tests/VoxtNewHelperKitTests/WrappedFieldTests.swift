import XCTest
@testable import VoxtNewHelperKit

/// Which element textio.focus describes when the focused one only wraps a
/// text field (#5006).
final class WrappedFieldTests: XCTestCase {
    /// An Accessibility element: its role, whether its value can be set,
    /// its children.
    final class Node {
        let name: String
        let role: String
        let settable: Bool
        let children: [Node]
        init(_ name: String, _ role: String, settable: Bool = false, _ children: [Node] = []) {
            self.name = name
            self.role = role
            self.settable = settable
            self.children = children
        }
    }

    private func find(_ root: Node) -> String? {
        WrappedField.find(role: root.role, in: root, children: { $0.children },
                          isEditable: { $0.settable && ["AXTextArea", "AXTextField"].contains($0.role) })?.name
    }

    /// Muse's composer: the focus is an AXButton named "Message Attach
    /// file Send" around the text area, the attach and the send buttons.
    func testWrappedFieldInButton() {
        let composer = Node("composer", "AXButton", [
            Node("group", "AXGroup", [Node("message", "AXTextArea", settable: true)]),
            Node("attach", "AXButton"),
            Node("send", "AXButton"),
        ])
        XCTAssertEqual(find(composer), "message")
    }

    /// A real button stays a button: nothing to type into.
    func testPlainButton() {
        XCTAssertNil(find(Node("send", "AXButton", [Node("label", "AXStaticText")])))
        XCTAssertNil(find(Node("send", "AXButton")))
    }

    /// Two fields: which one has the keys cannot be told.
    func testTwoFields() {
        XCTAssertNil(find(Node("form", "AXButton", [
            Node("to", "AXTextField", settable: true),
            Node("subject", "AXTextField", settable: true),
        ])))
    }

    /// A text role whose value cannot be set (a label drawn as a field) is
    /// not a field to paste into.
    func testReadOnlyField() {
        XCTAssertNil(find(Node("row", "AXButton", [Node("name", "AXTextField")])))
    }

    /// Only a wrapper's role is searched: a list or a web area holds fields
    /// that do not have the focus.
    func testOtherRoles() {
        for role in ["AXList", "AXTable", "AXWebArea", "AXGroup"] {
            XCTAssertNil(find(Node("root", role, [Node("field", "AXTextField", settable: true)])), role)
        }
        XCTAssertNil(WrappedField.find(role: nil, in: Node("root", "AXButton", [Node("field", "AXTextField", settable: true)]),
                                       children: { $0.children }, isEditable: { $0.settable }))
    }

    /// The search stops at maxDepth levels and maxVisited elements.
    func testBounds() {
        var deep = Node("field", "AXTextArea", settable: true)
        for i in 0..<WrappedField.maxDepth { deep = Node("level \(i)", "AXGroup", [deep]) }
        XCTAssertNil(find(Node("button", "AXButton", [deep])), "one level too deep")
        XCTAssertEqual(find(Node("button", "AXButton", deep.children)), "field")

        let crowd = (0..<WrappedField.maxVisited).map { Node("text \($0)", "AXStaticText") }
        XCTAssertNil(find(Node("button", "AXButton", crowd + [Node("field", "AXTextArea", settable: true)])))
        XCTAssertEqual(find(Node("button", "AXButton", crowd.dropLast() + [Node("field", "AXTextArea", settable: true)])), "field")
    }
}
