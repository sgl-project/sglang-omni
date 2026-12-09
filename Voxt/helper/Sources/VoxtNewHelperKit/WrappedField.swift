// A focused element that takes no text itself but wraps the one text
// field that does: Muse's composer reports the focus on an AXButton named
// "Message Attach file Send" around its text area (#5006). textio.focus
// and textio.paste's check then describe and watch that field. The
// reading is Accessibility's (the helper's TextIO); the rules are here,
// pure, so that they are tested.

public enum WrappedField {
    /// Focused roles searched for a field inside. A button never takes
    /// text, so one around exactly one editable field is a composer; a
    /// list, a table or a web area holds fields that are not the focus.
    public static let wrapperRoles: Set<String> = ["AXButton"]
    /// How deep below the focused element, and how many elements, the
    /// search reads: the focus is read before every insert.
    public static let maxDepth = 4
    public static let maxVisited = 64

    /// The one editable element below root (breadth first, within
    /// maxDepth levels), when root's role is a wrapper's; nil when there
    /// is none, more than one (a toolbar with two fields cannot tell which
    /// one has the keys) or more than maxVisited elements to read.
    public static func find<Element>(role: String?, in root: Element, children: (Element) -> [Element],
                                     isEditable: (Element) -> Bool) -> Element? {
        guard let role, wrapperRoles.contains(role) else { return nil }
        var level = children(root)
        var visited = 0
        var found: Element?
        for _ in 1...maxDepth where !level.isEmpty {
            var next: [Element] = []
            for element in level {
                visited += 1
                if visited > maxVisited { return nil }
                if isEditable(element) {
                    if found != nil { return nil }
                    found = element
                } else {
                    next.append(contentsOf: children(element))
                }
            }
            level = next
        }
        return found
    }
}
