import Foundation

// Which buttons of a web page a press reaches, and the page's addresses. The app decides what they mean.
// Ported from SGLive's Python driver (pressed_button and page_urls in gateway/desktop/accessibility.py).

public enum PageRules {
    /// Pages nest deeper than PressRules.maxDepth.
    static let maxAround = 400

    /// What a press on elements reaches in a web page.
    public static func pressed<T: PressTree>(_ elements: [T.Element], in tree: T) -> [ScreenPressed] {
        var reached: [T.Element] = []
        return elements.compactMap { element in
            guard let control = button(element, in: tree), !reached.contains(where: { tree.same($0, control) }) else { return nil }
            reached.append(control)
            let pages = addresses(around: control, in: tree)
            guard !pages.isEmpty else { return nil }
            return ScreenPressed(control: ScreenPressed.button, name: PressRules.fullLabel(control, in: tree), pages: pages)
        }
    }

    /// The button that a press on element presses; nil for any other control.
    private static func button<T: PressTree>(_ element: T.Element, in tree: T) -> T.Element? {
        var next: T.Element? = element
        for _ in 0..<maxAround {
            guard let e = next else { return nil }
            let role = tree.string(e, "AXRole") ?? ""
            if role == "AXButton" { return e }
            if ScreenRules.roles[role] != nil || PressRules.pageRoles.contains(role) { return nil }
            next = tree.parent(e)
        }
        return nil
    }

    private static func addresses<T: PressTree>(around element: T.Element, in tree: T) -> [String] {
        var found: [String] = []
        var next: T.Element? = element
        for _ in 0..<maxAround {
            guard let e = next else { break }
            let role = tree.string(e, "AXRole")
            if role == "AXWindow" { break }
            if role == "AXWebArea", let page = tree.url(e).flatMap(address) { found.append(page) }
            next = tree.parent(e)
        }
        return found
    }

    /// The scheme, the host, the path and the route after the #; nil for an address that is not of the web.
    ///
    /// Note (Jiaxin Deng): the rest can hold what is private: a name and a password, a query, a session after a semicolon.
    static func address(_ url: String) -> String? {
        let parts = url.split(separator: "#", maxSplits: 1, omittingEmptySubsequences: false)
        guard let start = parts[0].range(of: "://") else { return nil }
        let scheme = parts[0][..<start.lowerBound].lowercased()
        guard scheme == "http" || scheme == "https" else { return nil }
        let place = parts[0][start.upperBound...].prefix { $0 != "?" }
        let server = place.prefix { $0 != "/" }
        let named = server.lastIndex(of: "@").map { server[server.index(after: $0)...] } ?? server
        // An IPv6 host has colons of its own.
        let host = named.hasPrefix("[") ? named.prefix { $0 != "]" } + "]" : named.prefix { $0 != ":" }
        let route = parts.count > 1 && (parts[1].hasPrefix("/") || parts[1].hasPrefix("!/")) ? "#" + plain(parts[1].prefix { $0 != "?" }) : ""
        return "\(scheme)://\(host)\(plain(place.dropFirst(server.count)))\(route)"
    }

    private static func plain(_ path: Substring) -> String {
        path.split(separator: "/", omittingEmptySubsequences: false).map { $0.prefix { $0 != ";" } }.joined(separator: "/")
    }
}
