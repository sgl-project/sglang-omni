import CoreGraphics
import Foundation

// Whether an act changed the screen, pure so that it is tested. ScreenCheck (the helper) reads the screen.
// How many pixels must differ, and by how much, is the gateway's rule (examples/sglive/gateway/executor/screen.py).

/// A picture of a display in grey levels, row by row.
public struct GreyPicture: Equatable, Sendable {
    public let width: Int
    public let height: Int
    public let levels: [UInt8]

    public init?(_ image: CGImage) {
        let width = image.width, height = image.height
        var levels = [UInt8](repeating: 0, count: width * height)
        let drawn = levels.withUnsafeMutableBytes { bytes -> Bool in
            guard let context = CGContext(data: bytes.baseAddress, width: width, height: height, bitsPerComponent: 8, bytesPerRow: width,
                                          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue) else { return false }
            context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        self.width = width
        self.height = height
        self.levels = levels
    }
}

/// What an act can change on the control itself. It holds the user's text,
/// so it never leaves the helper.
public struct ControlState: Equatable, Sendable {
    var value: String?
    var selected: Int?
    var expanded: Int?
    var enabled: Bool
    var name: String

    /// nil when the element is gone.
    public init?<T: ScreenTree>(_ element: T.Element, value: String?, in tree: T) {
        guard let role = tree.string(element, "AXRole") else { return nil }
        self.value = value
        selected = tree.number(element, "AXSelected")
        expanded = tree.number(element, "AXExpanded")
        enabled = (tree.number(element, "AXEnabled") ?? 1) != 0
        name = ScreenRules.label(element, role: role, subrole: tree.string(element, "AXSubrole") ?? "", in: tree, limit: .max)
    }
}

/// What Accessibility says of the app in front.
public struct ScreenState<Element> {
    /// nil without a control, or when it is gone.
    var control: ControlState?
    public var focus: Element?
    /// The act moved the focus there by itself, which says nothing: see ChangeRules.takesFocus.
    var focusFollows: Bool
    var title: String?
    /// Equal only for the same window in front at the same place.
    var window: String

    public init(control: ControlState?, focus: Element?, focusFollows: Bool = false, title: String?, window: String) {
        self.control = control
        self.focus = focus
        self.focusFollows = focusFollows
        self.title = title
        self.window = window
    }
}

/// The screen at one moment. nil: that part could not be read.
public struct ScreenSample<Element> {
    public var state: ScreenState<Element>?
    public var picture: GreyPicture?

    public init(state: ScreenState<Element>?, picture: GreyPicture?) {
        self.state = state
        self.picture = picture
    }
}

/// Where a change counts, in global points.
public struct ChangeArea: Sendable {
    var display: CGRect
    var window: CGRect
    /// The box around the act; empty without a point.
    var near: CGRect

    public init(display: CGRect, window: CGRect, point: CGPoint?) {
        self.display = display
        self.window = window
        near = point.map { CGRect(origin: $0, size: .zero).insetBy(dx: -ChangeRules.nearPoints, dy: -ChangeRules.nearPoints) } ?? .null
    }
}

/// What a comparison came to, as ScreenActResult says it.
public struct ScreenChange: Equatable, Sendable {
    /// ScreenChanged.
    public var change: String
    /// Of seen: ScreenChecked.
    public var checked: String?
}

public enum ChangeRules {
    static let level = 20
    static let pixels = 20
    static let nearPoints = 96.0
    /// The width in points of a text cursor, which blinks whatever an act did.
    static let cursorPoints = 3.0
    static let quietMs = 100.0
    /// How long to look for a change after a click.
    public static let clickMs = 400.0
    /// How long before the end the last sample may have begun for "none".
    static let staleMs = 200.0
    /// How old the sample before an act may be.
    static let freshMs = 1000.0

    /// The size in pixels of the pictures to compare: the display's in points.
    // Note (Jiaxin Deng): in a picture as small as a look's, a large display loses the change of one digit.
    public static func pictureSize(_ display: CGRect) -> (width: Int, height: Int) {
        (max(1, Int(display.width.rounded())), max(1, Int(display.height.rounded())))
    }

    /// The sample to compare with an act that comes now: the kept one, or a new one when it is missing or too old.
    public static func newest<Sample>(_ kept: Sample?, taken: (Sample) -> Double, now: Double, take: () -> Sample) -> Sample {
        guard let kept, now - taken(kept) < freshMs else { return take() }
        return kept
    }

    /// A sample to compare with later ones, blind when the act's app was not in front all the time:
    /// else its own activation would look like what the act did.
    public static func before<Element>(inFront: () -> Bool, take: () -> ScreenSample<Element>) -> ScreenSample<Element> {
        let blind = ScreenSample<Element>(state: nil, picture: nil)
        guard inFront() else { return blind }
        let sample = take()
        return inFront() ? sample : blind
    }

    /// Takes samples until one differs from before and the picture is quiet, or limitMs are over.
    /// nil: not known, or goOn ended it.
    ///
    // Note (Jiaxin Deng): only the newest readable state and picture are judged, so a dead button that flashes as it is pressed is no change.
    public static func watch<Element>(from before: ScreenSample<Element>, in area: ChangeArea, limitMs: Double,
                                      same: (Element, Element) -> Bool, now: () -> Double, goOn: () -> Bool,
                                      next: () -> ScreenSample<Element>) -> ScreenChange? {
        let start = now()
        var latest = ScreenSample<Element>(state: nil, picture: nil)
        var read = (state: start, picture: start)
        var still: (picture: GreyPicture, since: Double)?
        while true {
            guard goOn() else { return nil }
            let begun = now()
            let sample = next()
            let time = now()
            guard goOn() else { return nil }
            latest = ScreenSample(state: sample.state ?? latest.state, picture: sample.picture ?? latest.picture)
            if sample.state != nil { read.state = begun }
            if sample.picture != nil { read.picture = begun }
            // A picture that is missing after others cannot say that the screen rests.
            var quiet = still == nil
            if let picture = sample.picture {
                if let last = still, place(last.picture, picture, in: area) == nil {
                    quiet = time - last.since >= quietMs
                } else {
                    still = (picture, time)
                    quiet = false
                }
            }
            let found = checked(before, latest, in: area, same: same)
            let over = time - start >= limitMs
            if let found, quiet || over { return ScreenChange(change: ScreenChanged.seen, checked: found) }
            if over {
                let known = before.state != nil && latest.state != nil && before.picture != nil && latest.picture != nil
                // An app that fell silent can still be at work on the click.
                return known && time - min(read.state, read.picture) <= staleMs ? ScreenChange(change: ScreenChanged.none) : nil
            }
        }
    }

    /// What shows a change between two samples, nil for nothing.
    static func checked<Element>(_ a: ScreenSample<Element>, _ b: ScreenSample<Element>, in area: ChangeArea,
                                 same: (Element, Element) -> Bool) -> String? {
        if let old = a.state, let new = b.state, differs(old, new, same: same) { return ScreenChecked.control }
        guard let old = a.picture, let new = b.picture, let found = place(old, new, in: area) else { return nil }
        // Note (Jiaxin Deng): the ring around the focus moves with it, also for a dead button, so near would claim too much.
        return movedFocus(a.state, b.state, same: same) && b.state?.focusFollows == true ? ScreenChecked.window : found
    }

    /// Whether a press of pressed moves the focus to focus by itself, also if the control is dead: Chromium focuses a
    /// button or link before the click, or what is around one that takes no focus. In a text field the focus is what the click is for.
    public static func takesFocus<T: PressTree>(_ focus: T.Element, pressed: T.Element, in tree: T) -> Bool {
        if tree.same(focus, pressed) { return !textRoles.contains(tree.string(pressed, "AXRole") ?? "") }
        var next = tree.parent(pressed)
        for _ in 0..<maxDepth {
            guard let around = next else { return false }
            if tree.same(focus, around) { return true }
            next = tree.parent(around)
        }
        return false
    }

    private static let textRoles: Set<String> = ["AXTextArea", "AXTextField", "AXComboBox", "AXSearchField"]
    private static let maxDepth = 60

    private static func differs<Element>(_ a: ScreenState<Element>, _ b: ScreenState<Element>, same: (Element, Element) -> Bool) -> Bool {
        if a.window != b.window || a.title != b.title { return true }
        // Note (Jiaxin Deng): a page can rebuild a control that looks the same, so one that is gone is left to the pictures.
        if let old = a.control, let new = b.control, old != new { return true }
        return movedFocus(a, b, same: same) && !b.focusFollows
    }

    private static func movedFocus<Element>(_ a: ScreenState<Element>?, _ b: ScreenState<Element>?, same: (Element, Element) -> Bool) -> Bool {
        switch (a?.focus, b?.focus) {
        case (nil, nil): return false
        case (let old?, let new?): return !same(old, new)
        default: return true
        }
    }

    /// Where two pictures of the display differ, nil for nowhere in area.
    static func place(_ a: GreyPicture, _ b: GreyPicture, in area: ChangeArea) -> String? {
        guard a.width == b.width, a.height == b.height else { return nil }
        let cursor = cursorPoints * Double(a.width) / area.display.width
        func counts(_ count: Int, _ columns: Range<Int>?) -> Bool { count >= pixels && Double(columns?.count ?? 0) > cursor }
        let near = changed(a, b, in: area.near, of: area.display)
        if counts(near.count, near.columns) { return ScreenChecked.near }
        let window = changed(a, b, in: area.window, of: area.display)
        let both = changed(a, b, in: area.near.intersection(area.window), of: area.display)
        return counts(near.count + window.count - both.count, hull(near.columns, window.columns)) ? ScreenChecked.window : nil
    }

    private static func hull(_ a: Range<Int>?, _ b: Range<Int>?) -> Range<Int>? {
        guard let a, let b else { return a ?? b }
        return min(a.lowerBound, b.lowerBound)..<max(a.upperBound, b.upperBound)
    }

    /// How many pixels of rect differ, and from which column to which.
    private static func changed(_ a: GreyPicture, _ b: GreyPicture, in rect: CGRect, of display: CGRect) -> (count: Int, columns: Range<Int>?) {
        let part = rect.intersection(display)
        guard part.width > 0, part.height > 0 else { return (0, nil) }
        let x = Double(a.width) / display.width, y = Double(a.height) / display.height
        let columns = Int(((part.minX - display.minX) * x).rounded())..<Int(((part.maxX - display.minX) * x).rounded())
        let rows = Int(((part.minY - display.minY) * y).rounded())..<Int(((part.maxY - display.minY) * y).rounded())
        return a.levels.withUnsafeBufferPointer { old in
            b.levels.withUnsafeBufferPointer { new in
                var count = 0, first = Int.max, last = 0
                for row in rows {
                    for column in columns where abs(Int(old[row * a.width + column]) - Int(new[row * a.width + column])) >= level {
                        count += 1
                        first = min(first, column)
                        last = max(last, column)
                    }
                }
                return (count, count > 0 ? first..<(last + 1) : nil)
            }
        }
    }
}
