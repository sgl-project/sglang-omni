import CoreGraphics
import XCTest
@testable import VoxtNewHelperKit

/// What screen.act says of the screen after an act, on pretend samples and
/// a pretend clock.
final class ScreenChangeTests: XCTestCase {
    /// Not at the origin and at half its points, as a second display is.
    private let display = CGRect(x: 1000, y: -100, width: 800, height: 600)
    private let window = CGRect(x: 1100, y: 0, width: 600, height: 400)
    private let press = CGPoint(x: 1200, y: 100)

    private var area: ChangeArea { ChangeArea(display: display, window: window, point: press) }

    /// A picture of the display, with a spot of so many pixels at a place in points.
    private func picture(spot: CGPoint? = nil, columns: Int = 10, rows: Int = 2, level: CGFloat = 1) -> GreyPicture {
        let context = CGContext(data: nil, width: 400, height: 300, bitsPerComponent: 8, bytesPerRow: 400,
                                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: CGImageAlphaInfo.none.rawValue)!
        if let spot {
            context.setFillColor(gray: level, alpha: 1)
            // CoreGraphics counts from the bottom.
            context.fill(CGRect(x: (spot.x - display.minX) / 2, y: 300 - (spot.y - display.minY) / 2 - CGFloat(rows),
                                width: CGFloat(columns), height: CGFloat(rows)))
        }
        return GreyPicture(context.makeImage()!)!
    }

    private func place(_ changed: GreyPicture) -> String? { ChangeRules.place(picture(), changed, in: area) }

    func testWhereAPictureChanged() {
        XCTAssertNil(place(picture()))
        XCTAssertEqual(place(picture(spot: press)), ScreenChecked.near)
        XCTAssertNil(place(picture(spot: press, columns: 19, rows: 1)), "a caret or noise")
        XCTAssertNil(place(picture(spot: press, level: 19 / 255)))
        XCTAssertEqual(place(picture(spot: press, level: 20 / 255)), ScreenChecked.near)
        XCTAssertEqual(place(picture(spot: CGPoint(x: 1106, y: 6))), ScreenChecked.near, "the corner of the box")
        XCTAssertEqual(place(picture(spot: CGPoint(x: 1300, y: 100))), ScreenChecked.window)
        XCTAssertEqual(place(picture(spot: CGPoint(x: 1286, y: 100))), ScreenChecked.window, "half of it in the box")
        XCTAssertNil(place(picture(spot: CGPoint(x: 1750, y: 450))), "another window")
        XCTAssertNil(place(picture(spot: CGPoint(x: 1300, y: -90))), "the clock in the menu bar")
    }

    /// A large display shrunk to the size of a look loses a digit of a counter.
    func testAPictureHasTheSizeOfItsDisplay() {
        let size = ChangeRules.pictureSize(CGRect(x: 1512, y: -200, width: 2560, height: 1440))
        XCTAssertEqual(size.width, 2560)
        XCTAssertEqual(size.height, 1440)
    }

    /// The text cursor blinks in a field whatever a click did. In points, as a picture can be smaller than its display.
    func testABlinkingTextCursorIsNoChange() {
        XCTAssertNil(place(picture(spot: press, columns: 1, rows: 40)))
        XCTAssertEqual(place(picture(spot: press, columns: 2, rows: 40)), ScreenChecked.near)
        XCTAssertNil(place(picture(spot: CGPoint(x: 1300, y: 100), columns: 1, rows: 40)))
        XCTAssertEqual(place(picture(spot: CGPoint(x: 1300, y: 100), columns: 2, rows: 40)), ScreenChecked.window)
    }

    /// A menu that opens at the edge of a window lies outside of it.
    func testNearCountsOutsideOfTheWindow() {
        let corner = ChangeArea(display: display, window: window, point: CGPoint(x: 1690, y: 390))
        XCTAssertEqual(ChangeRules.place(picture(), picture(spot: CGPoint(x: 1720, y: 420)), in: corner), ScreenChecked.near)
        let none = ChangeArea(display: display, window: window, point: nil)
        XCTAssertEqual(ChangeRules.place(picture(), picture(spot: press), in: none), ScreenChecked.window, "an act without a point")
    }

    // MARK: The control

    private struct Tree: ScreenTree {
        var texts = ["AXRole": "AXCheckBox", "AXTitle": "Remember"]
        var numbers = ["AXEnabled": 1, "AXSelected": 0, "AXExpanded": 0]
        func string(_ e: String, _ attribute: String) -> String? { texts[attribute] }
        func number(_ e: String, _ attribute: String) -> Int? { numbers[attribute] }
        func elements(_ e: String, _ attribute: String) -> [String]? { nil }
        func element(_ e: String, _ attribute: String) -> String? { nil }
        func rect(_ e: String) -> CGRect? { nil }
    }

    private func state(_ change: (inout Tree) -> Void = { _ in }, value: String? = "0", focus: String? = "field",
                       title: String? = "Form", window: String = "w") -> ScreenState<String> {
        var tree = Tree()
        change(&tree)
        return ScreenState(control: ControlState("box", value: value, in: tree), focus: focus, title: title, window: window)
    }

    private func checked(_ now: ScreenState<String>?, _ then: ScreenState<String>? = nil) -> String? {
        ChangeRules.checked(ScreenSample(state: then ?? state(), picture: picture()), ScreenSample(state: now, picture: picture()),
                            in: area, same: ==)
    }

    func testWhatChangesAControl() {
        XCTAssertNil(checked(state()))
        XCTAssertNil(checked(nil), "the app did not answer")
        XCTAssertNil(checked(state { $0.texts = [:] }), "gone: a page rebuilt it")
        XCTAssertNil(checked(state(focus: nil), state(focus: nil)))
        for (why, now) in [
            ("value", state(value: "1")), ("no value", state(value: nil)), ("focus", state(focus: "box")), ("no focus", state(focus: nil)),
            ("title", state(title: "Sent")), ("window", state(window: "x")), ("label", state { $0.texts["AXTitle"] = "Forget" }),
            ("enabled", state { $0.numbers["AXEnabled"] = 0 }), ("selected", state { $0.numbers["AXSelected"] = 1 }),
            ("expanded", state { $0.numbers["AXExpanded"] = 1 }),
        ] {
            XCTAssertEqual(checked(now), ScreenChecked.control, why)
        }
    }

    func testAFocusThatFollowsThePress() {
        func checked(_ then: String?, _ now: String?, value: String = "0", _ shown: GreyPicture? = nil) -> String? {
            var after = state(value: value, focus: now)
            after.focusFollows = now == "box"
            return ChangeRules.checked(ScreenSample(state: state(focus: then), picture: picture()),
                                       ScreenSample(state: after, picture: shown ?? picture()), in: area, same: ==)
        }
        XCTAssertNil(checked("field", "box"))
        XCTAssertNil(checked(nil, "box"))
        XCTAssertEqual(checked("field", "dialog"), ScreenChecked.control)
        XCTAssertEqual(checked("field", "box", value: "1"), ScreenChecked.control)
        XCTAssertEqual(checked("field", "box", picture(spot: press)), ScreenChecked.window, "perhaps only the ring around the focus")
        XCTAssertEqual(checked("box", "box", picture(spot: press)), ScreenChecked.near)
    }

    // MARK: How long it looks

    /// Takes a sample each 50 ms; the last one stays. Returns the change and when it was known.
    private func watch(_ samples: [ScreenSample<String>], from before: ScreenSample<String>? = nil, stopAt: Double = .infinity) -> (ScreenChange?, Double) {
        var clock = 0.0
        var left = samples
        let found = ChangeRules.watch(from: before ?? sample(), in: area, limitMs: ChangeRules.clickMs, same: ==, now: { clock },
                                      goOn: { clock < stopAt }, next: { () -> ScreenSample<String> in
            clock += 50
            return left.count > 1 ? left.removeFirst() : left[0]
        })
        return (found, clock)
    }

    private func sample(_ picture: GreyPicture? = nil, value: String = "0") -> ScreenSample<String> {
        ScreenSample(state: state(value: value), picture: picture ?? self.picture())
    }

    private func seen(_ checked: String) -> ScreenChange { ScreenChange(change: ScreenChanged.seen, checked: checked) }

    func testAChangeIsToldOnceThePictureIsQuiet() {
        let first = picture(spot: press), moved = picture(spot: CGPoint(x: 1220, y: 100)), end = picture(spot: CGPoint(x: 1240, y: 100))
        var (found, at) = watch([sample(), sample(first), sample(moved), sample(end)])
        XCTAssertEqual(found, seen(ScreenChecked.near))
        XCTAssertEqual(at, 300, "the last movement was at 200")
        (found, at) = watch([sample(value: "1")])
        XCTAssertEqual(found, seen(ScreenChecked.control))
        XCTAssertEqual(at, 150)
    }

    func testAPictureThatNeverRests() {
        let frames = (0..<20).map { sample(picture(spot: CGPoint(x: 1120 + 20 * CGFloat($0 % 5), y: 100))) }
        let (found, at) = watch(frames)
        XCTAssertEqual(found, seen(ScreenChecked.near))
        XCTAssertEqual(at, ChangeRules.clickMs)
    }

    /// A dead button that flashes while it is pressed did nothing.
    func testNoChange() {
        let (found, at) = watch([sample(picture(spot: press)), sample(picture(spot: press)), sample()])
        XCTAssertEqual(found, ScreenChange(change: ScreenChanged.none))
        XCTAssertEqual(at, ChangeRules.clickMs)
    }

    /// Without everything to compare, nobody can say that nothing changed.
    func testWhatIsNotKnown() {
        let blind = ScreenSample(state: state(), picture: nil), mute = ScreenSample<String>(state: nil, picture: picture())
        XCTAssertNil(watch([blind]).0)
        XCTAssertNil(watch([mute]).0)
        XCTAssertNil(watch([sample()], from: blind).0)
        XCTAssertNil(watch([sample()], from: mute).0)
        XCTAssertEqual(watch([ScreenSample(state: state(value: "1"), picture: nil)]).0, seen(ScreenChecked.control), "without Screen Recording")
        XCTAssertEqual(watch([ScreenSample(state: nil, picture: picture(spot: press))]).0, seen(ScreenChecked.near))
    }

    /// The last capture can take longer than the time that is left.
    func testAFailedSampleKeepsWhatWasSeen() {
        let blind = ScreenSample<String>(state: nil, picture: nil), changed = sample(picture(spot: press))
        var (found, at) = watch([sample(), changed, blind])
        XCTAssertEqual(found, seen(ScreenChecked.near))
        XCTAssertEqual(at, ChangeRules.clickMs, "nobody saw that the picture rests")
        XCTAssertEqual(watch([sample(value: "1"), blind]).0, seen(ScreenChecked.control))
        (found, at) = watch([sample(), sample(), sample(), sample(), sample(), blind])
        XCTAssertEqual(found, ScreenChange(change: ScreenChanged.none))
        XCTAssertEqual(at, ChangeRules.clickMs)
        XCTAssertEqual(watch([changed, sample(), sample(), sample(), sample(), blind]).0, ScreenChange(change: ScreenChanged.none), "a flash")
    }

    /// An app that falls silent after the click can still be at work on it.
    func testNoneNeedsALateAnswer() {
        let mute = ScreenSample<String>(state: nil, picture: picture()), blind = ScreenSample(state: state(), picture: nil)
        for silent in [mute, blind] {
            XCTAssertNil(watch([sample(), sample(), sample(), sample(), silent]).0, "begun 250 ms before the end")
            XCTAssertNotNil(watch([sample(), sample(), sample(), sample(), sample(), silent]).0)
        }
    }

    // MARK: The sample before an act

    func testAnOldSampleBeforeAnActIsTakenAgain() {
        func newest(_ kept: Double?, now: Double) -> Double { ChangeRules.newest(kept, taken: { $0 }, now: now) { now } }
        XCTAssertEqual(newest(500, now: 1499), 500)
        XCTAssertEqual(newest(500, now: 1500), 1500, "a long confirmation")
        XCTAssertEqual(newest(nil, now: 1500), 1500)
    }

    /// After a confirmation Voxt can still be in front, and its going away is no change of the press.
    func testASampleOfAnotherAppInFrontIsNotCompared() {
        func before(_ front: [Bool]) -> ScreenSample<String> {
            var left = front
            return ChangeRules.before(inFront: { left.removeFirst() }, take: { ScreenSample(state: self.state(window: "voxt"), picture: self.picture()) })
        }
        for front in [[false], [true, false]] { XCTAssertNil(watch([sample()], from: before(front)).0, "\(front)") }
        XCTAssertEqual(watch([sample()], from: before([true, true])).0, seen(ScreenChecked.control))
    }

    // MARK: The answer

    func testOnlyADoneActIsCompared() {
        let done = ScreenActResult(result: ScreenOutcome.done, via: ScreenVia.ax)
        let told = done.compared { seen(ScreenChecked.near) }
        XCTAssertEqual([told.result, told.via, told.change, told.checked], ["done", "ax", "seen", "near"])
        XCTAssertEqual(done.compared { nil }, done, "not known")
        for result in [ScreenOutcome.unsure, ScreenOutcome.failed, ScreenOutcome.refused, ScreenOutcome.viewChanged] {
            let other = ScreenActResult(result: result)
            XCTAssertEqual(other.compared { XCTFail("compared \(result)"); return nil }, other)
        }
    }

    func testAStopEndsIt() {
        let (found, at) = watch([sample(picture(spot: press))], stopAt: 100)
        XCTAssertNil(found)
        XCTAssertEqual(at, 100)
    }
}
