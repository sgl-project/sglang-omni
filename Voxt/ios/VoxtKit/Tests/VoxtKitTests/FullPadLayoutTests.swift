import SwiftUI
import XCTest
@testable import VoxtKeyboard

final class FullPadLayoutTests: XCTestCase {
    func testHorizontalInsetMatchesGlobeAxisFormula() {
        XCTAssertEqual(FullPadLayout.horizontalInset(forWidth: 375), 16, accuracy: 0.001)
        XCTAssertEqual(FullPadLayout.horizontalInset(forWidth: 393), 18, accuracy: 0.001)
        XCTAssertEqual(FullPadLayout.horizontalInset(forWidth: 402), 19, accuracy: 0.001)
        XCTAssertEqual(FullPadLayout.horizontalInset(forWidth: 440), 22, accuracy: 0.001)
        XCTAssertEqual(FullPadLayout.horizontalInset(forWidth: 740), 20, accuracy: 0.001)
    }

    func testMaxStatusCapsuleWidthPreservesSymmetricClearance() {
        for width in [CGFloat(375), 393, 440, 667] {
            let inset = FullPadLayout.horizontalInset(forWidth: width)
            let maxCap = FullPadLayout.maxStatusCapsuleWidth(forWidth: width)
            let cancelRightEdge = inset + 40
            let capsuleLeftEdge = (width - maxCap) / 2
            XCTAssertGreaterThanOrEqual(
                capsuleLeftEdge - cancelRightEdge,
                12.0 - 0.001,
                "width \(width): capsule must leave >= 12 pt clearance to Cancel"
            )
            if width == 393 {
                XCTAssertEqual(maxCap, 253, accuracy: 0.001)
            }
        }
    }

    func testLyricsMaskStopsNoOverflowZeroFade() {
        let stops = FullPadLyricsMask.stops(hasTop: false, hasBottom: false)
        XCTAssertEqual(stops.count, 1)
        XCTAssertEqual(stops[0].location, 0.0, accuracy: 0.0001)
        XCTAssertEqual(stops[0].opacity, 1.0, accuracy: 0.0001)
    }

    func testLyricsMaskStopsTopOnlyCosineSCurve() {
        let stops = FullPadLyricsMask.stops(hasTop: true, hasBottom: false)
        XCTAssertEqual(stops.count, 8)
        XCTAssertEqual(stops.first?.location ?? -1, 0.0, accuracy: 0.0001)
        XCTAssertEqual(stops.first?.opacity ?? -1, 0.0, accuracy: 0.0001)
        XCTAssertEqual(stops[6].location, 0.23, accuracy: 0.0001)
        XCTAssertEqual(stops[6].opacity, 1.0, accuracy: 0.0001)
        XCTAssertEqual(stops.last?.location ?? -1, 1.0, accuracy: 0.0001)
        XCTAssertEqual(stops.last?.opacity ?? -1, 1.0, accuracy: 0.0001)

        for i in 1..<7 {
            XCTAssertGreaterThan(stops[i].location, stops[i - 1].location)
            XCTAssertGreaterThan(stops[i].opacity, stops[i - 1].opacity)
        }
    }

    func testLyricsMaskStopsBottomOnlyCosineSCurve() {
        let stops = FullPadLyricsMask.stops(hasTop: false, hasBottom: true)
        XCTAssertEqual(stops.count, 8)
        XCTAssertEqual(stops.first?.location ?? -1, 0.0, accuracy: 0.0001)
        XCTAssertEqual(stops.first?.opacity ?? -1, 1.0, accuracy: 0.0001)
        XCTAssertEqual(stops[1].location, 0.71, accuracy: 0.0001)
        XCTAssertEqual(stops[1].opacity, 1.0, accuracy: 0.0001)
        XCTAssertEqual(stops.last?.location ?? -1, 1.0, accuracy: 0.0001)
        XCTAssertEqual(stops.last?.opacity ?? -1, 0.0, accuracy: 0.0001)

        for i in 2..<stops.count {
            XCTAssertGreaterThan(stops[i].location, stops[i - 1].location)
            XCTAssertLessThan(stops[i].opacity, stops[i - 1].opacity)
        }
    }

    func testLyricsMaskStopsBothEdgesClearPlateau() {
        let stops = FullPadLyricsMask.stops(hasTop: true, hasBottom: true)
        XCTAssertEqual(stops.count, 14)
        XCTAssertEqual(stops[6].location, 0.23, accuracy: 0.0001)
        XCTAssertEqual(stops[6].opacity, 1.0, accuracy: 0.0001)
        XCTAssertEqual(stops[7].location, 0.71, accuracy: 0.0001)
        XCTAssertEqual(stops[7].opacity, 1.0, accuracy: 0.0001)
    }
}
