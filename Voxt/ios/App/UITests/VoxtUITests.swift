import XCTest

/// Drives the app in the simulator against a fake OpenAI-compatible
/// server on this Mac (no real service, no key). Start one before the run:
///
///   python3 App/UITests/fake_server.py
///
/// The server answers every chat with a fixed English text (a title and
/// content when Rewrite writes from scratch) and every transcription with
/// a fixed sentence, only when it carries the key typed here (so a key the
/// Keychain did not keep fails the test). The recording tests record this
/// Mac's microphone and allow the system's prompt on their first run.
/// Set VOXT_UI_LANGUAGE (TEST_RUNNER_VOXT_UI_LANGUAGE through xcodebuild)
/// to run the app in "en" or "zh-Hans"; VOXT_FAKE_SERVER to move the
/// server. Each test leaves screenshots in the result bundle.
///
/// The tests run in name order and share the app's settings: test1
/// points the language model at the server for the ones after it.
final class VoxtUITests: XCTestCase {
    static let answer = "Hello, this is a test of Voxt on iOS."
    static let speech = "你好，这是 Voxt 在 iOS 上的测试。"

    var server: String { ProcessInfo.processInfo.environment["VOXT_FAKE_SERVER"] ?? "http://127.0.0.1:18080/v1" }
    var language: String { ProcessInfo.processInfo.environment["VOXT_UI_LANGUAGE"] ?? "en" }

    var app: XCUIApplication!

    override func setUp() {
        continueAfterFailure = false
        app = XCUIApplication()
        app.launchArguments = ["-AppleLanguages", "(\(language))", "-AppleLocale", language == "en" ? "en_US" : "zh_CN"]
        app.launchEnvironment["VOXT_TEST_ONBOARDING"] = "done"
        app.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
        app.launch()
    }

    func test0TabsShowTheThreeScreens() {
        snap("voice")
        tab(1)
        snap("history")
        tab(2)
        XCTAssertTrue(app.buttons["settings.languageModels"].waitForExistence(timeout: 5))
        snap("settings")
        app.swipeUp()
        snap("settings-bottom")
    }

    func test0KeyboardVisualAndGeometryAudit() {
        let scenes = [
            "idle-dark",
            "idle-notice-dark",
            "recording-short-dark",
            "recording-long-dark",
            "processing-dark",
            "idle-light",
            "recording-long-light",
        ]
        var idleOrbFrame: CGRect?
        let exportDir = ProcessInfo.processInfo.environment["VOXT_EXPORT_UI_SHOTS_DIR"]

        for scene in scenes {
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = scene
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let primaryID: String
            if scene.hasPrefix("recording-") {
                primaryID = "keyboard.waveOrb"
            } else if scene.hasPrefix("processing-") {
                primaryID = "keyboard.processingOrb"
            } else {
                primaryID = "keyboard.idleOrb"
            }
            let orb = kbApp.descendants(matching: .any)[primaryID].firstMatch
            XCTAssertTrue(orb.waitForExistence(timeout: 6), "\(scene) missing primary orb \(primaryID)")
            usleep(350_000)

            let orbFrame = orb.frame
            XCTAssertEqual(orbFrame.width, 78.0, accuracy: 2.0, "\(scene) orb width must stay 78 pt")
            XCTAssertEqual(orbFrame.height, 78.0, accuracy: 2.0, "\(scene) orb height must stay 78 pt")

            if scene == "idle-dark" {
                idleOrbFrame = orbFrame
            } else if scene == "recording-long-dark" || scene == "recording-short-dark" || scene == "processing-dark" {
                if let ref = idleOrbFrame {
                    XCTAssertEqual(orbFrame.midX, ref.midX, accuracy: 2.0, "\(scene) orb midX jumped from \(ref.midX) to \(orbFrame.midX)")
                    XCTAssertEqual(orbFrame.midY, ref.midY, accuracy: 2.0, "\(scene) orb midY jumped from \(ref.midY) to \(orbFrame.midY)")
                }
            }

            if scene == "idle-dark" || scene == "recording-long-dark" {
                let dockCenter = kbApp.descendants(matching: .any)["keyboard.dockCenter"].firstMatch
                XCTAssertTrue(dockCenter.exists, "\(scene) missing keyboard.dockCenter")
                XCTAssertEqual(dockCenter.frame.midX, kbApp.frame.midX, accuracy: 3.0, "\(scene) dockCenter must stay horizontally centered")
            }

            if scene == "idle-notice-dark" {
                let notice = kbApp.descendants(matching: .any)["keyboard.pausedWhileClosed"].firstMatch
                let dockCenter = kbApp.descendants(matching: .any)["keyboard.dockCenter"].firstMatch
                XCTAssertTrue(notice.exists, "\(scene) missing keyboard.pausedWhileClosed")
                XCTAssertTrue(dockCenter.exists, "\(scene) missing keyboard.dockCenter")
                XCTAssertGreaterThanOrEqual(notice.frame.minY, orbFrame.maxY + 9.0, "\(scene) notice too close to primary orb / halo")
                XCTAssertLessThanOrEqual(notice.frame.maxY, dockCenter.frame.minY - 8.0, "\(scene) notice too close to dock center")
            }

            let shot = kbApp.screenshot()

            if scene == "recording-long-dark" || scene == "recording-long-light" || scene == "processing-dark" {
                let transcriptID = scene == "processing-dark" ? "keyboard.processing.streamPreview" : "keyboard.liveTranscript"
                let transcript = kbApp.descendants(matching: .any)[transcriptID].firstMatch
                XCTAssertTrue(transcript.exists, "\(scene) missing \(transcriptID)")
                let kbTopY = kbApp.frame.maxY - 248.0 - 58.0
                XCTAssertGreaterThanOrEqual(transcript.frame.minY, kbTopY + 1.0, "\(scene) transcript too close to keyboard top edge")
                XCTAssertLessThanOrEqual(transcript.frame.maxY, orbFrame.minY - 22.0, "\(scene) transcript too close to primary orb / halo (maxY=\(transcript.frame.maxY), orbMinY=\(orbFrame.minY))")

                if scene == "recording-long-dark" || scene == "recording-long-light", let cgImage = shot.image.cgImage {
                    let scale = CGFloat(cgImage.width) / kbApp.frame.width
                    let imgW = cgImage.width
                    let imgH = cgImage.height
                    let bytesPerRow = imgW * 4
                    var pixels = [UInt8](repeating: 0, count: bytesPerRow * imgH)
                    let colorSpace = CGColorSpaceCreateDeviceRGB()
                    let bitmapInfo = CGImageAlphaInfo.premultipliedLast.rawValue
                    if let ctx = CGContext(data: &pixels, width: imgW, height: imgH, bitsPerComponent: 8, bytesPerRow: bytesPerRow, space: colorSpace, bitmapInfo: bitmapInfo) {
                        ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: imgW, height: imgH))
                        func rgb(xPt: CGFloat, yPt: CGFloat) -> (Int, Int, Int) {
                            let px = min(max(Int((xPt * scale).rounded()), 0), imgW - 1)
                            let py = min(max(Int((yPt * scale).rounded()), 0), imgH - 1)
                            let i = py * bytesPerRow + px * 4
                            return (Int(pixels[i]), Int(pixels[i + 1]), Int(pixels[i + 2]))
                        }
                        let bg = rgb(xPt: 10.0, yPt: orbFrame.minY - 12.0)
                        let bandStartX = Int((16.0 * scale).rounded())
                        let bandEndX = min(imgW - 1, Int(((kbApp.frame.width - 16.0) * scale).rounded()))
                        let bandStartY = max(0, Int(((transcript.frame.maxY + 2.0) * scale).rounded()))
                        let bandEndY = min(imgH - 1, Int(((orbFrame.minY - 7.0) * scale).rounded()))
                        XCTAssertGreaterThanOrEqual(bandEndY - bandStartY, Int((14.0 * scale).rounded()), "\(scene) breathing band too narrow")
                        var maxDelta = 0
                        var worstCoord = (0, 0)
                        for py in bandStartY...bandEndY {
                            let rowBase = py * bytesPerRow
                            for px in bandStartX...bandEndX {
                                let i = rowBase + px * 4
                                let dr = abs(Int(pixels[i]) - bg.0)
                                let dg = abs(Int(pixels[i + 1]) - bg.1)
                                let db = abs(Int(pixels[i + 2]) - bg.2)
                                let d = max(dr, max(dg, db))
                                if d > maxDelta {
                                    maxDelta = d
                                    worstCoord = (px, py)
                                }
                            }
                        }
                        XCTAssertLessThanOrEqual(maxDelta, 14, "\(scene) pixel intrusion in breathing band between transcript and orb halo: maxDelta=\(maxDelta) at px=\(worstCoord.0),py=\(worstCoord.1) (yPt=\(Double(worstCoord.1) / Double(scale)))")
                    } else {
                        XCTFail("\(scene) failed to allocate CGContext for pixel breathing-band audit")
                    }
                }
            }

            let att = XCTAttachment(screenshot: shot)
            att.name = "kb-audit-\(scene)"
            att.lifetime = .keepAlways
            add(att)
            if let exportDir, !exportDir.isEmpty {
                let dirURL = URL(fileURLWithPath: exportDir, isDirectory: true)
                try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
                try? shot.pngRepresentation.write(to: dirURL.appendingPathComponent("kb-audit-\(scene).png"))
            }
            kbApp.terminate()
        }

        // Full-pad dual-glass visual & bottom-seam continuity audits (248 pt slot vs 58 pt system Globe bar).
        let fullPadScenes = [
            "fullpad-tactile-idle-dark",
            "fullpad-tactile-recording-long-dark",
            "fullpad-tactile-recovery-dark",
            "fullpad-tactile-idle-light",
            "fullpad-tactile-recording-long-light",
            "fullpad-tactile-recovery-light",
            "fullpad-liquid-idle-dark",
            "fullpad-liquid-recording-long-dark",
        ]
        for scene in fullPadScenes {
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = scene
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "\(scene) missing audit.keyboardSlot")
            usleep(350_000)

            if scene.contains("recording-") {
                let finishHint = kbApp.staticTexts["keyboard.finishHint"].firstMatch
                XCTAssertTrue(finishHint.waitForExistence(timeout: 2.0), "\(scene) missing keyboard.finishHint while recording")
                XCTAssertFalse(kbApp.buttons["keyboard.returnKey"].exists, "\(scene) return key must be hidden while recording")
            } else if scene.contains("recovery-") {
                let returnKey = kbApp.buttons["keyboard.returnKey"].firstMatch
                let insertBtn = kbApp.buttons["keyboard.recovery.insert"].firstMatch
                let dismissBtn = kbApp.buttons["keyboard.recovery.dismiss"].firstMatch
                let idleHint = kbApp.staticTexts["keyboard.idleHint"].firstMatch
                XCTAssertTrue(returnKey.waitForExistence(timeout: 2.0), "\(scene) return key must exist during recovery")
                XCTAssertTrue(insertBtn.waitForExistence(timeout: 2.0), "\(scene) missing keyboard.recovery.insert")
                XCTAssertTrue(dismissBtn.waitForExistence(timeout: 2.0), "\(scene) missing keyboard.recovery.dismiss")
                XCTAssertTrue(idleHint.waitForExistence(timeout: 2.0), "\(scene) missing keyboard.idleHint")
                XCTAssertLessThan(insertBtn.frame.maxY, idleHint.frame.minY, "\(scene) recovery strip must sit strictly ABOVE idle hint")
                XCTAssertEqual(idleHint.frame.midX, slot.frame.midX, accuracy: 3.0, "\(scene) idleHint must stay horizontally centered")
                XCTAssertFalse(insertBtn.frame.intersects(returnKey.frame), "\(scene) recovery strip must not overlap return key")
            } else {
                let returnKey = kbApp.buttons["keyboard.returnKey"].firstMatch
                let idleHint = kbApp.staticTexts["keyboard.idleHint"].firstMatch
                XCTAssertTrue(returnKey.waitForExistence(timeout: 2.0), "\(scene) return key must exist while idle")
                XCTAssertTrue(idleHint.waitForExistence(timeout: 2.0), "\(scene) missing keyboard.idleHint while idle")
                XCTAssertEqual(idleHint.frame.midX, slot.frame.midX, accuracy: 3.0, "\(scene) idleHint must be horizontally centered")
                XCTAssertEqual(idleHint.frame.midY, slot.frame.minY + 124.0, accuracy: 4.0, "\(scene) idleHint must anchor at 124 pt custom-area center")
            }

            let shot = kbApp.screenshot()
            let att = XCTAttachment(screenshot: shot)
            att.name = "kb-audit-\(scene)"
            att.lifetime = .keepAlways
            add(att)
            if let exportDir, !exportDir.isEmpty {
                let dirURL = URL(fileURLWithPath: exportDir, isDirectory: true)
                try? FileManager.default.createDirectory(at: dirURL, withIntermediateDirectories: true)
                try? shot.pngRepresentation.write(to: dirURL.appendingPathComponent("kb-audit-\(scene).png"))
            }

            if let cgImage = shot.image.cgImage {
                let scale = CGFloat(cgImage.width) / kbApp.frame.width
                let imgW = cgImage.width
                let imgH = cgImage.height
                let bytesPerRow = imgW * 4
                var pixels = [UInt8](repeating: 0, count: bytesPerRow * imgH)
                if let ctx = CGContext(
                    data: &pixels,
                    width: imgW,
                    height: imgH,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
                ) {
                    ctx.draw(cgImage, in: CGRect(x: 0, y: 0, width: imgW, height: imgH))
                    let kbBottomY = slot.frame.maxY
                    let pyAbove = min(max(Int(((kbBottomY - 2.0) * scale).rounded()), 0), imgH - 1)
                    let pyBelow = min(max(Int(((kbBottomY + 4.0) * scale).rounded()), 0), imgH - 1)
                    let sampleRanges: [ClosedRange<Int>] = [80...120, 250...290]
                    var maxSeamDelta = 0
                    var worstX = 0
                    for range in sampleRanges {
                        for xPt in range {
                            let px = min(max(Int((CGFloat(xPt) * scale).rounded()), 0), imgW - 1)
                            let iA = pyAbove * bytesPerRow + px * 4
                            let iB = pyBelow * bytesPerRow + px * 4
                            let d = max(
                                abs(Int(pixels[iA]) - Int(pixels[iB])),
                                max(
                                    abs(Int(pixels[iA + 1]) - Int(pixels[iB + 1])),
                                    abs(Int(pixels[iA + 2]) - Int(pixels[iB + 2]))
                                )
                            )
                            if d > maxSeamDelta {
                                maxSeamDelta = d
                                worstX = xPt
                            }
                        }
                    }
                    XCTAssertLessThanOrEqual(
                        maxSeamDelta,
                        4,
                        "\(scene) bottom seam detected between 248 pt keyboard and 58 pt system Globe bar: maxRGBDelta=\(maxSeamDelta) at xPt=\(worstX)"
                    )

                    let pyBody = min(max(Int(((kbBottomY - 64.0) * scale).rounded()), 0), imgH - 1)
                    let pyGlobe = min(max(Int(((kbBottomY + 12.0) * scale).rounded()), 0), imgH - 1)
                    var maxBodyDelta = 0
                    var worstDx = 0
                    for dx in 0...24 {
                        let pxBody = min(max(Int((CGFloat(20 + dx) * scale).rounded()), 0), imgW - 1)
                        let pxGlobe = min(max(Int((CGFloat(80 + dx) * scale).rounded()), 0), imgW - 1)
                        let iBody = pyBody * bytesPerRow + pxBody * 4
                        let iGlobe = pyGlobe * bytesPerRow + pxGlobe * 4
                        let d = max(
                            abs(Int(pixels[iBody]) - Int(pixels[iGlobe])),
                            max(
                                abs(Int(pixels[iBody + 1]) - Int(pixels[iGlobe + 1])),
                                abs(Int(pixels[iBody + 2]) - Int(pixels[iGlobe + 2]))
                            )
                        )
                        if d > maxBodyDelta {
                            maxBodyDelta = d
                            worstDx = dx
                        }
                    }
                    XCTAssertLessThanOrEqual(
                        maxBodyDelta,
                        4,
                        "\(scene) two-tone slab detected between lower keyboard body and Globe bar: maxRGBDelta=\(maxBodyDelta) at dx=\(worstDx)"
                    )
                } else {
                    XCTFail("\(scene) failed to allocate CGContext for bottom-seam audit")
                }
            }
            kbApp.terminate()
        }
    }

    func test0KeyboardInteractiveStateMachine() {
        let modes: [(scene: String, isFullPad: Bool, hasMicMenu: Bool)] = [
            ("interactive-legacy", false, false),
            ("interactive-waveOrb", false, false),
            ("interactive-fullPad-tactile", true, true),
            ("interactive-fullPad-liquidGlass", true, true),
        ]

        func waitForLabel(_ app: XCUIApplication, id: String, expected: String, timeout: TimeInterval) -> Bool {
            let el = app.staticTexts[id]
            let predicate = NSPredicate(format: "label == %@", expected)
            let exp = expectation(for: predicate, evaluatedWith: el, handler: nil)
            let result = XCTWaiter.wait(for: [exp], timeout: timeout)
            return result == .completed
        }

        func startAuditRecording(in kbApp: XCUIApplication, at coord: XCUICoordinate, failureMessage: String) {
            _ = waitForLabel(kbApp, id: "audit.state", expected: "idle", timeout: 2.0)
            usleep(150_000)
            coord.tap()
            if !waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 1.5) {
                coord.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), failureMessage)
            }
        }

        for mode in modes {
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = mode.scene
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "\(mode.scene) missing audit.keyboardSlot")
            let stateEl = kbApp.staticTexts["audit.state"]
            XCTAssertTrue(stateEl.waitForExistence(timeout: 4), "\(mode.scene) missing audit.state")

            let primaryCoord: XCUICoordinate = {
                if mode.isFullPad {
                    return slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
                } else if mode.scene == "interactive-legacy" {
                    let speakBtn = kbApp.descendants(matching: .any)["说话"].firstMatch
                    XCTAssertTrue(speakBtn.waitForExistence(timeout: 4), "\(mode.scene) missing Speak control")
                    return speakBtn.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
                } else {
                    let orb = kbApp.descendants(matching: .any)["keyboard.idleOrb"].firstMatch
                    XCTAssertTrue(orb.waitForExistence(timeout: 4), "\(mode.scene) missing keyboard.idleOrb")
                    return orb.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
                }
            }()

            // 1. Tap to start -> tap again to finish (mechanically catches Build 158 tap-to-stop deadlock).
            startAuditRecording(in: kbApp, at: primaryCoord, failureMessage: "\(mode.scene) tap failed to start recording")
            if mode.isFullPad {
                let finishHint = kbApp.staticTexts["keyboard.finishHint"].firstMatch
                XCTAssertTrue(finishHint.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.finishHint while recording")
            }

            let stopCoord: XCUICoordinate = {
                if mode.isFullPad {
                    return slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
                } else if mode.scene == "interactive-legacy" {
                    let finishBtn = kbApp.descendants(matching: .any)["结束"].firstMatch
                    XCTAssertTrue(finishBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Finish control")
                    return finishBtn.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
                } else {
                    let waveOrb = kbApp.descendants(matching: .any)["keyboard.waveOrb"].firstMatch
                    XCTAssertTrue(waveOrb.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.waveOrb")
                    return waveOrb.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5))
                }
            }()
            stopCoord.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "\(mode.scene) tap-to-stop DEADLOCKED (failed to finish)")
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: "1", timeout: 2.0), "\(mode.scene) expected insertedCount == 1")

            if mode.isFullPad {
                // 1a. Undo pass: tapping centered Undo pill reverts inserted text without starting recording.
                let undoBtn = kbApp.buttons["keyboard.undo"].firstMatch
                XCTAssertTrue(undoBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.undo after insertion")
                undoBtn.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "", timeout: 2.0), "\(mode.scene) undo did not revert docText")
                XCTAssertNotEqual(kbApp.staticTexts["audit.state"].label, "recording", "\(mode.scene) undo accidentally started recording")

                // 1b. Corner/edge tap pass: start near top-left open edge, finish near bottom-right open edge.
                let beforeCornerCount = kbApp.staticTexts["audit.insertedCount"].label
                let expectedAfterCorner = String((Int(beforeCornerCount) ?? 0) + 1)
                slot.coordinate(withNormalizedOffset: CGVector(dx: 0.16, dy: 0.45)).tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) edge tap failed to start recording")
                slot.coordinate(withNormalizedOffset: CGVector(dx: 0.84, dy: 0.55)).tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "\(mode.scene) opposite edge tap failed to finish recording")
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: expectedAfterCorner, timeout: 2.0), "\(mode.scene) corner tap did not increment insertedCount")

                // 1c. Top-bar mode rail, Return key, and Delete key idle pass (never trigger recording).
                let translateBtn = kbApp.buttons["翻译"].firstMatch
                XCTAssertTrue(translateBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Translate mode button")
                translateBtn.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.feature", expected: "translate", timeout: 2.0), "\(mode.scene) mode switch to translate failed")
                let transcribeBtn = kbApp.buttons["转录"].firstMatch
                XCTAssertTrue(transcribeBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Transcribe mode button")
                transcribeBtn.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.feature", expected: "transcribe", timeout: 2.0), "\(mode.scene) mode switch back to transcribe failed")
                let returnBtn = kbApp.buttons["keyboard.returnKey"].firstMatch
                XCTAssertTrue(returnBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.returnKey while idle")
                returnBtn.tap()
                XCTAssertNotEqual(kbApp.staticTexts["audit.state"].label, "recording", "\(mode.scene) return key accidentally started recording")
                XCTAssertTrue(kbApp.staticTexts["audit.docText"].label.hasSuffix("<NL>"), "\(mode.scene) return key did not append newline")
                let deleteBtn = kbApp.buttons["删除"].firstMatch
                XCTAssertTrue(deleteBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Delete key")
                deleteBtn.tap()
                XCTAssertNotEqual(kbApp.staticTexts["audit.state"].label, "recording", "\(mode.scene) delete key accidentally started recording")
                XCTAssertFalse(kbApp.staticTexts["audit.docText"].label.hasSuffix("<NL>"), "\(mode.scene) delete key did not remove newline")

                // 1d. Slight-drift thumb tap (18 pt horizontal, 4 pt vertical) must still stop recording.
                primaryCoord.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) drift test failed to start recording")
                let beforeDriftCount = kbApp.staticTexts["audit.insertedCount"].label
                let expectedAfterDrift = String((Int(beforeDriftCount) ?? 0) + 1)
                let start = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.45, dy: 0.50))
                let drifted = start.withOffset(CGVector(dx: 18, dy: 4))
                start.press(forDuration: 0.05, thenDragTo: drifted)
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "\(mode.scene) slight-drift thumb tap failed to finish recording")
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: expectedAfterDrift, timeout: 2.0), "\(mode.scene) drift tap did not increment insertedCount")

                // 1e. Direct tap on the live transcript lyrics area must also finish recording.
                primaryCoord.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) lyrics tap test failed to start recording")
                let beforeLyricsCount = kbApp.staticTexts["audit.insertedCount"].label
                let expectedAfterLyrics = String((Int(beforeLyricsCount) ?? 0) + 1)
                let lyrics = kbApp.descendants(matching: .any)["keyboard.liveTranscript"].firstMatch
                XCTAssertTrue(lyrics.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.liveTranscript while recording")
                lyrics.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "\(mode.scene) tap on lyrics failed to finish recording")
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: expectedAfterLyrics, timeout: 2.0), "\(mode.scene) lyrics tap did not increment insertedCount")
            }

            // 2. Tap to start -> Cancel -> confirmation flow.
            primaryCoord.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) second tap failed to start recording")
            let cancelBtn = kbApp.buttons["取消"].firstMatch
            XCTAssertTrue(cancelBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Cancel button")
            if mode.scene.hasPrefix("interactive-fullPad") {
                let dockCenter = kbApp.descendants(matching: .any)["keyboard.dockCenter"].firstMatch
                if dockCenter.waitForExistence(timeout: 2.0) {
                    XCTAssertGreaterThanOrEqual(
                        dockCenter.frame.minX - cancelBtn.frame.maxX,
                        12.0,
                        "\(mode.scene) dockCenter overlaps or crowds Cancel button"
                    )
                    XCTAssertLessThan(
                        dockCenter.frame.width,
                        230.0,
                        "\(mode.scene) dockCenter must hug content instead of stretching to maxWidth"
                    )
                }
                if mode.hasMicMenu {
                    let micBadgeBefore = kbApp.descendants(matching: .any)["keyboard.micBadge"].firstMatch
                    XCTAssertTrue(micBadgeBefore.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.micBadge before cancel")
                    XCTAssertGreaterThanOrEqual(
                        micBadgeBefore.frame.minX - cancelBtn.frame.maxX,
                        12.0,
                        "\(mode.scene) micBadge overlaps or crowds Cancel button"
                    )
                }
                cancelBtn.tap()
                let discardBtn = kbApp.buttons["keyboard.cancelConfirm.discard"].firstMatch
                let keepBtn = kbApp.buttons["keyboard.cancelConfirm.keep"].firstMatch
                XCTAssertTrue(discardBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Discard button")
                XCTAssertTrue(keepBtn.exists, "\(mode.scene) missing Keep button")
                XCTAssertGreaterThanOrEqual(
                    keepBtn.frame.minX - discardBtn.frame.maxX,
                    8.0,
                    "\(mode.scene) Keep and Discard buttons must maintain >= 8 pt gap"
                )
                XCTAssertFalse(kbApp.descendants(matching: .any)["keyboard.micBadge"].exists, "\(mode.scene) micBadge must yield while cancel is armed")
                XCTAssertTrue(kbApp.staticTexts["轻点任意处继续录音"].exists, "\(mode.scene) finishHint must prompt keep recording while armed")

                // Pad tap while armed cancels the cancel without stopping recording.
                primaryCoord.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) pad tap while cancel armed must keep recording")
                XCTAssertFalse(discardBtn.exists, "\(mode.scene) pad tap must disarm Discard button")
                if mode.hasMicMenu {
                    XCTAssertTrue(kbApp.descendants(matching: .any)["keyboard.micBadge"].waitForExistence(timeout: 2.0), "\(mode.scene) micBadge must return after pad tap disarm")
                }

                // Tapping Keep also disarms immediately without stopping recording.
                cancelBtn.tap()
                XCTAssertTrue(keepBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Keep button on second arm")
                keepBtn.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) Keep button must keep recording")
                if mode.hasMicMenu {
                    XCTAssertTrue(kbApp.descendants(matching: .any)["keyboard.micBadge"].waitForExistence(timeout: 2.0), "\(mode.scene) micBadge must return after Keep")
                }

                // Tapping Discard confirms cancellation.
                cancelBtn.tap()
                XCTAssertTrue(discardBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Discard button on final confirm")
                snap("kb-cancel-armed-\(mode.scene)", in: kbApp)
                discardBtn.tap()
            } else {
                cancelBtn.tap()
                let confirmBtn = kbApp.buttons["放弃？"].firstMatch
                XCTAssertTrue(confirmBtn.waitForExistence(timeout: 2.0), "\(mode.scene) missing Discard? confirm button")
                confirmBtn.tap()
            }
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.cancelCount", expected: "1", timeout: 2.0), "\(mode.scene) cancel did not increment cancelCount")

            // 3. Mic menu hot-swap on fullPad.
            if mode.hasMicMenu {
                primaryCoord.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "\(mode.scene) tap failed to start for mic test")
                let micBadge = kbApp.descendants(matching: .any)["keyboard.micBadge"].firstMatch
                XCTAssertTrue(micBadge.waitForExistence(timeout: 2.0), "\(mode.scene) missing keyboard.micBadge")
                micBadge.tap()
                let airpodsItem = kbApp.buttons["AirPods Pro"].firstMatch
                XCTAssertTrue(airpodsItem.waitForExistence(timeout: 2.0), "\(mode.scene) missing AirPods Pro menu item")
                airpodsItem.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.activeMic", expected: "AirPods Pro", timeout: 2.0), "\(mode.scene) mic switch failed")
                let stopForMic: XCUICoordinate = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
                stopForMic.tap()
                XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "\(mode.scene) tap-to-stop after mic switch failed")
            }

            // 4. Press-and-hold 0.8s -> release -> done.
            let beforeHoldCount = kbApp.staticTexts["audit.insertedCount"].label
            let expectedAfterHold = String((Int(beforeHoldCount) ?? 0) + 1)
            primaryCoord.press(forDuration: 0.8)
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: expectedAfterHold, timeout: 3.0), "\(mode.scene) hold-to-talk release failed to finish")

            kbApp.terminate()
        }

        // 5. Non-streaming (MOSS/batch) full-pad pass: no lyrics flash, finish hint visible, tap + hold both complete.
        do {
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-nonStreaming"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "nonStreaming missing audit.keyboardSlot")
            let center = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
            startAuditRecording(in: kbApp, at: center, failureMessage: "nonStreaming failed to start")
            XCTAssertTrue(kbApp.staticTexts["keyboard.finishHint"].waitForExistence(timeout: 2.0), "nonStreaming missing finishHint")
            XCTAssertFalse(kbApp.descendants(matching: .any)["keyboard.liveTranscript"].exists, "nonStreaming must not show liveTranscript")
            center.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "nonStreaming tap-to-stop failed")
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: "1", timeout: 2.0), "nonStreaming expected insertedCount == 1")
            center.press(forDuration: 0.8)
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: "2", timeout: 3.0), "nonStreaming hold-to-talk failed")
            kbApp.terminate()
        }

        // 6. Overflowing lyrics scroll-back pass: drag downward reveals Back to bottom without stopping recording.
        do {
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-longLyrics"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "longLyrics missing audit.keyboardSlot")
            let center = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
            startAuditRecording(in: kbApp, at: center, failureMessage: "longLyrics failed to start")
            let lyrics = kbApp.descendants(matching: .any)["keyboard.liveTranscript"].firstMatch
            XCTAssertTrue(lyrics.waitForExistence(timeout: 2.0), "longLyrics missing keyboard.liveTranscript")
            usleep(250_000)

            let dragStart = lyrics.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.35))
            let dragEnd = lyrics.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.85))
            dragStart.press(forDuration: 0.05, thenDragTo: dragEnd)
            XCTAssertEqual(kbApp.staticTexts["audit.state"].label, "recording", "longLyrics scroll gesture must not stop recording")
            let backBtn = kbApp.buttons["keyboard.backToBottom"].firstMatch
            XCTAssertTrue(backBtn.waitForExistence(timeout: 2.0), "longLyrics scroll-back must show keyboard.backToBottom")
            backBtn.tap()
            XCTAssertTrue(kbApp.staticTexts["keyboard.finishHint"].waitForExistence(timeout: 2.0), "longLyrics finishHint must return after Back to bottom")
            lyrics.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.5)).tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "longLyrics tap-to-finish after Back to bottom failed")
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: "1", timeout: 2.0), "longLyrics expected insertedCount == 1")
            kbApp.terminate()
        }

        // 7. Processing-phase rapid-tap + cancel-during-processing pass.
        do {
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-slowFinish"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "slowFinish missing audit.keyboardSlot")
            let center = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
            startAuditRecording(in: kbApp, at: center, failureMessage: "slowFinish failed to start")
            center.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "processing", timeout: 2.0), "slowFinish failed to enter processing")
            let updatedLyrics = kbApp.staticTexts["好的，这是处理中续流更新后的完整实时字幕。"].firstMatch
            XCTAssertTrue(updatedLyrics.waitForExistence(timeout: 3.0), "slowFinish lyrics must continue updating during processing (not freeze at 2 chars)")
            // Rapid taps during processing must not crash or freeze.
            center.tap()
            center.tap()
            let cancelBtn = kbApp.buttons["取消"].firstMatch
            XCTAssertTrue(cancelBtn.waitForExistence(timeout: 2.0), "slowFinish missing Cancel button during processing")
            cancelBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "idle", timeout: 2.0), "slowFinish cancel during processing failed to return idle")
            // Immediately start and finish a fresh take.
            center.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "recording", timeout: 2.0), "slowFinish failed to restart after cancel")
            center.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 4.0), "slowFinish restarted take failed to finish")
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: "1", timeout: 2.0), "slowFinish expected insertedCount == 1")
            kbApp.terminate()
        }

        // 8. Full-pad recovery strip pass: Insert Last + Undo, and tap-open-pad ignores strip & starts recording.
        do {
            // 8a. Tap Insert Last -> inserts recovery text without starting recording -> Undo reverts.
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-recovery"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let insertBtn = kbApp.buttons["keyboard.recovery.insert"].firstMatch
            XCTAssertTrue(insertBtn.waitForExistence(timeout: 6), "recovery pass 8a missing keyboard.recovery.insert")
            insertBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "那就要看你觉得这个事情应该怎么安排了。", timeout: 2.0), "recovery insert did not insert text")
            XCTAssertNotEqual(kbApp.staticTexts["audit.state"].label, "recording", "recovery insert must not start recording")
            let undoBtn = kbApp.buttons["keyboard.undo"].firstMatch
            XCTAssertTrue(undoBtn.waitForExistence(timeout: 2.0), "recovery insert must enable Undo pill")
            undoBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "", timeout: 2.0), "undo after recovery insert did not clear docText")
            kbApp.terminate()
        }

        do {
            // 8b. Tap open pad below strip -> dismisses strip and starts recording immediately -> finish inserts new take.
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-recovery"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "recovery pass 8b missing audit.keyboardSlot")
            let insertBtn = kbApp.buttons["keyboard.recovery.insert"].firstMatch
            XCTAssertTrue(insertBtn.waitForExistence(timeout: 4), "recovery pass 8b missing keyboard.recovery.insert")
            let openPad = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.72))
            startAuditRecording(in: kbApp, at: openPad, failureMessage: "tapping open pad during recovery failed to start recording")
            XCTAssertFalse(insertBtn.exists, "recovery strip must dismiss when starting recording")
            openPad.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.state", expected: "done", timeout: 3.0), "recovery pass 8b tap-to-finish failed")
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.insertedCount", expected: "1", timeout: 2.0), "recovery pass 8b expected insertedCount == 1")
            kbApp.terminate()
        }

        // 9. Polish failure never auto-inserts raw text: single prominent Re-polish CTA + upper Insert Raw strip,
        // repeatable retry keeps both options alive, and both polished result and Insert Raw offer Undo.
        do {
            // 9a. Retry fails once (keeps both options, docText stays empty), second retry succeeds -> Undo clears.
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-polishFail"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "polishFail missing audit.keyboardSlot")
            let openPad = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
            startAuditRecording(in: kbApp, at: openPad, failureMessage: "polishFail failed to start recording")
            openPad.tap()

            let insertRawBtn = kbApp.buttons["keyboard.recovery.insert"].firstMatch
            let repolishBtn = kbApp.buttons["keyboard.repolish"].firstMatch
            let undoBtn = kbApp.buttons["keyboard.undo"].firstMatch
            XCTAssertTrue(repolishBtn.waitForExistence(timeout: 3.0), "polishFail must show Re-polish button")
            XCTAssertTrue(insertRawBtn.waitForExistence(timeout: 2.0), "polishFail must offer Insert Raw strip")
            XCTAssertFalse(undoBtn.exists, "polishFail must NOT show Undo before anything is inserted")
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "", timeout: 2.0), "polishFail must NOT auto-insert raw text")

            // First retry fails: repeatable -> BOTH Re-polish and Insert Raw remain visible, docText still empty.
            repolishBtn.tap()
            XCTAssertTrue(repolishBtn.waitForExistence(timeout: 2.0), "Re-polish must stay available after failed retry")
            XCTAssertTrue(insertRawBtn.waitForExistence(timeout: 2.0), "Insert Raw must stay available after failed retry")
            XCTAssertFalse(undoBtn.exists, "Undo must stay hidden after failed retry")
            XCTAssertEqual(kbApp.staticTexts["audit.docText"].label, "", "failed retry must leave docText empty")

            snap("kb-audit-polish-fail-clean", in: kbApp)

            // Second retry succeeds -> inserts polished text ONCE and shows single Undo pill.
            repolishBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "整理后的文本", timeout: 3.0), "Re-polish success must insert once cleanly")
            XCTAssertTrue(undoBtn.waitForExistence(timeout: 2.0), "Undo must appear after Re-polish success")
            XCTAssertFalse(repolishBtn.exists, "Re-polish must clear after success")
            undoBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "", timeout: 2.0), "Undo after Re-polish must clear docText")
            kbApp.terminate()
        }

        do {
            // 9b. Tap Insert Raw directly -> inserts raw text once cleanly and enables Undo.
            let kbApp = XCUIApplication()
            kbApp.launchArguments = ["-AppleLanguages", "(zh-Hans)", "-AppleLocale", "zh_CN"]
            kbApp.launchEnvironment["VOXT_TEST_KEYBOARD_SCENE"] = "interactive-fullPad-polishFail"
            kbApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            kbApp.launch()

            let slot = kbApp.descendants(matching: .any)["audit.keyboardSlot"].firstMatch
            XCTAssertTrue(slot.waitForExistence(timeout: 6), "polishFail 9b missing audit.keyboardSlot")
            let openPad = slot.coordinate(withNormalizedOffset: CGVector(dx: 0.5, dy: 0.50))
            startAuditRecording(in: kbApp, at: openPad, failureMessage: "polishFail 9b failed to start")
            openPad.tap()

            let insertRawBtn = kbApp.buttons["keyboard.recovery.insert"].firstMatch
            let undoBtn = kbApp.buttons["keyboard.undo"].firstMatch
            XCTAssertTrue(insertRawBtn.waitForExistence(timeout: 3.0), "polishFail 9b missing Insert Raw strip")
            insertRawBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "原始识别文本", timeout: 2.0), "Insert Raw must insert raw text once")
            XCTAssertTrue(undoBtn.waitForExistence(timeout: 2.0), "Undo must appear after Insert Raw")
            undoBtn.tap()
            XCTAssertTrue(waitForLabel(kbApp, id: "audit.docText", expected: "", timeout: 2.0), "Undo after Insert Raw must clear docText")
            kbApp.terminate()
        }
    }

    func test0OnboardingStepsShowAllFourScreens() {
        for step in ["welcome", "addKeyboard", "fullAccess", "tryIt"] {
            let onboardingApp = XCUIApplication()
            onboardingApp.launchArguments = ["-AppleLanguages", "(\(language))", "-AppleLocale", language == "en" ? "en_US" : "zh_CN"]
            onboardingApp.launchEnvironment["VOXT_TEST_ONBOARDING"] = step
            onboardingApp.launchEnvironment["VOXT_DISABLE_UPDATE_CHECK"] = "1"
            onboardingApp.launch()
            XCTAssertTrue(onboardingApp.staticTexts["onboarding.title"].waitForExistence(timeout: 5), "onboarding step \(step) should show title")
            snap("onboarding-\(step)", in: onboardingApp)
            onboardingApp.terminate()
        }
    }

    func test0CoreSettingsScreensAndNavigation() {
        tab(2)
        // Core settings screens: navigate in, confirm loaded, navigate back cleanly.
        let rows: [(id: String, checkID: String, shot: String)] = [
            ("settings.keyboard", "keyboard.ready", "settings-keyboard"),
            ("settings.systemShortcuts", "", "settings-shortcuts"),
            ("settings.writingStyle", "", "settings-writing-style"),
            ("settings.languages", "", "settings-languages"),
            ("settings.dictionary", "", "settings-dictionary"),
            ("settings.connectedApps", "connectors.addCustom", "settings-connectors"),
            ("settings.syncBackup", "", "settings-sync"),
        ]
        for row in rows {
            let btn = app.buttons[row.id].firstMatch
            swipeTo(btn, in: app, named: row.id)
            btn.tap()
            if !row.checkID.isEmpty {
                let target = app.descendants(matching: .any)[row.checkID].firstMatch
                swipeTo(target, in: app, named: row.checkID)
            } else {
                sleep(1)
            }
            snap(row.shot)
            app.navigationBars.buttons.element(boundBy: 0).tap()
            XCTAssertTrue(app.buttons["settings.languageModels"].waitForExistence(timeout: 5), "returning from \(row.id) should show Settings")
        }

        // Providers Hub -> Apple Speech detail
        openProvidersHub()
        let appleSpeech = app.buttons["providers.appleSpeech"].firstMatch
        swipeTo(appleSpeech, in: app, named: "providers.appleSpeech")
        appleSpeech.tap()
        snap("settings-apple-speech")
        app.navigationBars.buttons.element(boundBy: 0).tap()
        XCTAssertTrue(app.buttons["providers.add"].waitForExistence(timeout: 5))
        app.navigationBars.buttons.element(boundBy: 0).tap()

        // Diagnostics & Performance screen
        let diag = app.buttons["settings.diagnostics"].firstMatch
        swipeTo(diag, in: app, named: "settings.diagnostics")
        diag.tap()
        let perfRow = app.buttons["diagnostics.telemetry"].firstMatch
        swipeTo(perfRow, in: app, named: "diagnostics.telemetry")
        perfRow.tap()
        XCTAssertTrue(app.descendants(matching: .any).matching(NSPredicate(format: "identifier BEGINSWITH 'performance.window.'")).firstMatch.waitForExistence(timeout: 5),
                      "Performance & diagnostics screen should show time window selector")
        snap("settings-performance")
    }

    /// Settings, Providers, On-device, in a build with the local models: each cleanup and memory choice can be made and is
    /// still there after a relaunch, Memory shows only with a cleanup model, and a Core AI model cannot be chosen in a
    /// simulator, which has no Core AI. Needs no model files.
    func test0LocalModelChoicesAreKept() throws {
        try openLocalModels()
        guard app.descendants(matching: .any)["speech.localRecognition"].firstMatch.exists else { throw XCTSkip("built without VoxtLocal") }
        let only = t("Recognition only", "仅识别")
        choose(only, in: "speech.localCleanup")
        XCTAssertFalse(app.descendants(matching: .any)["speech.localMemory"].firstMatch.exists)
        for (picker, name, chosen) in [("speech.localRecognition", "Qwen3-ASR 1.7B", "Qwen3-ASR 0.6B"), ("speech.localCleanup", "Qwen3.5-0.8B", only)] {
            let row = app.descendants(matching: .any)[picker].firstMatch
            swipeTo(row, in: app, named: picker)
            row.tap()
            let choice = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", name)).firstMatch
            XCTAssertTrue(choice.waitForExistence(timeout: 5))
            snap("unsupported-\(name)")
            XCTAssertFalse(choice.isEnabled, "\(name) needs Core AI")
            app.buttons[chosen].firstMatch.tap() // closes the menu
        }
        choose("Qwen3-4B", in: "speech.localCleanup")
        for memory in [t("Load in turns", "轮流加载"), t("Keep both loaded", "两个")] {
            choose(memory, in: "speech.localMemory")
            app.terminate()
            app.launch()
            try openLocalModels()
            snap("local-models-\(memory)")
            for (id, name) in [("speech.localRecognition", "Qwen3-ASR 0.6B"), ("speech.localCleanup", "Qwen3-4B"), ("speech.localMemory", memory)] {
                XCTAssertTrue(shows(name, id), "\(id) should still be \(name)")
            }
        }
        choose(only, in: "speech.localCleanup")
    }

    /// Settings, Language models, once dictation is recognised by Voxt's own model: the on-device rows turn cleanup on again
    /// after Off, and the Settings row names the model dictation uses. Needs no model files.
    func test0LanguageModelsOfferTheOnDeviceCleanup() throws {
        try openLocalModels()
        guard app.descendants(matching: .any)["speech.localRecognition"].firstMatch.exists else { throw XCTSkip("built without VoxtLocal") }
        app.terminate()
        app.launch()
        tab(2)
        func pick(_ row: String, _ choice: XCUIElement) {
            swipeTo(app.buttons[row].firstMatch, in: app, named: row)
            app.buttons[row].firstMatch.tap()
            XCTAssertTrue(choice.waitForExistence(timeout: 5), "\(row) should offer \(choice)")
            snap("picker-\(row)")
            choice.tap()
        }
        pick("settings.speechModels", app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", "Qwen3-ASR 0.6B")).firstMatch)
        pick("settings.languageModels", app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", t("Off (raw", "关闭"))).firstMatch)
        pick("settings.languageModels", app.buttons["picker.language.qwen3-4b"])
        XCTAssertTrue(until(5) { shows("Qwen3-4B", "settings.languageModels") })
        app.buttons["settings.languageModels"].firstMatch.tap()
        XCTAssertTrue(app.buttons["picker.language.qwen3.5-0.8b"].waitForExistence(timeout: 5))
        XCTAssertFalse(app.buttons["picker.language.qwen3.5-0.8b"].isEnabled, "needs Core AI")
        snap("picker-on-device-chosen")
    }

    func test0DualRegionNeutralSelection() {
        openProvidersHub()
        let addButton = app.buttons["providers.add"]
        swipeTo(addButton, in: app, named: "providers.add")
        addButton.tap()

        let aliyun = app.buttons["providers.available.aliyun"]
        if !aliyun.waitForExistence(timeout: 3) {
            // Already configured in this simulator; skip sheet creation path and verify detail view.
            let cancelSheet = app.buttons[t("Cancel", "取消")].firstMatch
            if cancelSheet.exists { cancelSheet.tap() }
            let existing = app.buttons["providers.configured.aliyun"]
            XCTAssertTrue(existing.waitForExistence(timeout: 5), "Aliyun should be available or configured")
            return
        }
        swipeTo(aliyun, in: app, named: "providers.available.aliyun")
        aliyun.tap()

        let china = app.buttons["provider.add.region.china"]
        let intl = app.buttons["provider.add.region.international"]
        XCTAssertTrue(china.waitForExistence(timeout: 5), "China Mainland region card must exist")
        XCTAssertTrue(intl.waitForExistence(timeout: 5), "International region card must exist")

        let keyField = app.secureTextFields["providers.add.apiKey"].exists
            ? app.secureTextFields["providers.add.apiKey"]
            : app.textFields["providers.add.apiKey"]
        replace(keyField, with: "test-key")

        let save = app.buttons["providers.add.save"]
        XCTAssertTrue(save.waitForExistence(timeout: 5))
        XCTAssertFalse(save.isEnabled, "Save must stay disabled until user explicitly selects a region")
        snap("dual-region-neutral")

        intl.tap()
        XCTAssertTrue(until(3) { save.isEnabled }, "Save must enable after selecting International region")
        snap("dual-region-selected")
        app.buttons["providers.add.cancel"].tap()
    }

    func test0ModelDiscoveryTransparencyAndDoubleConfirm() {
        openProvidersHub()
        let existingMoss = app.buttons["providers.configured.moss"]
        if existingMoss.waitForExistence(timeout: 2) {
            swipeTo(existingMoss, in: app, named: "providers.configured.moss")
            existingMoss.tap()
        } else {
            let addButton = app.buttons["providers.add"]
            swipeTo(addButton, in: app, named: "providers.add")
            addButton.tap()
            let moss = app.buttons["providers.available.moss"]
            swipeTo(moss, in: app, named: "providers.available.moss")
            moss.tap()
            let addKey = app.secureTextFields["providers.add.apiKey"].exists
                ? app.secureTextFields["providers.add.apiKey"]
                : app.textFields["providers.add.apiKey"]
            replace(addKey, with: "test")
            app.buttons["providers.add.save"].tap()
            XCTAssertTrue(existingMoss.waitForExistence(timeout: 8), "Saved MOSS account should appear in Providers list")
            swipeTo(existingMoss, in: app, named: "providers.configured.moss")
            existingMoss.tap()
        }

        let mossSpeechURL = server.replacingOccurrences(of: "/v1", with: "/moss/v1/audio/transcriptions")
        let endpointField = app.textFields["provider.detail.speechEndpoint"]
        if !endpointField.exists {
            let advanced = app.buttons["provider.detail.advanced"].exists
                ? app.buttons["provider.detail.advanced"]
                : app.descendants(matching: .any)["provider.detail.advanced"].firstMatch
            swipeTo(advanced, in: app, named: "provider.detail.advanced")
            advanced.tap()
        }
        swipeTo(endpointField, in: app, named: "provider.detail.speechEndpoint")
        replace(endpointField, with: mossSpeechURL)

        let saveDetail = app.buttons["provider.detail.save"]
        swipeTo(saveDetail, in: app, named: "provider.detail.save")
        saveDetail.tap()

        let discover = app.buttons["providers.discoverModels"]
        swipeTo(discover, in: app, named: "providers.discoverModels")
        discover.tap()

        let statusFound = app.descendants(matching: .any)
            .matching(NSPredicate(format: "(label CONTAINS '18' AND label CONTAINS '16') OR identifier == 'provider.detail.statusMessage'"))
            .firstMatch
        XCTAssertTrue(until(15) {
            let matches = app.staticTexts.matching(NSPredicate(format: "label CONTAINS '18' AND label CONTAINS '2' AND label CONTAINS '16'"))
            return matches.firstMatch.exists
        }, "Discovery status must report 18 total, 2 verified, and 16 uncategorized (saw: \(statusFound.label))")

        let manageRow = app.buttons["providers.manageModels"]
        swipeTo(manageRow, in: app, named: "providers.manageModels")
        XCTAssertTrue(manageRow.label.contains("2") && manageRow.label.contains("18"),
                      "Manage models row must show 2 enabled and 18 total, got: \(manageRow.label)")
        snap("moss-detail-after-discovery")

        manageRow.tap()

        let proRow = app.switches["catalog.model.moss-transcribe-diarize-pro"]
        let flashRow = app.switches["catalog.model.moss-transcribe-diarize-flash-2026-09-02"]
        XCTAssertTrue(proRow.waitForExistence(timeout: 5), "Verified pro model must appear")
        XCTAssertTrue(flashRow.waitForExistence(timeout: 5), "Verified flash model must appear")
        XCTAssertEqual(switchState(proRow), "1")
        XCTAssertEqual(switchState(flashRow), "1")

        let unclassifiedToggle = app.buttons["providers.catalog.unclassifiedToggle"]
        XCTAssertTrue(unclassifiedToggle.waitForExistence(timeout: 5), "Collapsible unclassified header must exist")
        XCTAssertTrue(unclassifiedToggle.label.contains("16"), "Unclassified header must show 16, got: \(unclassifiedToggle.label)")
        let mossSpeechRow = app.switches["catalog.model.moss-speech"]
        XCTAssertFalse(mossSpeechRow.exists, "Unclassified models must be collapsed by default")
        snap("moss-catalog-collapsed")

        unclassifiedToggle.tap()
        swipeTo(mossSpeechRow, in: app, named: "catalog.model.moss-speech")
        XCTAssertEqual(switchState(mossSpeechRow), "0", "Unclassified models must never be auto-enabled")
        snap("moss-catalog-expanded")

        // Double confirmation -> Cancel must keep switch strictly OFF (0).
        tapSwitchControl(mossSpeechRow)
        let alert = app.alerts[t("Enable uncategorized model?", "确认启用未分类模型？")]
        XCTAssertTrue(alert.waitForExistence(timeout: 5), "Enabling an uncategorized model must show double-confirmation alert")
        let alertBlob = alert.staticTexts.allElementsBoundByIndex.map(\.label).joined(separator: " ")
        XCTAssertTrue(alertBlob.contains("moss-speech"), "Alert must name moss-speech: \(alertBlob)")
        XCTAssertTrue(alertBlob.contains(t("only if you know", "自行决定")), "Alert must state enabling is solely the user's decision: \(alertBlob)")
        XCTAssertFalse(alertBlob.contains("provider's discretion"), "Alert must not say provider's discretion: \(alertBlob)")
        XCTAssertFalse(alertBlob.contains("你和提供方"), "Alert must not say 你和提供方: \(alertBlob)")
        snap("moss-double-confirm-alert")

        alert.buttons[t("Cancel", "取消")].tap()
        XCTAssertTrue(until(3) { !alert.exists }, "Alert should dismiss after Cancel")
        XCTAssertEqual(switchState(mossSpeechRow), "0", "Switch must remain OFF after cancelling confirmation")

        // Double confirmation -> Enable anyway turns switch ON and bumps Enabled count to 3.
        tapSwitchControl(mossSpeechRow)
        XCTAssertTrue(alert.waitForExistence(timeout: 5), "Re-toggling unclassified model must prompt again")
        alert.buttons[t("Enable anyway", "仍然启用")].tap()
        XCTAssertTrue(until(5) { switchState(mossSpeechRow) == "1" }, "Switch must turn ON after Enable anyway")
        scrollToTop(in: app)
        let enabledPill = app.buttons["providers.catalog.filter.enabled"]
        XCTAssertTrue(enabledPill.waitForExistence(timeout: 5))
        XCTAssertTrue(enabledPill.label.contains("(3)"), "Enabled filter pill must show (3), got: \(enabledPill.label)")
        snap("moss-catalog-enabled-3")

        // Disabling an unclassified model is immediate (no confirmation alert).
        swipeTo(mossSpeechRow, in: app, named: "catalog.model.moss-speech")
        tapSwitchControl(mossSpeechRow)
        XCTAssertFalse(app.alerts.firstMatch.waitForExistence(timeout: 1), "Turning OFF an unclassified model must not show confirmation alert")
        XCTAssertTrue(until(3) { switchState(mossSpeechRow) == "0" }, "Switch must turn OFF immediately")
        scrollToTop(in: app)
        XCTAssertTrue(enabledPill.label.contains("(2)"), "Enabled filter pill must return to (2), got: \(enabledPill.label)")

        // Disable both verified models and verify honest Enabled (0) count everywhere.
        swipeTo(proRow, in: app, named: "catalog.model.moss-transcribe-diarize-pro")
        tapSwitchControl(proRow)
        swipeTo(flashRow, in: app, named: "catalog.model.moss-transcribe-diarize-flash-2026-09-02")
        tapSwitchControl(flashRow)
        scrollToTop(in: app)
        XCTAssertTrue(until(3) { enabledPill.label.contains("(0)") }, "Enabled filter pill must honestly show (0), got: \(enabledPill.label)")
        snap("moss-catalog-enabled-0")

        app.navigationBars.buttons.element(boundBy: 0).tap()
        XCTAssertTrue(manageRow.waitForExistence(timeout: 5))
        XCTAssertTrue(manageRow.label.contains("0") && manageRow.label.contains("18"),
                      "Manage models row must show 0 enabled and 18 total, got: \(manageRow.label)")
        snap("moss-detail-enabled-0")

        // Cleanup test MOSS provider so later tests start cleanly.
        let removeBtn = app.buttons["provider.detail.remove"]
        swipeTo(removeBtn, in: app, named: "provider.detail.remove")
        removeBtn.tap()
        let confirmSheet = app.sheets.firstMatch.exists ? app.sheets.firstMatch : app.alerts.firstMatch
        let confirmBtn = confirmSheet.buttons[t("Remove provider", "移除提供方")].firstMatch
        if confirmBtn.waitForExistence(timeout: 3) {
            confirmBtn.tap()
        } else {
            app.buttons[t("Remove provider", "移除提供方")].firstMatch.tap()
        }
    }

    func test1LanguageModelConnectsToTheServer() {
        openProvidersHub()
        let customRow = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'providers.configured.custom'")).firstMatch
        if customRow.waitForExistence(timeout: 2) {
            swipeTo(customRow, in: app, named: "providers.configured.custom")
            customRow.tap()
            let removeBtn = app.buttons["provider.detail.remove"]
            swipeTo(removeBtn, in: app, named: "provider.detail.remove")
            removeBtn.tap()
            let confirmSheet = app.sheets.firstMatch.exists ? app.sheets.firstMatch : app.alerts.firstMatch
            let confirmBtn = confirmSheet.buttons[t("Remove provider", "移除提供方")].firstMatch
            if confirmBtn.waitForExistence(timeout: 3) {
                confirmBtn.tap()
            } else {
                app.buttons[t("Remove provider", "移除提供方")].firstMatch.tap()
            }
            XCTAssertTrue(until(5) { !customRow.exists }, "Old custom provider should be removed before clean setup")
        }

        let addButton = app.buttons["providers.add"]
        swipeTo(addButton, in: app, named: "providers.add")
        addButton.tap()
        let addCustom = app.buttons["providers.addCustom"]
        swipeTo(addCustom, in: app, named: "providers.addCustom")
        addCustom.tap()
        replace(app.textFields["providers.add.baseURL"], with: server)
        flipSwitch(app.switches["providers.add.supportsLanguage"], to: true)
        flipSwitch(app.switches["providers.add.supportsSpeech"], to: true)
        let speechEP = app.textFields["providers.add.speechEndpoint"]
        if speechEP.waitForExistence(timeout: 2) {
            replace(speechEP, with: server + "/audio/transcriptions")
        }
        let keyField = app.secureTextFields["providers.add.apiKey"].exists
            ? app.secureTextFields["providers.add.apiKey"]
            : app.textFields["providers.add.apiKey"]
        replace(keyField, with: "test")
        app.buttons["providers.add.save"].tap()
        dismissSystemPasswordPrompt()
        XCTAssertTrue(until(8) { !app.buttons["providers.add.save"].exists }, "Add provider sheet should dismiss after Save")
        sleep(1)
        dismissSystemPasswordPrompt(wait: 2.0)
        XCTAssertTrue(customRow.waitForExistence(timeout: 8), "Custom provider should appear after Save")
        swipeTo(customRow, in: app, named: "providers.configured.custom")
        customRow.tap()

        let discover = app.buttons["providers.custom.discoverModels"]
        swipeTo(discover, in: app, named: "providers.custom.discoverModels")
        discover.tap()
        XCTAssertTrue(until(15) {
            let matches = app.staticTexts.matching(NSPredicate(format: "label CONTAINS '2'"))
            let manage = app.buttons["providers.manageModels"]
            return matches.firstMatch.exists && manage.exists && manage.label.contains("2")
        }, "Custom provider discovery should find and enable both fake (chat) and whisper-fake (audio)")

        let testBtn = app.buttons["provider.detail.testConnection"]
        swipeTo(testBtn, in: app, named: "provider.detail.testConnection")
        snap("language-model")
        testBtn.tap()
        let result = app.descendants(matching: .any)["provider.detail.statusMessage"].firstMatch
        XCTAssertTrue(until(20) {
            let txt = app.staticTexts.matching(NSPredicate(format: "label CONTAINS[c] 'connected' OR label CONTAINS '已连接' OR label CONTAINS '连接成功'"))
            return txt.firstMatch.exists
        }, "Connection test should report Connected (status: \(result.label))")
        snap("language-model-tested")

        // Select "fake" (LLM) and "whisper-fake" (Speech) via pickers.
        selectFakeModelInPicker(role: .language)
        selectFakeModelInPicker(role: .speech)
    }

    func test2TranslateTypedText() {
        selectFeature("translate")
        let source = app.textViews["voice.source"]
        XCTAssertTrue(source.waitForExistence(timeout: 5))
        source.tap()
        source.typeText("你好，世界。这是一段要翻译的文字。")
        snap("translate-typed")
        app.buttons["voice.translate"].tap()
        let result = app.staticTexts["voice.result"]
        XCTAssertTrue(result.waitForExistence(timeout: 30))
        XCTAssertEqual(result.label, Self.answer)
        snap("translate-result")

        // Mode switcher must remain visible and usable while a translation result is displayed.
        let transcribeSegment = app.buttons["voice.feature.transcribe"]
        let translateSegment = app.buttons["voice.feature.translate"]
        let rewriteSegment = app.buttons["voice.feature.rewrite"]
        XCTAssertTrue(transcribeSegment.waitForExistence(timeout: 5) && transcribeSegment.isHittable)
        XCTAssertTrue(rewriteSegment.exists && rewriteSegment.isHittable)

        // Switching to Transcribe without tapping Clear hides Translate's result cleanly.
        transcribeSegment.tap()
        XCTAssertTrue(until(5) { !result.exists }, "switching to Transcribe should show clean Transcribe canvas")

        // Switching back to Translate restores the translation result intact.
        translateSegment.tap()
        XCTAssertTrue(result.waitForExistence(timeout: 5), "switching back to Translate should restore the result")
        XCTAssertEqual(result.label, Self.answer)

        // Clear clears Translate while staying in Translate mode.
        let clear = app.buttons["voice.clear"]
        XCTAssertTrue(clear.waitForExistence(timeout: 5))
        clear.tap()
        XCTAssertTrue(until(5) { !result.exists }, "Clear should remove the translation result")
        XCTAssertTrue(app.textViews["voice.source"].waitForExistence(timeout: 5), "Clear should stay in Translate mode")

        tab(1)
        let entry = app.staticTexts[Self.answer].firstMatch
        XCTAssertTrue(entry.waitForExistence(timeout: 5), "the session is kept in the history")
        snap("history-entry")
        entry.tap()
        XCTAssertTrue(app.staticTexts["你好，世界。这是一段要翻译的文字。"].waitForExistence(timeout: 5))
        snap("history-detail")
    }

    /// Record → WAV → the Go core's speech upload → cleanup. The simulator
    /// records this Mac's microphone; the first run allows it in the
    /// system's prompt.
    func test3TranscribeWithTheRemoteSpeechService() {
        selectFakeModelInPicker(role: .speech)
        snap("speech-remote")

        tab(0)
        selectFeature("transcribe")
        let record = app.buttons["voice.record"]
        startRecording(record)
        sleep(2)
        snap("recording")
        record.tap()
        let result = app.staticTexts["voice.result"]
        if !result.waitForExistence(timeout: 30) {
            snap("transcribe-failed")
            XCTFail("no result; status: \(app.staticTexts["voice.status"].firstMatch.label)")
            return
        }
        XCTAssertEqual(result.label, Self.answer)
        snap("transcribe-result")
    }

    /// A spoken instruction over a typed text: the answer replaces the
    /// text, so it has no title.
    func test4RewriteTypedText() {
        rewrite(source: "Voxt is a voice app.")
        XCTAssertFalse(app.staticTexts["Test title"].exists)
        snap("rewrite-result")
    }

    /// Only an instruction: Voxt writes from scratch, a JSON answer with a
    /// title.
    func test5RewriteFromScratch() {
        rewrite(source: nil)
        XCTAssertTrue(app.staticTexts["Test title"].exists)
        snap("write-result")
    }

    func test6KeyboardUndoRemovesOnlyTheDictation() {
        enableVoxtKeyboard()
        turnOnReadyKeyboard()
        let source = focusTranslateSource()
        showSystemKeyboard()
        if let old = source.value as? String, !old.isEmpty, old != source.placeholderValue {
            source.coordinate(withNormalizedOffset: CGVector(dx: 0.98, dy: 0.95)).tap()
            source.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: old.count))
        }
        source.typeText("Before. ")
        showVoxtKeyboard()
        snap("keyboard-voxt")
        dictateIntoSource(source)
        snap("keyboard-typed")
        let value = source.value as? String ?? ""
        XCTAssertTrue(value.hasPrefix("Before."), "dictation removed the prefix: \(value)")
        XCTAssertTrue(value.hasSuffix(Self.answer), "dictation was not appended: \(value)")
        let undo = keyboardElement(en: "Undo", zh: "撤销")
        XCTAssertTrue(undo.exists, "Undo should appear after dictation")
        undo.tap()
        XCTAssertTrue(until(5) {
            (source.value as? String)?.trimmingCharacters(in: .whitespacesAndNewlines) == "Before." && !undo.exists
        }, "Undo should leave only the prefix and then disappear")
        snap("keyboard-undone")
    }

    func test7EditingAfterDictationWithdrawsUndo() {
        let source = focusTranslateSource()
        showVoxtKeyboard()
        dictateIntoSource(source)
        let undo = keyboardElement(en: "Undo", zh: "撤销")
        XCTAssertTrue(undo.exists, "Undo should appear before the edit")
        let space = keyboardElement(en: "space", zh: "空格")
        XCTAssertTrue(space.exists, "the Voxt space key should be available")
        space.tap()
        XCTAssertTrue(until(5) {
            (source.value as? String)?.hasSuffix(Self.answer + " ") == true && !undo.exists
        }, "typing a space should keep the dictation and withdraw Undo")
        snap("keyboard-undo-withdrawn")
    }

    func test8CancelledRecordingIsKeptAndRetried() {
        turnOnReadyKeyboard()
        // Keyboard active state no longer clutters the top of every tab; Turn off lives in Settings -> Voxt keyboard.
        XCTAssertFalse(app.buttons["keyboard.turnOff"].exists, "the root screen should stay clean without a persistent top banner")
        let record = transcribeButton()
        startRecording(record)
        sleep(2)
        snap("before-cancel")
        app.navigationBars.buttons[t("Cancel", "取消")].tap()

        tab(1)
        let cancelled = app.staticTexts.matching(identifier: t("Cancelled", "已取消")).firstMatch
        XCTAssertTrue(cancelled.waitForExistence(timeout: 10), "History shows the cancelled take")
        XCTAssertTrue(retryButtons.firstMatch.waitForExistence(timeout: 10), "the cancelled take offers Retry")
        snap("cancelled-take")
        retryFirstTake()
        snap("cancelled-take-delivered")
    }

    func test9FailedTakeIsKeptAndRetried() {
        addTeardownBlock {
            self.app.launch()
            self.setSpeechKey("test")
        }
        setSpeechKey("wrong")
        let record = transcribeButton()
        startRecording(record)
        sleep(2)
        record.tap()

        let finished = until(30) {
            record.exists && record.isEnabled && record.label == self.t("Start recording", "开始录音")
        }
        XCTAssertTrue(finished, "recognition ended with a problem")
        XCTAssertFalse(app.staticTexts["voice.result"].exists, "a rejected key cannot deliver text")
        snap("failed-take-status")

        tab(1)
        XCTAssertTrue(retryButtons.firstMatch.waitForExistence(timeout: 10), "the failed take offers Retry")
        snap("failed-take")
        setSpeechKey("test")
        tab(1)
        retryFirstTake()
        snap("failed-take-delivered")
    }

    /// Real-extension anti-freeze E2E regression test: enables experimental in-keyboard
    /// WebKit capture with the Soniox streaming provider (the exact path that deadlocked
    /// Thread 0 in Build 68-75), taps Speak twice in a row (testing both cold start and
    /// warm AudioContext reuse), and asserts that Cancel / Discard? remain immediately
    /// tappable without freezing or dropping touches.
    func test9bInKeyboardMicSonioxStaysResponsive() {
        addTeardownBlock {
            self.app.launch()
            self.setExperimentalInKeyboardMic(enabled: false)
        }
        enableVoxtKeyboard()
        configureSonioxSpeechForKeyboardTest()
        setExperimentalInKeyboardMic(enabled: true)
        // Relaunch so Settings pops cleanly back to the root Voice tab and we also verify
        // Soniox + experimentalInKeyboardMic persisted across launches.
        app.terminate()
        app.launch()

        _ = focusTranslateSource()
        showVoxtKeyboard()

        for cycle in 1...2 {
            dismissKeyboardTip()
            let speak = keyboardElement(en: "Speak", zh: "说话", timeout: 8)
            XCTAssertTrue(speak.exists, "Cycle \(cycle): Voxt keyboard should show Speak")
            speak.tap()

            // If Thread 0 deadlocked (Build 68-75) or WKWebView intercepted touches (Build 73-74),
            // Finish/Cancel either never appears or cannot be tapped.
            let finish = keyboardElement(en: "Finish", zh: "结束", timeout: 8)
            XCTAssertTrue(finish.exists, "Cycle \(cycle): keyboard must enter listening state without freezing")
            let cancel = keyboardElement(en: "Cancel", zh: "取消", timeout: 5)
            XCTAssertTrue(cancel.exists, "Cycle \(cycle): Cancel button must be visible and responsive")
            cancel.tap()

            let discardNew = keyboardElement(en: "Discard", zh: "放弃", timeout: 3)
            if discardNew.exists {
                discardNew.tap()
            } else {
                let discard = keyboardElement(en: "Discard?", zh: "放弃？", timeout: 3)
                XCTAssertTrue(discard.exists, "Cycle \(cycle): tapping Cancel must present Discard confirmation")
                discard.tap()
            }

            let speakAgain = keyboardElement(en: "Speak", zh: "说话", timeout: 8)
            XCTAssertTrue(speakAgain.exists, "Cycle \(cycle): keyboard must return to Speak cleanly after Discard?")
        }
        snap("keyboard-soniox-responsive")
    }

    private func configureSonioxSpeechForKeyboardTest() {
        openProvidersHub()
        let existingSoniox = app.buttons["providers.configured.soniox"]
        if existingSoniox.waitForExistence(timeout: 2) {
            swipeTo(existingSoniox, in: app, named: "providers.configured.soniox")
            existingSoniox.tap()
            let keyField = app.secureTextFields["provider.detail.apiKey"].exists
                ? app.secureTextFields["provider.detail.apiKey"]
                : app.textFields["provider.detail.apiKey"]
            replace(keyField, with: "test-soniox-key")
            let save = app.buttons["provider.detail.save"]
            swipeTo(save, in: app, named: "provider.detail.save")
            save.tap()
        } else {
            let addButton = app.buttons["providers.add"]
            swipeTo(addButton, in: app, named: "providers.add")
            addButton.tap()
            let soniox = app.buttons["providers.available.soniox"]
            swipeTo(soniox, in: app, named: "providers.available.soniox")
            soniox.tap()
            let keyField = app.secureTextFields["providers.add.apiKey"].exists
                ? app.secureTextFields["providers.add.apiKey"]
                : app.textFields["providers.add.apiKey"]
            replace(keyField, with: "test-soniox-key")
            app.buttons["providers.add.save"].tap()
            dismissSystemPasswordPrompt()
            XCTAssertTrue(until(8) { !app.buttons["providers.add.save"].exists }, "Add Soniox sheet should dismiss after Save")
            dismissSystemPasswordPrompt(wait: 1.5)
            XCTAssertTrue(existingSoniox.waitForExistence(timeout: 8), "Soniox account should appear after Save")
        }
        tab(2)
        let row = app.buttons["settings.speechModels"]
        swipeTo(row, in: app, named: "settings.speechModels")
        row.tap()
        let sonioxToggle = app.buttons["picker.provider.toggle.soniox"]
        if sonioxToggle.waitForExistence(timeout: 3) {
            let sonioxModel = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'picker.speech.model.soniox.'")).firstMatch
            if !sonioxModel.exists {
                sonioxToggle.tap()
            }
            if sonioxModel.waitForExistence(timeout: 3) {
                sonioxModel.tap()
            }
        }
    }

    private func setExperimentalInKeyboardMic(enabled: Bool) {
        tab(2)
        var dev = app.buttons["settings.developer"]
        let version = app.buttons["settings.version"]
        for _ in 0..<8 {
            if dev.exists && dev.isHittable { break }
            if version.exists && version.isHittable { break }
            app.swipeUp()
        }
        if !dev.exists {
            swipeTo(version, in: app, named: "settings.version")
            for _ in 0..<6 {
                if dev.exists { break }
                version.tap()
            }
            dev = app.buttons["settings.developer"]
        }
        swipeTo(dev, in: app, named: "settings.developer")
        dev.tap()
        let toggle = app.switches["developer.experimentalInKeyboardMic"]
        swipeTo(toggle, in: app, named: "developer.experimentalInKeyboardMic")
        let targetValue = enabled ? "1" : "0"
        if toggle.value as? String != targetValue {
            let inner = toggle.switches.firstMatch
            if inner.exists {
                inner.tap()
            } else {
                toggle.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
            }
        }
        XCTAssertTrue(until(5) { toggle.value as? String == targetValue }, "experimentalInKeyboardMic should be \(targetValue)")
    }

    private func t(_ en: String, _ zh: String) -> String { language == "en" ? en : zh }

    private func transcribeButton() -> XCUIElement {
        tab(0)
        selectFeature("transcribe")
        return app.buttons["voice.record"]
    }

    private func selectFeature(_ rawValue: String) {
        let segment = app.buttons["voice.feature.\(rawValue)"]
        XCTAssertTrue(segment.waitForExistence(timeout: 5), "voice.feature.\(rawValue) segment should exist")
        segment.tap()
    }

    private var retryButtons: XCUIElementQuery { app.buttons.matching(identifier: t("Retry", "重试")) }

    private func retryFirstTake() {
        let buttons = retryButtons
        XCTAssertTrue(buttons.firstMatch.waitForExistence(timeout: 10), "History has a take to retry")
        let before = buttons.allElementsBoundByIndex.count
        let answer = app.staticTexts.matching(identifier: Self.answer).firstMatch
        buttons.firstMatch.tap()
        let delivered = NSPredicate { _, _ in
            buttons.count == before - 1 && !self.app.activityIndicators.firstMatch.exists && answer.exists
        }
        let delivery = XCTNSPredicateExpectation(predicate: delivered, object: nil)
        XCTAssertEqual(XCTWaiter.wait(for: [delivery], timeout: 60), .completed, "retry delivers the answer and removes one take")
    }

    private func setSpeechKey(_ key: String) {
        openProvidersHub()
        let customRow = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'providers.configured.custom'")).firstMatch
        swipeTo(customRow, in: app, named: "providers.configured.custom")
        customRow.tap()
        let keyField = app.secureTextFields["provider.detail.apiKey"].exists
            ? app.secureTextFields["provider.detail.apiKey"]
            : app.textFields["provider.detail.apiKey"]
        swipeTo(keyField, in: app, named: "provider.detail.apiKey")
        replace(keyField, with: key)
        let save = app.buttons["provider.detail.save"]
        swipeTo(save, in: app, named: "provider.detail.save")
        save.tap()
    }

    private enum ModelRole {
        case speech
        case language
    }

    private func openProvidersHub() {
        tab(2)
        let providers = app.buttons["settings.providers"]
        swipeTo(providers, in: app, named: "settings.providers")
        providers.tap()
        XCTAssertTrue(app.buttons["providers.add"].waitForExistence(timeout: 5) || app.buttons["providers.appleSpeech"].waitForExistence(timeout: 5),
                      "Providers hub should open")
    }

    private func selectFakeModelInPicker(role: ModelRole) {
        tab(2)
        let rowID = role == .speech ? "settings.speechModels" : "settings.languageModels"
        let row = app.buttons[rowID]
        swipeTo(row, in: app, named: rowID)
        row.tap()
        let prefix = role == .speech ? "picker.speech.model.custom" : "picker.language.model.custom"
        let suffix = role == .speech ? ".whisper-fake" : ".fake"
        let target = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH %@ AND identifier ENDSWITH %@", prefix, suffix)).firstMatch
        if !target.waitForExistence(timeout: 3) {
            let toggle = app.buttons.matching(NSPredicate(format: "identifier BEGINSWITH 'picker.provider.toggle.custom'")).firstMatch
            if toggle.waitForExistence(timeout: 3) {
                toggle.tap()
            }
        }
        swipeTo(target, in: app, named: "\(prefix)\(suffix)")
        target.tap()
        _ = app.buttons[rowID].waitForExistence(timeout: 5)
    }

    private func switchState(_ el: XCUIElement) -> String {
        let inner = el.switches.firstMatch
        if inner.exists, let v = inner.value as? String { return v }
        return (el.value as? String) ?? ""
    }

    private func tapSwitchControl(_ el: XCUIElement) {
        let inner = el.switches.firstMatch
        if inner.exists {
            inner.tap()
        } else {
            el.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
        }
    }

    private func flipSwitch(_ el: XCUIElement, to on: Bool) {
        swipeTo(el, in: app, named: el.identifier)
        let target = on ? "1" : "0"
        if switchState(el) != target {
            tapSwitchControl(el)
        }
        XCTAssertTrue(until(3) { switchState(el) == target }, "\(el.identifier) should be \(target)")
    }

    private func scrollToTop(in screen: XCUIApplication) {
        for _ in 0..<6 {
            if screen.buttons["providers.catalog.filter.all"].exists && screen.buttons["providers.catalog.filter.all"].isHittable {
                return
            }
            screen.swipeDown()
        }
    }

    private func focusTranslateSource() -> XCUIElement {
        tab(0)
        selectFeature("translate")
        let source = app.textViews["voice.source"]
        XCTAssertTrue(source.waitForExistence(timeout: 5), "Translate should show the source editor")
        var keyboardShown = false
        // The first tap after a relaunch can be lost.
        for _ in 0..<3 {
            source.tap()
            keyboardShown = until(3) {
                app.keyboards.firstMatch.exists || keyboardElement(en: "Speak", zh: "说话", timeout: 1).exists
            }
            if keyboardShown { break }
        }
        XCTAssertTrue(keyboardShown, "tapping the source editor should show a keyboard")
        return source
    }

    private func enableVoxtKeyboard() {
        let settings = XCUIApplication(bundleIdentifier: "com.apple.Preferences")
        settings.launch()
        defer { app.activate() }

        // Settings' root rows are labelled buttons in unlabelled cells; deeper pages label the cells.
        func settingsRow(_ title: String, id: String?) -> XCUIElement {
            let named = NSPredicate(format: "identifier == %@ OR label == %@ OR label BEGINSWITH %@",
                                    id ?? title, title, title + ",")
            let cell = settings.cells.matching(named).firstMatch
            let button = settings.cells.buttons.matching(named).firstMatch
            let holder = settings.cells.containing(.staticText, identifier: title).firstMatch
            _ = until(5) { cell.exists || button.exists || holder.exists }
            return cell.exists ? cell : button.exists ? button : holder
        }

        func tapRow(_ title: String, id: String? = nil) {
            let row = settingsRow(title, id: id)
            swipeTo(row, in: settings, named: title)
            row.tap()
        }
        tapRow("General", id: "com.apple.settings.general")
        tapRow("Keyboard")
        tapRow("Keyboards", id: "KEYBOARDS")
        let voxt = settingsRow("Voxt", id: nil)
        if !voxt.exists {
            let add = settings.descendants(matching: .any)
                .matching(NSPredicate(format: "label BEGINSWITH %@", "Add New Keyboard")).firstMatch
            swipeTo(add, in: settings, named: "Add New Keyboard")
            add.tap()
            let label = NSPredicate(format: "label == %@ OR label BEGINSWITH %@", "Voxt", "Voxt")
            let cell = settings.cells.matching(label).firstMatch
            let text = settings.staticTexts.matching(label).firstMatch
            _ = cell.waitForExistence(timeout: 5) // not the top-left back-to-Voxt button while the list animates in
            let keyboard = cell.exists ? cell : text.exists ? text : settings.descendants(matching: .any).matching(label).firstMatch
            swipeTo(keyboard, in: settings, named: "Voxt")
            keyboard.tap()
        }
        tapRow("Voxt")
        let access = settings.switches["Allow Full Access"]
        XCTAssertTrue(access.waitForExistence(timeout: 5), "Settings should show Allow Full Access for Voxt")
        if access.value as? String == "0" {
            // iOS 26 wraps the toggle in the labelled switch: tapping the label does not flip it.
            let toggle = access.switches.firstMatch
            if toggle.exists {
                toggle.tap()
            } else {
                access.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
            }
            let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
            let allows = [settings.alerts.buttons["Allow"], springboard.alerts.buttons["Allow"]]
            XCTAssertTrue(until(5) { allows.contains { $0.exists } }, "Settings should ask to confirm full access")
            allows.first { $0.exists }?.tap()
        }
        XCTAssertEqual(access.value as? String, "1", "Voxt needs full access to the dictation session")
        snap("keyboard-full-access", in: settings)
    }

    @discardableResult
    private func dismissSystemPasswordPrompt(wait: TimeInterval = 0) -> Bool {
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let candidates = ["Not Now", "以后再说", "以后", "暫不"]
        let deadline = Date().addingTimeInterval(wait)
        repeat {
            for host in [springboard, app!] {
                for title in candidates {
                    let alertBtn = host.alerts.buttons[title].firstMatch
                    if alertBtn.exists {
                        alertBtn.tap()
                        return true
                    }
                    let sheetBtn = host.sheets.buttons[title].firstMatch
                    if sheetBtn.exists {
                        sheetBtn.tap()
                        return true
                    }
                    let btn = host.buttons[title].firstMatch
                    if btn.exists && btn.isHittable {
                        btn.tap()
                        return true
                    }
                }
            }
            if Date() < deadline {
                Thread.sleep(forTimeInterval: 0.25)
            }
        } while Date() < deadline
        return false
    }

    private func swipeTo(_ row: XCUIElement, in screen: XCUIApplication, named title: String) {
        _ = row.waitForExistence(timeout: 5)
        for _ in 0..<12 {
            if row.exists {
                let frame = row.frame
                if !frame.isEmpty && frame.minX.isFinite && frame.minY.isFinite && row.isHittable { return }
            }
            if row.exists && !row.isHittable && dismissSystemPasswordPrompt() {
                Thread.sleep(forTimeInterval: 0.3)
                continue
            }
            screen.swipeUp()
        }
        snap("missing-\(title)", in: screen)
        XCTFail("could not reach \(title)")
    }

    private func turnOnReadyKeyboard() {
        tab(2)
        let row = app.buttons["settings.keyboard"]
        swipeTo(row, in: app, named: "settings.keyboard")
        row.tap()
        let ready = app.switches["keyboard.ready"]
        swipeTo(ready, in: app, named: "keyboard.ready")
        XCTAssertTrue(ready.waitForExistence(timeout: 5), "keyboard settings should show Ready when Voxt opens")
        if ready.value as? String == "0" {
            let toggle = ready.switches.firstMatch
            if toggle.exists {
                toggle.tap()
            } else {
                ready.coordinate(withNormalizedOffset: CGVector(dx: 0.95, dy: 0.5)).tap()
            }
        }
        XCTAssertTrue(until(5) { ready.value as? String == "1" }, "the session should start when Voxt opens")
        app.terminate()
        app.launch()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        if springboard.alerts.firstMatch.waitForExistence(timeout: 3) {
            springboard.alerts.firstMatch.buttons.allElementsBoundByIndex.last?.tap()
        }
        sleep(2)
    }

    private func until(_ timeout: TimeInterval, _ condition: () -> Bool) -> Bool {
        let deadline = Date().addingTimeInterval(timeout)
        while !condition() {
            guard Date() < deadline else { return false }
            Thread.sleep(forTimeInterval: 0.2)
        }
        return true
    }

    private func keyboardElement(en: String, zh: String, timeout: TimeInterval = 5) -> XCUIElement {
        let label = NSPredicate(format: "label IN %@ OR label ENDSWITH %@ OR label ENDSWITH %@",
                                argumentArray: [[en, zh], ", " + en, ", " + zh])
        // The keyboard extension's UI is part of the host app's hierarchy; it is no app to query.
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let matches = [app!, springboard].map { $0.descendants(matching: .any).matching(label).firstMatch }
        var found: XCUIElement?
        _ = until(timeout) {
            found = matches.first { $0.exists }
            return found != nil
        }
        return found ?? matches[0]
    }

    private func dismissKeyboardTip() {
        // The QuickPath tip covers the keyboard.
        let label = NSPredicate(format: "label IN %@", argumentArray: [["Continue", "继续"]])
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        let matches = [app!, springboard].map { $0.buttons.matching(label).firstMatch }
        matches.first { $0.exists }?.tap()
    }

    private func showVoxtKeyboard() {
        for attempt in 0...4 {
            dismissKeyboardTip()
            if keyboardElement(en: "Speak", zh: "说话", timeout: 1).exists { return }
            guard attempt < 4 else { break }
            let globe = app.keyboards.buttons["Next keyboard"].firstMatch
            let next = globe.exists ? globe : keyboardElement(en: "Next keyboard", zh: "下一个键盘")
            XCTAssertTrue(next.exists, "the system globe should switch keyboards")
            next.tap()
            // The extension can be slow to load on its first launch.
            if keyboardElement(en: "Speak", zh: "说话", timeout: 8).exists { return }
        }
        XCTFail("could not switch to the Voxt keyboard")
    }

    private func showSystemKeyboard() {
        for attempt in 0...4 {
            dismissKeyboardTip()
            let voxt = keyboardElement(en: "Speak", zh: "说话", timeout: 1).exists
            if !voxt && (app.keyboards.keys["space"].exists || app.keyboards.keys["a"].exists) { return }
            guard attempt < 4 else { break }
            let next = keyboardElement(en: "Next keyboard", zh: "下一个键盘")
            XCTAssertTrue(next.exists, "the globe should switch away from the current keyboard")
            next.tap()
        }
        XCTFail("could not switch to the system keyboard")
    }

    private func dictateIntoSource(_ source: XCUIElement) {
        dismissKeyboardTip()
        let speak = keyboardElement(en: "Speak", zh: "说话")
        XCTAssertTrue(speak.exists, "the Voxt keyboard should be ready to record")
        speak.tap()
        sleep(2)
        let finish = keyboardElement(en: "Finish", zh: "结束")
        XCTAssertTrue(finish.exists, "the recording should offer Finish")
        finish.tap()
        XCTAssertTrue(until(60) { (source.value as? String)?.contains(Self.answer) == true },
                      "the keyboard should type the fake server's answer into the source editor")
    }

    private func rewrite(source text: String?) {
        selectFeature("rewrite")
        if text == nil, app.buttons["voice.clear"].waitForExistence(timeout: 1) {
            app.buttons["voice.clear"].tap()
        }
        let source = app.textViews["voice.source"]
        XCTAssertTrue(source.waitForExistence(timeout: 5))
        if let text {
            source.tap()
            source.typeText(text)
        }
        let record = app.buttons["voice.record"]
        startRecording(record)
        sleep(2)
        record.tap()
        let result = app.staticTexts["voice.result"]
        if !result.waitForExistence(timeout: 30) {
            snap("rewrite-failed")
            XCTFail("no result; status: \(app.staticTexts["voice.status"].firstMatch.label)")
            return
        }
        XCTAssertEqual(result.label, Self.answer)
    }

    /// Taps record, allowing the system's prompts (microphone, speech
    /// recognition) on the first run, then makes sure it records.
    private func startRecording(_ record: XCUIElement) {
        record.tap()
        let springboard = XCUIApplication(bundleIdentifier: "com.apple.springboard")
        var prompted = false
        while springboard.alerts.firstMatch.waitForExistence(timeout: 3) {
            snap("system-prompt")
            springboard.alerts.firstMatch.buttons.allElementsBoundByIndex.last?.tap() // Allow / OK
            prompted = true
        }
        let stopLabel = t("Stop recording", "停止录音")
        if prompted && !until(2, { record.exists && record.label == stopLabel }) {
            record.tap()
        }
        XCTAssertTrue(until(5) { record.exists && record.label == stopLabel }, "recording")
    }

    private func openLocalModels() throws {
        tab(2)
        let providers = app.buttons["settings.providers"].firstMatch
        swipeTo(providers, in: app, named: "settings.providers")
        providers.tap()
        let localANE = app.buttons["providers.localANE"].firstMatch
        guard localANE.waitForExistence(timeout: 3) else {
            throw XCTSkip("built without VoxtLocal")
        }
        swipeTo(localANE, in: app, named: "providers.localANE")
        localANE.tap()
        let manage = app.buttons["localANE.manageModels"].firstMatch
        swipeTo(manage, in: app, named: "localANE.manageModels")
        manage.tap()
        _ = app.descendants(matching: .any)["speech.ane.download"].firstMatch.waitForExistence(timeout: 5)
    }

    private func choose(_ name: String, in picker: String) {
        let row = app.descendants(matching: .any)[picker].firstMatch
        swipeTo(row, in: app, named: picker)
        row.tap()
        let choice = app.buttons.matching(NSPredicate(format: "label BEGINSWITH %@", name)).firstMatch
        XCTAssertTrue(choice.waitForExistence(timeout: 5), "\(picker) should offer \(name)")
        choice.tap()
        XCTAssertTrue(until(5) { shows(name, picker) }, "\(picker) should be \(name)")
    }

    private func shows(_ name: String, _ picker: String) -> Bool {
        let row = app.descendants(matching: .any)[picker].firstMatch
        return row.exists && "\(row.label) \(row.value ?? "")".contains(name)
    }

    private func tab(_ index: Int) {
        let button = app.tabBars.buttons.element(boundBy: index)
        if !button.waitForExistence(timeout: 2) {
            for _ in 0..<4 {
                let back = app.navigationBars.buttons.element(boundBy: 0)
                if back.exists && back.isHittable {
                    back.tap()
                }
                if button.waitForExistence(timeout: 2) { break }
            }
        }
        XCTAssertTrue(button.waitForExistence(timeout: 5), "tab bar button \(index) should be visible")
        button.tap()
    }

    private func replace(_ field: XCUIElement, with text: String) {
        XCTAssertTrue(field.waitForExistence(timeout: 5))
        // At the right end, so that the cursor follows the old text.
        field.coordinate(withNormalizedOffset: CGVector(dx: 0.98, dy: 0.5)).tap()
        let old = (field.value as? String) ?? ""
        if !old.isEmpty && old != field.placeholderValue {
            field.typeText(String(repeating: XCUIKeyboardKey.delete.rawValue, count: old.count))
        }
        field.typeText(text + "\n") // return: the keyboard goes, uncovering the tab bar
    }

    private func snap(_ name: String, in screen: XCUIApplication? = nil) {
        let shot = XCTAttachment(screenshot: (screen ?? app).screenshot())
        shot.name = "\(language)-\(name)"
        shot.lifetime = .keepAlways
        add(shot)
    }
}
