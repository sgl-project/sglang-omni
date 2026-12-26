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

    func test0OnboardingStepsShowAllFourScreens() {
        for step in ["welcome", "addKeyboard", "fullAccess", "tryIt"] {
            let onboardingApp = XCUIApplication()
            onboardingApp.launchArguments = ["-AppleLanguages", "(\(language))", "-AppleLocale", language == "en" ? "en_US" : "zh_CN"]
            onboardingApp.launchEnvironment["VOXT_TEST_ONBOARDING"] = step
            onboardingApp.launch()
            XCTAssertTrue(onboardingApp.staticTexts["onboarding.title"].waitForExistence(timeout: 5), "onboarding step \(step) should show title")
            snap("onboarding-\(step)", in: onboardingApp)
            onboardingApp.terminate()
        }
    }

    /// Settings, Providers, On-device, in a build with the local models: each cleanup and memory choice can be made and is
    /// still there after a relaunch, Memory shows only with a cleanup model, and a Core AI model cannot be chosen in a
    /// simulator, which has no Core AI. Needs no model files.
    func test0LocalModelChoicesAreKept() throws {
        openLocalModels()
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
            openLocalModels()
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
        openLocalModels()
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

    func test1LanguageModelConnectsToTheServer() {
        tab(2)
        app.buttons["settings.languageModels"].tap()
        let service = app.buttons["lm.service"]
        XCTAssertTrue(service.waitForExistence(timeout: 5))
        service.tap()
        let custom = app.buttons["Custom (OpenAI-compatible)"]
        // The menu is taller than an iPhone SE screen.
        if !custom.waitForExistence(timeout: 2) {
            let ollama = app.buttons["Ollama"].firstMatch
            let menuItem = ollama.exists ? ollama : app.buttons["OpenAI"].firstMatch
            let f = menuItem.frame
            let origin = app.coordinate(withNormalizedOffset: .zero)
            let start = origin.withOffset(CGVector(dx: f.midX, dy: f.midY + 120))
            let end = origin.withOffset(CGVector(dx: f.midX, dy: max(40, f.midY - 120)))
            for _ in 0..<6 {
                if custom.exists { break }
                start.press(forDuration: 0.05, thenDragTo: end, withVelocity: .slow, thenHoldForDuration: 0.3)
            }
            if !custom.exists {
                print(app.debugDescription)
            }
        }
        XCTAssertTrue(custom.waitForExistence(timeout: 5), "the presets come from the Go core")
        custom.tap()
        replace(app.textFields["lm.baseURL"], with: server)
        replace(app.textFields["lm.model"], with: "fake")
        snap("language-model")
        app.buttons["lm.test"].tap()
        let result = app.staticTexts["lm.result"]
        XCTAssertTrue(result.waitForExistence(timeout: 20))
        snap("language-model-tested")
        XCTAssertTrue(result.label.contains(language == "en" ? "Connected in" : "已连接"), result.label)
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
        tab(2)
        app.buttons["settings.speechModels"].tap()
        let remote = app.buttons["speech.remote"]
        XCTAssertTrue(remote.waitForExistence(timeout: 5))
        remote.tap()
        replace(app.textFields["speech.endpoint"], with: server)
        replace(app.secureTextFields["speech.key"], with: "test")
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

    /// On an iPhone of normal width the first tap on Cancel must arm "Discard?", and the first tap on Speak
    /// after a cancel must record again instead of hitting the kept take's Delete button.
    func test7bCancelIsConfirmedAndSpeakRecordsAgain() {
        startRecording(transcribeButton())
        // The navigation bar has a Cancel button too, without the confirmation.
        let cancels = app.buttons.matching(identifier: t("Cancel", "取消")).allElementsBoundByIndex
        cancels.max { $0.frame.minY < $1.frame.minY }?.tap()
        let discard = app.buttons[t("Discard?", "放弃？")]
        XCTAssertTrue(discard.waitForExistence(timeout: 3), "Voice page: Cancel should ask first")
        discard.tap()

        enableVoxtKeyboard()
        turnOnReadyKeyboard()
        _ = focusTranslateSource()
        showVoxtKeyboard()
        for cycle in 1...2 {
            for (en, zh) in [("Speak", "说话"), ("Cancel", "取消"), ("Discard?", "放弃？")] {
                let button = keyboardElement(en: en, zh: zh)
                XCTAssertTrue(button.exists, "Cycle \(cycle): \(en) should show")
                button.tap()
            }
            XCTAssertTrue(keyboardElement(en: "Retry", zh: "重试").exists, "Cycle \(cycle): the cancelled take is kept")
        }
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

        let status = app.staticTexts["voice.status"]
        let failed = NSPredicate { _, _ in record.isEnabled && status.exists }
        let failure = XCTNSPredicateExpectation(predicate: failed, object: nil)
        XCTAssertEqual(XCTWaiter.wait(for: [failure], timeout: 30), .completed, "recognition ended with a problem")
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

            let discard = keyboardElement(en: "Discard?", zh: "放弃？", timeout: 5)
            XCTAssertTrue(discard.exists, "Cycle \(cycle): tapping Cancel must present Discard? confirmation")
            discard.tap()

            let speakAgain = keyboardElement(en: "Speak", zh: "说话", timeout: 8)
            XCTAssertTrue(speakAgain.exists, "Cycle \(cycle): keyboard must return to Speak cleanly after Discard?")
        }
        snap("keyboard-soniox-responsive")
    }

    private func configureSonioxSpeechForKeyboardTest() {
        tab(2)
        let models = app.buttons["settings.speechModels"]
        swipeTo(models, in: app, named: "settings.speechModels")
        models.tap()
        let remote = app.buttons["speech.remote"]
        for _ in 0..<4 where !remote.waitForExistence(timeout: 1) {
            app.swipeDown()
        }
        XCTAssertTrue(remote.waitForExistence(timeout: 5))
        remote.tap()
        let service = app.buttons["speech.service"]
        XCTAssertTrue(service.waitForExistence(timeout: 5), "Speech settings should show service picker")
        service.tap()
        let soniox = app.buttons["Soniox"].firstMatch
        XCTAssertTrue(soniox.waitForExistence(timeout: 5), "Speech service picker should list Soniox")
        soniox.tap()
        replace(app.secureTextFields["speech.key"], with: "test-soniox-key")
    }

    private func setExperimentalInKeyboardMic(enabled: Bool) {
        tab(2)
        var dev = app.buttons["settings.developer"]
        if !dev.waitForExistence(timeout: 2) {
            let version = app.buttons["settings.version"]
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
        let clear = app.buttons["voice.clear"]
        if rawValue == "transcribe" {
            if clear.waitForExistence(timeout: 1) {
                clear.tap()
            }
            return
        }
        if clear.waitForExistence(timeout: 1) {
            clear.tap()
        }
        let more = app.buttons["voice.more"]
        XCTAssertTrue(more.waitForExistence(timeout: 5), "voice.more menu should exist")
        more.tap()
        let fallbackTitle = rawValue == "translate" ? t("Translate", "翻译") : t("Paste & rewrite", "粘贴并改写")
        let item = app.buttons["voice.feature.\(rawValue)"].exists
            ? app.buttons["voice.feature.\(rawValue)"]
            : app.buttons[fallbackTitle]
        XCTAssertTrue(item.waitForExistence(timeout: 5), "voice feature \(rawValue) menu item should exist")
        item.tap()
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
        tab(2)
        let models = app.buttons["settings.speechModels"]
        if models.exists { models.tap() }
        let remote = app.buttons["speech.remote"]
        // A second visit finds the page scrolled down to the key; on a small screen the option is gone.
        for _ in 0..<4 where !remote.waitForExistence(timeout: 1) {
            app.swipeDown()
        }
        XCTAssertTrue(remote.waitForExistence(timeout: 5), "Settings shows the remote speech option")
        remote.tap()
        replace(app.secureTextFields["speech.key"], with: key)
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

    private func swipeTo(_ row: XCUIElement, in screen: XCUIApplication, named title: String) {
        _ = row.waitForExistence(timeout: 5)
        for _ in 0..<8 {
            if row.exists {
                let frame = row.frame
                if !frame.isEmpty && frame.minX.isFinite && frame.minY.isFinite && row.isHittable { return }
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
        if prompted && !app.staticTexts["voice.status"].waitForExistence(timeout: 2) {
            record.tap()
        }
        XCTAssertTrue(app.staticTexts["voice.status"].waitForExistence(timeout: 5), "recording")
    }

    private func openLocalModels() {
        tab(2)
        for id in ["settings.providers", "providers.onDevice"] {
            let row = app.buttons[id].firstMatch
            swipeTo(row, in: app, named: id)
            row.tap()
        }
        _ = app.descendants(matching: .any)["speech.localRecognition"].firstMatch.waitForExistence(timeout: 5)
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
        XCTAssertTrue(button.waitForExistence(timeout: 5))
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
