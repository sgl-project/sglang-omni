import Foundation
import Testing
import VoxtKit

@Suite struct OnboardingTests {
    private func freshDefaults() -> UserDefaults {
        let suite = "voxt.onboarding.test.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suite)!
        defaults.removePersistentDomain(forName: suite)
        return defaults
    }

    @Test func freshInstallStartsAtWelcomeAndAdvancesThroughTryIt() {
        var progress = OnboardingProgress.load(from: freshDefaults(), alreadySetUp: false, environment: [:])
        #expect(progress.screen == .welcome)

        progress.advance()
        #expect(progress.screen == .addKeyboard)
        progress.advance()
        #expect(progress.screen == .fullAccess)
        progress.advance()
        #expect(progress.screen == .connectAI)
        progress.advance()
        #expect(progress.screen == .tryIt)
        progress.advance()
        #expect(progress.screen == .systemAccess)
        progress.advance()
        #expect(progress.screen == nil)
        #expect(progress.isDone)

        progress.goTo(.connectAI)
        #expect(progress.screen == .connectAI)
        #expect(!progress.isDone)
    }

    @Test func existingUserSkipsWalkthroughAndSetUpAgainReopensKeyboardSteps() {
        var progress = OnboardingProgress.load(from: freshDefaults(), alreadySetUp: true, environment: [:])
        #expect(progress.screen == nil)
        #expect(progress.isDone)

        progress.setUpAgain()
        #expect(progress.screen == .addKeyboard)
        #expect(!progress.isDone)
    }

    @Test func progressPersistsAcrossLaunchesAndHonorsLaunchOverride() {
        let defaults = freshDefaults()
        let progress = OnboardingProgress(step: .fullAccess, isDone: false)
        progress.save(to: defaults)

        let reloaded = OnboardingProgress.load(from: defaults, alreadySetUp: false, environment: [:])
        #expect(reloaded == progress)

        let forced = OnboardingProgress.load(from: defaults, alreadySetUp: true, environment: ["VOXT_TEST_ONBOARDING": "addKeyboard"])
        #expect(forced.screen == .addKeyboard)

        let forcedDone = OnboardingProgress.load(from: defaults, alreadySetUp: false, environment: ["VOXT_TEST_ONBOARDING": "done"])
        #expect(forcedDone.screen == nil)
    }

    @Test func tryItProgressTracksSwitchReadyAndDone() {
        var tryIt = TryItProgress(startHistoryCount: 2)
        #expect(tryIt.card(keyboardEnabled: false, keyboardActive: false, historyCount: 2) == .switchKeyboard)
        #expect(tryIt.card(keyboardEnabled: true, keyboardActive: true, historyCount: 2) == .ready)

        tryIt.keyboardChanged(at: Date())
        #expect(tryIt.card(keyboardEnabled: true, keyboardActive: false, historyCount: 2) == .ready)
        #expect(tryIt.card(keyboardEnabled: true, keyboardActive: true, historyCount: 3) == .done)
    }
}
