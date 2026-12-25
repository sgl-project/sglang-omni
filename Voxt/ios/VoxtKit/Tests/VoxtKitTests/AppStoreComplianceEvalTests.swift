import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

@Suite(.serialized)
struct AppStoreComplianceEvalTests {
    private static func iosDirectoryURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
    }

    @Test func privacyManifestExistsAndDeclaresRequiredReasonAPIs() throws {
        let manifestURL = Self.iosDirectoryURL().appendingPathComponent("App/Support/PrivacyInfo.xcprivacy")
        let data = try Data(contentsOf: manifestURL)
        let raw = try PropertyListSerialization.propertyList(from: data, options: [], format: nil)
        let dict = try #require(raw as? [String: Any])

        #expect(dict["NSPrivacyTracking"] as? Bool == false)
        let collected = dict["NSPrivacyCollectedDataTypes"] as? [[String: Any]]
        #expect(collected?.isEmpty == true)

        let apis = try #require(dict["NSPrivacyAccessedAPITypes"] as? [[String: Any]])
        func reasons(for category: String) -> Set<String> {
            let match = apis.first { ($0["NSPrivacyAccessedAPIType"] as? String) == category }
            return Set(match?["NSPrivacyAccessedAPITypeReasons"] as? [String] ?? [])
        }
        #expect(reasons(for: "NSPrivacyAccessedAPICategoryUserDefaults").isSuperset(of: ["CA92.1", "1C8F.1"]))
        #expect(reasons(for: "NSPrivacyAccessedAPICategoryFileTimestamp").contains("C617.1"))
        #expect(reasons(for: "NSPrivacyAccessedAPICategoryDiskSpace").isSuperset(of: ["E174.1", "85F4.1"]))

        // Ensure project.yml attaches PrivacyInfo.xcprivacy to all three targets.
        let projectYML = try String(contentsOf: Self.iosDirectoryURL().appendingPathComponent("App/project.yml"), encoding: .utf8)
        let occurrences = projectYML.components(separatedBy: "Support/PrivacyInfo.xcprivacy").count - 1
        #expect(occurrences == 3, "PrivacyInfo.xcprivacy must be bundled in Voxt, VoxtKeyboardExtension, and VoxtLiveActivityExtension")
    }

    @Test func appStoreBuildHidesCodexAndDisablesExternalUpdateFeed() throws {
        let sandbox = URL(fileURLWithPath: "/private/var/mobile/Containers/Data/Application/123/StoreKit/sandboxReceipt")
        AppReleasePolicy.$overrideIsAppStoreBuild.withValue(true) {
            #expect(AppReleasePolicy.isAppStoreBuild)
            #expect(!AppReleasePolicy.allowsUnofficialCodexSignIn)
            #expect(!AppReleasePolicy.allowsExternalUpdateFeed)
            #expect(AppDistributionChannel.detect(receiptURL: sandbox) == .appStore,
                    "App Store build must stay .appStore even under Apple Review's sandboxReceipt")
            #expect(AppDistributionChannel.detect(receiptURL: nil) == .appStore)

            let ids = Set(AIProviderCatalog.allEntries().map(\.id))
            #expect(!ids.contains("codex"), "Unofficial codex sign-in must be hidden in App Store builds")
            #expect(ids.contains("openai"), "Official OpenAI API key provider must remain available")
            #expect(ids.contains("openrouter"), "Official OpenRouter OAuth provider must remain available")
        }

        // Source-level regression guard: UI entry points for codex and external updates must check AppReleasePolicy.
        let onboarding = try String(contentsOf: Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtUI/OnboardingView.swift"), encoding: .utf8)
        let providersHub = try String(contentsOf: Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtUI/ProvidersHubView.swift"), encoding: .utf8)
        let settings = try String(contentsOf: Self.iosDirectoryURL().appendingPathComponent("VoxtKit/Sources/VoxtUI/SettingsView.swift"), encoding: .utf8)
        #expect(onboarding.contains("if AppReleasePolicy.allowsUnofficialCodexSignIn"))
        #expect(providersHub.contains("if AppReleasePolicy.allowsUnofficialCodexSignIn"))
        #expect(settings.contains("AppReleasePolicy.allowsExternalUpdateFeed"))
    }

    @Test func testFlightBuildRetainsCodexAndUpdateFeed() {
        AppReleasePolicy.$overrideIsAppStoreBuild.withValue(false) {
            #expect(!AppReleasePolicy.isAppStoreBuild)
            #expect(AppReleasePolicy.allowsUnofficialCodexSignIn)
            #expect(AppReleasePolicy.allowsExternalUpdateFeed)

            let ids = Set(AIProviderCatalog.allEntries().map(\.id))
            #expect(ids.contains("codex"))
        }
    }

    @Test @MainActor
    func keyboardModelWorksWithoutFullAccessChannel() {
        let model = KeyboardModel(channel: nil, input: FakeInput(), openApp: { _ in })
        model.appear()
        model.disappear()
        #expect(model.status == .needsFullAccess)
    }

    @Test @MainActor
    func zeroKeyAppleSpeechDefaultReadyOutOfTheBox() {
        let dir = scratchDirectory()
        defer { try? FileManager.default.removeItem(at: dir) }
        let app = AppModel(core: FakeCore(), keys: MemoryKeyStore(), recorder: FakeRecorder(), directory: dir, microphoneAllowed: { true })
        #expect(app.settings.speech.engine == .onDevice)
        #expect(app.settings.speech.localModel == .appleSpeech)
        #expect(app.settings.speech.requireOffline)
    }
}
