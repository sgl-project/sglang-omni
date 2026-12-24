import Foundation
import Testing

/// Permanent executable enforcement of `Voxt/ios/AGENTS.md` product principles,
/// architecture boundaries, and mandatory git-hook governance.
/// Runs inside `pre-commit`, `./Voxt/ios/scripts/ios-gate.sh`, and `mac-ci.yaml`.
@Suite struct ProductPrinciplesEvalTests {
    private static func repoRootURL() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // VoxtKitTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // VoxtKit
            .deletingLastPathComponent() // ios
            .deletingLastPathComponent() // Voxt
            .deletingLastPathComponent() // repo root
    }

    private static func iosURL() -> URL {
        repoRootURL().appendingPathComponent("Voxt/ios")
    }

    private static func uiSourcesURL() -> URL {
        iosURL().appendingPathComponent("VoxtKit/Sources/VoxtUI")
    }

    private static func read(_ url: URL) throws -> String {
        try String(contentsOf: url, encoding: .utf8)
    }

    @Test func evalNoSilentHardcodedSpacingOutsideFormatter() throws {
        let keyboardModel = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKeyboard/KeyboardModel.swift"))
        #expect(!keyboardModel.contains("func spaced("), "Keyboard insertion layer must never hardcode space injection outside TranscribeTextFormatter/textfmt")
        #expect(!keyboardModel.contains("Self.spaced("), "Keyboard insertion layer must insert formatted text verbatim")
    }

    @Test func evalVoiceHomeAndPickersObeySingleResponsibility() throws {
        let voiceText = try Self.read(Self.uiSourcesURL().appendingPathComponent("VoiceView.swift"))
        #expect(!voiceText.contains("LocalSetupCard("), "VoiceView must never show local model download/setup cards")
        #expect(!voiceText.contains("model.voiceSetup"), "VoiceView must never branch on voiceSetup")

        let pickerText = try Self.read(Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"))
        #expect(!pickerText.contains("LocalFactsText("), "Pickers must use clean 1-line subtitles without marketing tags or download sizes")
        #expect(!pickerText.contains("let choices = LocalCleanupChoice.allCases.filter"), "Pickers must only list installed local cleanup models")

        let statusText = try Self.read(Self.uiSourcesURL().appendingPathComponent("LocalModelStatus.swift"))
        #expect(!statusText.contains("struct LocalModelsSection"), "Dead LocalModelsSection must stay removed")
        #expect(!statusText.contains("struct LocalFactsText"), "Dead LocalFactsText must stay removed")
        #expect(!statusText.contains("struct LocalStageRow"), "Dead LocalStageRow must stay removed")

        let localSetupText = try Self.read(Self.uiSourcesURL().appendingPathComponent("LocalSetupView.swift"))
        #expect(!localSetupText.contains("struct LocalSetupCard"), "Dead LocalSetupCard must stay removed")

        let localModelsText = try Self.read(Self.uiSourcesURL().appendingPathComponent("AppModel+LocalModels.swift"))
        #expect(!localModelsText.contains("wantsLocal"), "Legacy auto-switching wantsLocal state machine must stay removed")
        #expect(!localModelsText.contains("func useLocalModels("), "Legacy bundled useLocalModels must stay removed")
        #expect(!localModelsText.contains("var cleanupOffer"), "Legacy cleanupOffer card state must stay removed")
    }

    @Test func evalNoSilentDisabledInKeyboardMicToggle() throws {
        let keyboardText = try Self.read(Self.uiSourcesURL().appendingPathComponent("KeyboardViews.swift"))
        #expect(!keyboardText.contains(".disabled(!model.canSupportInKeyboardMic)"), "Unavailable toggles must stay tappable and explain why")
        #expect(keyboardText.contains("model.inKeyboardMicUnavailableMessage"))
        #expect(keyboardText.contains("ActiveSpeechPickerSheet(model: model)"))
    }

    @Test func evalPerModelDownloadAndRuntimeVisibility() throws {
        let settingsText = try Self.read(Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"))
        #expect(settingsText.contains("model.isDownloadingLocalParts(parts)"), "Downloads must be scoped strictly per model")
        for token in [
            "Compile & load",
            "Load",
            "Unload",
            "Compiled, in RAM, %@",
            "Compiled, not in RAM, %@",
            "Not compiled, not in RAM, %@",
        ] {
            #expect(settingsText.contains(token), "LocalANEModelsView missing runtime state/control: \(token)")
        }

        let historyText = try Self.read(Self.uiSourcesURL().appendingPathComponent("HistoryView.swift"))
        #expect(historyText.contains("model.retryStatusMessage"), "HistoryView retry spinners must show live stage status")
        #expect(!historyText.contains("Processing with current models…"), "HistoryView must not use vague generic processing copy")

        let aneStoreText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Speech/Qwen3ASRANE/Qwen3ASRANEModelStore.swift"))
        #expect(aneStoreText.contains("autoFailoverMirrors: false"), "Downloaders must never silently auto-switch mirrors")
    }

    @Test func evalGovernanceHooksAndAgentsDocIntact() throws {
        let agentsText = try Self.read(Self.iosURL().appendingPathComponent("AGENTS.md"))
        for anchor in [
            "## Product-Need Chain",
            "## Merge Governance",
            "## Non-Negotiable iOS Product & Architecture Invariants",
            "9. **Whole-system & sibling-surface completeness (no patch-by-push)**",
            "./Voxt/ios/scripts/ios-gate.sh",
            "pre-commit",
            "pre-push",
            "post-merge",
        ] {
            #expect(agentsText.contains(anchor), "Voxt/ios/AGENTS.md missing mandatory governance anchor: \(anchor)")
        }

        let fm = FileManager.default
        let executablePaths = [
            "scripts/install-hooks.sh",
            "scripts/githooks/pre-commit",
            "scripts/githooks/pre-push",
            "scripts/githooks/post-merge",
        ]
        for rel in executablePaths {
            let url = Self.iosURL().appendingPathComponent(rel)
            #expect(fm.fileExists(atPath: url.path), "Missing governance script: \(rel)")
            #expect(fm.isExecutableFile(atPath: url.path), "Governance script must be executable: \(rel)")
        }
    }

    @Test func evalGovernanceDocsContainZeroPrivateInfo() throws {
        let agentsText = try Self.read(Self.iosURL().appendingPathComponent("AGENTS.md"))
        #expect(agentsText.contains("Public-repo privacy"), "Voxt/ios/AGENTS.md must document the Public-repo privacy invariant")

        let docsToScan = [
            "AGENTS.md",
            "scripts/githooks/post-merge",
            "scripts/install-hooks.sh",
        ]
        let forbiddenPatterns = [
            ["/", "Users", "/"].joined(),
            ["/", "Volumes", "/"].joined(),
            ["Auth", "Key_"].joined(),
            ["BEGIN ", "PRIVATE ", "KEY"].joined(),
            ["@", "gmail.com"].joined(),
            ["@users.noreply", ".github.com"].joined(),
            ["-", "testflight"].joined(),
            ["DEVELOPMENT", "_TEAM"].joined(),
            ["sk-", "proj-"].joined(),
        ]
        for rel in docsToScan {
            let text = try Self.read(Self.iosURL().appendingPathComponent(rel))
            for pattern in forbiddenPatterns {
                #expect(!text.contains(pattern), "Governance file \(rel) must not contain private marker: \(pattern)")
            }
        }
    }

    @Test func evalNoSilentDeadActionButtonsInLocalModelsView() throws {
        let statusText = try Self.read(Self.uiSourcesURL().appendingPathComponent("LocalModelStatus.swift"))
        #expect(statusText.contains("var actionMuted = false"), "LocalModelRow must support muted visual state while staying tappable")

        let settingsText = try Self.read(Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"))
        for token in [
            "localPrepareBlockedReason",
            "localDownloadBlockedReason",
            "blockedActionAlert",
            "actionMuted:",
        ] {
            #expect(settingsText.contains(token), "LocalANEModelsView must handle busy/blocked actions with visible feedback: \(token)")
        }
        #expect(
            !settingsText.contains("actionDisabled: disabled || model.downloader == nil || model.isAnyLocalPackageDownloading"),
            "Download buttons must explain why they are blocked instead of silently disabling"
        )
    }

    @Test func evalLocalRuntimeTruthStreamingAndKeyboardCompileSafety() throws {
        let localEngineText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtLocal/LocalEngine.swift"))
        #expect(localEngineText.contains("func setPartialHandler("), "LocalStream must forward early transcripts via setPartialHandler")

        let localModelsText = try Self.read(Self.uiSourcesURL().appendingPathComponent("AppModel+LocalModels.swift"))
        #expect(localModelsText.contains("localReadiness.loadedASR"), "0.6B RAM state must come from LocalReadiness.loadedASR, never settings")
        #expect(localModelsText.contains("localReadiness.loadedCleanup"), "Cleanup RAM state must come from LocalReadiness.loadedCleanup, never settings")
        #expect(localModelsText.contains("LocalEngines.unloadCleanup()"), "Unloading a cleanup model must not evict the ASR model")
        #expect(!localModelsText.contains("if settings.speech.localCleanupModel == choice"), "localCleanupRuntimeState must never guess residency from settings")

        let keyboardViewText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKeyboard/KeyboardView.swift"))
        #expect(keyboardViewText.contains("observeScenePhase: false"), "Keyboard waveform must never pause on extension .background scenePhase")
        #expect(keyboardViewText.contains("compileNeededModel"), "Keyboard must show a 1-tap foreground compile action when an uncompiled local model is selected")

        let pickerText = try Self.read(Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"))
        #expect(pickerText.contains("localSpeechPickerSubtitle"), "Speech picker must display live compile/RAM state for local models")
        #expect(pickerText.contains("localCleanupPickerSubtitle"), "Language picker must display live compile/RAM state for local models")
        #expect(pickerText.contains("openLocalModelsAndCompile"), "Pickers must guide users to foreground compilation when selecting an uncompiled model")
    }

    @Test func evalSingleEntryPointForTelemetryAndDiagnosticsExport() throws {
        let telemetryText = try Self.read(Self.uiSourcesURL().appendingPathComponent("DeveloperTelemetryView.swift"))
        #expect(!telemetryText.contains("exportDiagnosticBundle"), "DeveloperTelemetryView must not duplicate the diagnostics ZIP export button")
        #expect(!telemetryText.contains("Export diagnostics"), "DeveloperTelemetryView must not expose a second Export diagnostics label")
        #expect(!telemetryText.contains("clearTelemetryRuns"), "DeveloperTelemetryView must be read-only without a separate clear button")
        #expect(!telemetryText.contains("Clear telemetry history"), "DeveloperTelemetryView must not duplicate the clear action")

        let settingsText = try Self.read(Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"))
        let devStart = try #require(settingsText.range(of: "struct DeveloperSettings: View"))
        let diagStart = try #require(settingsText.range(of: "struct DiagnosticsSettings: View"))
        let advDiagStart = try #require(settingsText.range(of: "struct OnDeviceAdvancedDiagnosticsView: View"))

        let developerSlice = settingsText[devStart.lowerBound..<diagStart.lowerBound]
        let diagnosticsSlice = settingsText[diagStart.lowerBound..<advDiagStart.lowerBound]

        #expect(!developerSlice.contains("DeveloperTelemetryView"), "DeveloperSettings must not duplicate the Telemetry entry point")
        let enabledGate = try #require(diagnosticsSlice.range(of: "if model.settings.diagnostics.enabled"))
        let telemetryLink = try #require(diagnosticsSlice.range(of: "DeveloperTelemetryView"))
        #expect(telemetryLink.lowerBound > enabledGate.lowerBound, "DiagnosticsSettings must hide Telemetry inside `if model.settings.diagnostics.enabled`")
        #expect(diagnosticsSlice.contains("exportDiagnosticBundle"), "DiagnosticsSettings must own the single diagnostics ZIP export button")

        let logText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Diagnostics/DiagnosticsLog.swift"))
        let recStart = try #require(logText.range(of: "public func recordTelemetryRun("))
        let recEnd = try #require(logText.range(of: "public func queryTelemetryRuns("))
        let recSlice = logText[recStart.lowerBound..<recEnd.lowerBound]
        #expect(recSlice.contains("guard config.enabled"), "recordTelemetryRun must respect DiagnosticsConfig.enabled")

        let historyText = try Self.read(Self.uiSourcesURL().appendingPathComponent("HistoryView.swift"))
        #expect(
            !historyText.contains("if model.settings.developer.enabled || model.settings.diagnostics.enabled"),
            "HistoryView must gate debug controls on hasSensitiveCapture, never bare diagnostics.enabled"
        )
        #expect(
            !historyText.contains("if (model.settings.developer.enabled || model.settings.diagnostics.enabled)"),
            "HistoryView must gate performance card on hasSensitiveCapture, never bare diagnostics.enabled"
        )
    }

    @Test func evalLocal06BRunsDSPAndMDMUIAndLocksAreCohesive() throws {
        let localEnginesText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Speech/LocalEngines.swift"))
        #expect(localEnginesText.contains("func setChunkCleaner("), "LocalEngines must expose setChunkCleaner for 0.6B Go DSP")
        #expect(localEnginesText.contains("func currentChunkCleaner("), "LocalEngines must expose currentChunkCleaner for LocalStream")

        let voiceSessionText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Session/VoiceSession.swift"))
        #expect(voiceSessionText.contains("LocalEngines.setChunkCleaner("), "VoiceSession must attach Go DSP chunk cleaner to LocalEngines")

        let localEngineText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtLocal/LocalEngine.swift"))
        #expect(localEngineText.contains("var latestAudioReport: AudioCleanReport?"), "LocalStream must report DSP metrics via latestAudioReport")
        #expect(localEngineText.contains("LocalEngines.currentChunkCleaner()"), "LocalStream must run the attached Go DSP cleaner")

        let historyText = try Self.read(Self.uiSourcesURL().appendingPathComponent("HistoryView.swift"))
        #expect(!historyText.contains(#"tile(label: "DSP", value: metrics.dspMs.map(HistoryPerformanceFormatter.formatDuration(ms:)) ?? "—")"#), "DSP tile must explain Off instead of bare dash")

        let settingsText = try Self.read(Self.uiSourcesURL().appendingPathComponent("SettingsView.swift"))
        #expect(settingsText.contains("OrganizationMDMView("), "SettingsView must expose Organization & MDM entry")

        let appModelText = try Self.read(Self.uiSourcesURL().appendingPathComponent("AppModel.swift"))
        let applyStart = try #require(appModelText.range(of: "public func applyLibrary("))
        let applySlice = appModelText[applyStart.lowerBound..<appModelText.index(applyStart.lowerBound, offsetBy: 400)]
        #expect(applySlice.contains("isScopeLocked(.importExport)"), "applyLibrary must enforce MDM importExport lock")

        #expect(!localEngineText.contains("buildSystemPrompt(context: nil"), "LocalSpeechEngine must forward custom speech prompt context instead of hardcoding nil")
        #expect(localEngineText.contains("func startStreaming(language: String?, languageHints: [String]?, terms: [Term], prompt: String?)"), "LocalSpeechEngine must implement the 4-arg startStreaming method")

        let takeLogText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Diagnostics/TakeLog.swift"))
        #expect(takeLogText.contains("DiagnosticsLog.shared.currentConfig().enabled"), "TakeLog must obey DiagnosticsConfig.enabled")
        #expect(takeLogText.contains("func clearFiles()"), "TakeLog must support clearing JSONL files")

        let diagLogText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Diagnostics/DiagnosticsLog.swift"))
        #expect(diagLogText.contains("TakeLog.shared?.clearFiles()"), "DiagnosticsLog must purge TakeLog files on disable/clear")

        let agentsText = try Self.read(Self.iosURL().appendingPathComponent("AGENTS.md"))
        #expect(agentsText.contains("8. **Imported / external engine parity & single-owner governance**"), "AGENTS.md must codify Invariant #8")

        let providersText = try Self.read(Self.uiSourcesURL().appendingPathComponent("ProvidersHubView.swift"))
        #expect(providersText.contains("providers.custom.oauthSignIn"), "Custom providers must offer optional standardized OAuth 2.1 sign-in")
        #expect(providersText.contains("providers.custom.discoverModels"), "Custom providers must offer 1-tap /v1/models discovery")
        #expect(providersText.contains("API key (optional)"), "Standardized OAuth must remain optional alongside API key entry")
    }

    @Test func evalProviderPresetsFreshAndLiveDiscoveryEnabled() throws {
        struct PresetDoc: Decodable {
            struct Item: Decodable {
                let id: String
                let defaultModel: String?
                let models: [String]?
            }
            let presets: [Item]
        }

        let retiredDefaults: Set<String> = [
            "gemini-2.5-flash",
            "llama-3.3-70b-versatile",
            "grok-4-1-fast-non-reasoning",
            "meta-llama/Llama-3.3-70B-Instruct-Turbo",
            "voxtral-mini-latest",
        ]

        let presetFiles = [
            Self.repoRootURL().appendingPathComponent("Voxt/internal/llm/presets.json"),
            Self.repoRootURL().appendingPathComponent("Voxt/internal/providers/speech_presets.json"),
        ]
        for file in presetFiles {
            let data = try Data(contentsOf: file)
            let doc = try JSONDecoder().decode(PresetDoc.self, from: data)
            for item in doc.presets {
                guard let def = item.defaultModel, !def.isEmpty else { continue }
                #expect(!retiredDefaults.contains(def), "\(file.lastPathComponent) preset \(item.id) uses retired defaultModel \(def)")
                if let models = item.models, !models.isEmpty {
                    #expect(models.contains(def), "\(file.lastPathComponent) preset \(item.id) defaultModel \(def) missing from models list")
                }
            }
        }

        let onboardingText = try Self.read(Self.uiSourcesURL().appendingPathComponent("OnboardingView.swift"))
        #expect(onboardingText.contains("onboarding.model"), "Onboarding must expose model selection/entry")
        #expect(onboardingText.contains("testLanguageProviderWithModelFallback"), "Onboarding must auto-recover on model_not_found")

        let providersText = try Self.read(Self.uiSourcesURL().appendingPathComponent("ProvidersHubView.swift"))
        #expect(providersText.contains("discoverModelsForAccount"), "Provider detail must support live model discovery for all remote providers")
        #expect(providersText.contains("testSpeechProviderWithModelFallback"), "Provider detail must auto-recover speech models on model_not_found")

        let appModelProvidersText = try Self.read(Self.uiSourcesURL().appendingPathComponent("AppModel+Providers.swift"))
        #expect(appModelProvidersText.contains("func discoveryBaseURL("), "Speech and Language accounts must share discoveryBaseURL")

        let pickerText = try Self.read(Self.uiSourcesURL().appendingPathComponent("ModelPickerSheet.swift"))
        #expect(pickerText.contains("discoverModelsForAccount"), "ProviderModelCatalogView must support live model refresh")
    }

    @Test func evalLocalPerformancePipelinesAndHonestReporting() throws {
        let kbDirectText = try Self.read(Self.iosURL().appendingPathComponent("App/Keyboard/ExperimentalWebKit/KeyboardDirectPipeline.swift"))
        #expect(kbDirectText.contains("recordKeyboardTelemetryRun"), "KeyboardDirectPipeline must persist performance runs via DictationChannel")

        let perfViewText = try Self.read(Self.uiSourcesURL().appendingPathComponent("DeveloperTelemetryView.swift"))
        #expect(perfViewText.contains("ingestPendingKeyboardHistory()"), "DeveloperTelemetryView must ingest pending keyboard history before querying")
        #expect(perfViewText.contains("scenePhase"), "DeveloperTelemetryView must auto-refresh when returning to foreground")

        let modelLoadText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Speech/ModelLoad.swift"))
        #expect(modelLoadText.contains("recordTelemetryRun"), "ModelLoad must record local model compile/load runs")

        let crashRecorderText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Diagnostics/VoxtCrashRecorder.swift"))
        #expect(crashRecorderText.contains("didReceive(_ payloads: [MXMetricPayload])"), "VoxtCrashRecorder must persist MetricKit MXMetricPayload")

        let sessionText = try Self.read(Self.iosURL().appendingPathComponent("VoxtKit/Sources/VoxtKit/Session/VoiceSession.swift"))
        #expect(
            sessionText.contains("uses17B || settings.speech.engine == .local")
                && sessionText.contains("uses17B || snapshot.speech.engine == .local"),
            "VoiceSession must attach Go DSP chunk cleaner for both 1.7B and local 0.6B"
        )
        #expect(sessionText.contains("let llmRan: Bool"), "VoiceSession must gate llmMs on LLM actually running")
    }
}
