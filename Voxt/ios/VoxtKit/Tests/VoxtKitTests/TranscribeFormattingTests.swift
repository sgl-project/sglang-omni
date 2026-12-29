import Foundation
import Testing
import VoxtBridge
@testable import VoxtKit
@testable import VoxtUI

@Suite struct TranscribeFormattingTests {
    static let paritySamples: [String] = [
        "今天是12月18日，想出来hang out的。",
        "明天下午3点半在B2层meeting room见。",
        "我刚把PR提交到GitHub上了，大概改了200行代码。",
        "升级到v2.1.3版本之后修复了bug。",
        "我们14:30开会讨论Q3计划。",
        "准确率从70%提升到了95.5%。",
        "截止日期是2026-12-19别忘了。",
        "大概花了$100或者¥500吧。",
        "用$符号表示美元。",
        "这个模型占8GB内存。",
        "这是**重点**和*斜体*内容。",
        "请看https://github.com/sgl-project/sglang-omni/pull/5388谢谢",
        "请看https://example.com。",
        "发给me@example.com即可。",
        "配置文件在Voxt/ios/App/project.yml里。",
        "运行`go test ./internal/textfmt`看看。",
        "查看[文档](https://example.com/a1b2)即可。",
        #"公式\(x+1=2\)在这里。"#,
        "第一段结束。\n\n第二段结束。",
        "再想想...。",
        "无语……。",
        "嗯。。",
        "Wait...",
        "He moved to the U.S.",
        "Use a fruit, e.g.",
        "¿Cómo estás?",
        "¡Qué bien!",
        "मैं कल आऊँगा।",
        "شکریہ۔",
        "كيف حالك؟",
        "오늘 12월 18일 API를 GitHub에서 확인했어요.",
        "今日12月18日にGitHubでAPIを確認しました。",
        "Ship v2.1.3 on 2026-12-19 at 14:30!",
        "La version 2.1.3 est prête.",
        "Версия 2.1.3 готова.",
        "。",
        ".",
    ]

    @Test func swiftAndGoProduceByteIdenticalOutput() async throws {
        let core = VoxtCore()
        for sample in Self.paritySamples {
            for mode in ChineseSpacingMode.allCases {
                for omit in [false, true] {
                    let swiftOut = TranscribeTextFormatter.format(
                        sample,
                        omitTrailingPeriod: omit,
                        chineseSpacing: mode
                    )
                    let goRes = try await core.process(ProcessRequest(
                        task: "transcribe",
                        text: sample,
                        mainLanguage: "zh",
                        feature: CoreFeature(
                            cleanup: false,
                            omitTrailingPeriod: omit,
                            chineseSpacing: mode.rawValue
                        ),
                        provider: CoreProvider(preset: "custom")
                    ))
                    #expect(
                        swiftOut == goRes.text,
                        "Mismatch for mode=\(mode.rawValue) omit=\(omit) sample=\(sample.debugDescription): swift=\(swiftOut.debugDescription) go=\(goRes.text.debugDescription)"
                    )
                    // Verify idempotence on Swift side as well.
                    let again = TranscribeTextFormatter.format(
                        swiftOut,
                        omitTrailingPeriod: omit,
                        chineseSpacing: mode
                    )
                    #expect(again == swiftOut, "Not idempotent for \(swiftOut.debugDescription)")
                }
            }
        }
    }

    @Test func legacySettingsDecodeDefaultsFormattingFields() throws {
        let legacyJSON = #"""
        {
          "version": 3,
          "transcribe": { "cleanup": true, "structure": true, "prompt": "keep terse" }
        }
        """#
        let decoded = try SettingsStore.decode(Data(legacyJSON.utf8))
        #expect(decoded.transcribe.cleanup == true)
        #expect(decoded.transcribe.structure == true)
        #expect(decoded.transcribe.prompt == "keep terse")
        #expect(decoded.transcribe.omitTrailingPeriod == false)
        #expect(decoded.transcribe.chineseSpacing == .latin)
    }

    @Test func voiceSessionRequestForwardsFormattingOnlyForTranscribe() {
        var settings = AppSettings()
        settings.transcribe.omitTrailingPeriod = true
        settings.transcribe.chineseSpacing = .latinAndDigits
        let keys = MemoryKeyStore()

        let transcribeReq = VoiceSession.request(
            feature: .transcribe, speech: "你好API。", source: "", turns: [], settings: settings, keys: keys
        )
        #expect(transcribeReq.feature.omitTrailingPeriod == true)
        #expect(transcribeReq.feature.chineseSpacing == "latin_and_digits")

        let translateReq = VoiceSession.request(
            feature: .translate, speech: "hello", source: "", turns: [], settings: settings, keys: keys
        )
        #expect(translateReq.feature.omitTrailingPeriod == nil)
        #expect(translateReq.feature.chineseSpacing == nil)

        let rewriteReq = VoiceSession.request(
            feature: .rewrite, speech: "shorter", source: "hello", turns: [], settings: settings, keys: keys
        )
        #expect(rewriteReq.feature.omitTrailingPeriod == nil)
        #expect(rewriteReq.feature.chineseSpacing == nil)
    }

    @Test func libraryExportImportAndICloudSyncPreserveFormatting() throws {
        var src = AppSettings()
        src.transcribe.omitTrailingPeriod = true
        src.transcribe.chineseSpacing = .latinAndDigits

        let lib = src.library
        #expect(lib.transcribe.omitTrailingPeriod == true)
        #expect(lib.transcribe.chineseSpacing == "latin_and_digits")

        var dst = AppSettings()
        _ = dst.apply(lib)
        #expect(dst.transcribe.omitTrailingPeriod == true)
        #expect(dst.transcribe.chineseSpacing == .latinAndDigits)

        // Explicit .off survives round-trip too.
        src.transcribe.omitTrailingPeriod = false
        src.transcribe.chineseSpacing = .off
        _ = dst.apply(src.library)
        #expect(dst.transcribe.omitTrailingPeriod == false)
        #expect(dst.transcribe.chineseSpacing == .off)

        // Legacy library omitting formatting fields preserves local values.
        var legacyLib = Library()
        legacyLib.transcribe = .init(cleanup: true, structure: true, prompt: "p")
        _ = dst.apply(legacyLib)
        #expect(dst.transcribe.omitTrailingPeriod == false)
        #expect(dst.transcribe.chineseSpacing == .off)

        // iCloud sync carries formatting fields cleanly.
        var remoteSettings = AppSettings()
        remoteSettings.transcribe.omitTrailingPeriod = true
        remoteSettings.transcribe.chineseSpacing = .latinAndDigits
        let now = Date()
        let payload = ICloudSettingsPayload(from: remoteSettings, updatedAt: now)
        let data = try JSONEncoder().encode(payload)
        let decodedPayload = try JSONDecoder().decode(ICloudSettingsPayload.self, from: data)
        let merged = ICloudSettingsSync.merge(
            local: AppSettings(),
            localUpdatedAt: now.addingTimeInterval(-60),
            remote: decodedPayload
        )
        #expect(merged.transcribe.omitTrailingPeriod == true)
        #expect(merged.transcribe.chineseSpacing == .latinAndDigits)
    }

    @Test func chineseSpacingVisibilityMatrix() {
        // Pure English user with default .latin -> hidden.
        #expect(!TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "en",
            mainLanguage: "en",
            otherLanguages: [],
            preferredLanguages: ["en-US"],
            chineseSpacing: .latin
        ))
        // Chinese UI -> shown.
        #expect(TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "zh-Hans",
            mainLanguage: "en",
            otherLanguages: [],
            preferredLanguages: ["en-US"],
            chineseSpacing: .latin
        ))
        // English UI following Chinese device -> shown.
        #expect(TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "",
            mainLanguage: "en",
            otherLanguages: [],
            preferredLanguages: ["zh-Hant-TW"],
            chineseSpacing: .latin
        ))
        // English UI + Chinese mainLanguage -> shown.
        #expect(TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "en",
            mainLanguage: "zh-Hans",
            otherLanguages: [],
            preferredLanguages: ["en-US"],
            chineseSpacing: .latin
        ))
        // English UI + Chinese otherLanguage -> shown.
        #expect(TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "en",
            mainLanguage: "en",
            otherLanguages: ["ja", "zh"],
            preferredLanguages: ["en-US"],
            chineseSpacing: .latin
        ))
        // Pure English user who synced a non-default value -> shown so they can change it.
        #expect(TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "en",
            mainLanguage: "en",
            otherLanguages: [],
            preferredLanguages: ["en-US"],
            chineseSpacing: .latinAndDigits
        ))
        #expect(TranscribeFormattingVisibility.shouldShowChineseSpacing(
            uiLanguage: "en",
            mainLanguage: "en",
            otherLanguages: [],
            preferredLanguages: ["en-US"],
            chineseSpacing: .off
        ))
    }

    @Test func experimentalKeyboardMicConfigDecodesLegacyDefaults() throws {
        let json = #"{"enabled": true}"#
        let cfg = try JSONDecoder().decode(ExperimentalKeyboardMicConfig.self, from: Data(json.utf8))
        #expect(cfg.enabled == true)
        #expect(cfg.transcribeOmitTrailingPeriod == false)
        #expect(cfg.transcribeChineseSpacing == "latin")
    }
}
