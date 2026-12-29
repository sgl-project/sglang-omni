import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit
@testable import VoxtUI

struct DictionaryLearnerTests {

    // MARK: - Core Vocabulary Extraction (Pure Terms, Zero Alias Pollution)

    @Test func detectsChineseBrandCorrectionAsCleanVocabularyTerm() {
        let suggestion = DictionaryLearner.detectCorrection(
            original: "马克斯语音输入法",
            edited: "Voxt 语音输入法"
        )
        #expect(suggestion == DictionarySuggestion(term: "Voxt", alias: ""))
    }

    @Test func detectsMixedScriptMiddleCorrection() {
        let suggestion = DictionaryLearner.detectCorrection(
            original: "今天用客来德写代码效率很高",
            edited: "今天用 Claude 写代码效率很高"
        )
        #expect(suggestion == DictionarySuggestion(term: "Claude", alias: ""))
    }

    @Test func detectsEnglishCasingExpansionAcrossWordBoundary() {
        let suggestion = DictionaryLearner.detectCorrection(
            original: "I use voxt every day",
            edited: "I use Voxt every day"
        )
        #expect(suggestion == DictionarySuggestion(term: "Voxt", alias: ""))
    }

    @Test func detectsEnglishTechnicalTermSpellingCorrection() {
        let suggestion = DictionaryLearner.detectCorrection(
            original: "Deploy the service on kuber netes cluster",
            edited: "Deploy the service on Kubernetes cluster"
        )
        #expect(suggestion == DictionarySuggestion(term: "Kubernetes", alias: ""))
    }

    @Test func detectsMultiEditInOnePassPreferringBrandTerm() {
        // Real shopping-mall regression: user corrects both "马克斯" -> "Voxt" and "说法" -> "输入法" in one edit.
        let suggestion = DictionaryLearner.detectCorrection(
            original: "马克斯语音说法",
            edited: "Voxt 语音输入法"
        )
        #expect(suggestion == DictionarySuggestion(term: "Voxt", alias: ""))
    }

    @Test func detectsShortStandaloneTermCorrection() {
        let suggestion = DictionaryLearner.detectCorrection(
            original: "马克斯",
            edited: "Voxt"
        )
        #expect(suggestion == DictionarySuggestion(term: "Voxt", alias: ""))
    }

    // MARK: - 3-Tier Precision Filter (Common Typos vs True Dictionary Terms)

    @Test func defersCommonEnglishWordOnFirstEditAndPromotesOnSecondWithoutBogusAlias() {
        // Real iPhone Build 48 regression: "软历" -> "evaluation" is an ordinary English word.
        // Edit #1 must NOT nag the user with a dictionary popup, and must NOT bind "软历" as an alias.
        let first = DictionaryLearner.evaluateCorrection(
            original: "但是你要注意软历这个事情",
            edited: "但是你要注意 evaluation 这个事情"
        )
        #expect(first == .deferUntilRepeated(DictionarySuggestion(term: "evaluation", alias: "")))

        // If ASR repeatedly mishears "evaluation", edit #2 promotes to a clean term-only suggestion.
        let second = DictionaryLearner.evaluateCorrection(
            original: "这个软历框架很重要",
            edited: "这个 evaluation 框架很重要",
            priorRepeatCount: { $0 == "evaluation" ? 1 : 0 }
        )
        #expect(second == .suggest(DictionarySuggestion(term: "evaluation", alias: "")))
    }

    @Test func rejectsOrdinaryChineseTypoButAcceptsChineseHomophoneProperNoun() {
        // Ordinary Chinese ASR typo / meaning swap ("手机卖的" -> "手机端的") must NOT trigger on 1st edit.
        let typo = DictionaryLearner.detectCorrection(
            original: "本身你在Mac上的手机卖的都是统一做一个东西",
            edited: "本身你在Mac上的手机端的都是统一做一个东西"
        )
        #expect(typo == nil)

        // Everyday Chinese word swap ("今天" -> "明天") must NOT trigger.
        let swap = DictionaryLearner.detectCorrection(
            original: "今天去公园散步",
            edited: "明天去公园散步"
        )
        #expect(swap == nil)

        // True Chinese homophone proper-noun fix ("张伟" -> "张玮") DOES trigger on 1st edit as clean term "张玮"!
        let homophone = DictionaryLearner.detectCorrection(
            original: "等会联系一下张伟确认方案",
            edited: "等会联系一下张玮确认方案"
        )
        #expect(homophone == DictionarySuggestion(term: "张玮", alias: ""))
    }

    @Test func acceptsTechnicalIdentifiersAcronymsAndBrandNamesImmediately() {
        #expect(DictionaryLearner.detectCorrection(
            original: "直接用千问三跑测试",
            edited: "直接用 Qwen3-ASR 跑测试"
        ) == DictionarySuggestion(term: "Qwen3-ASR", alias: ""))

        #expect(DictionaryLearner.detectCorrection(
            original: "用思格朗部署服务",
            edited: "用 SGLang 部署服务"
        ) == DictionarySuggestion(term: "SGLang", alias: ""))
    }

    @Test func sentenceStartCapitalizedCommonWordIsNotTreatedAsProperNoun() {
        let decision = DictionaryLearner.evaluateCorrection(
            original: "Testing is very important",
            edited: "Evaluation is very important"
        )
        if case .suggest = decision {
            Issue.record("Sentence-initial capitalized common English word should not trigger Tier 1")
        }
    }

    // MARK: - False Positive Guards

    @Test func rejectsFullSentenceRewrite() {
        let suggestion = DictionaryLearner.detectCorrection(
            original: "今天天气非常好我们去公园散步吧顺便买杯咖啡",
            edited: "明天下午三点开项目进度评审会请大家准时参加"
        )
        #expect(suggestion == nil)
    }

    @Test func rejectsPureDeletionOrPureInsertion() {
        #expect(DictionaryLearner.detectCorrection(original: "打开 Voxt 设置", edited: "打开设置") == nil)
        #expect(DictionaryLearner.detectCorrection(original: "打开设置", edited: "打开 Voxt 设置") == nil)
    }

    @Test func rejectsPurePunctuationAndNumbers() {
        #expect(DictionaryLearner.detectCorrection(original: "你好世界。", edited: "你好世界！") == nil)
        #expect(DictionaryLearner.detectCorrection(original: "今天花了 120 元", edited: "今天花了 150 元") == nil)
    }

    @Test func rejectsAlreadyKnownTerm() {
        let known = [KnownDictionaryTerm(term: "Voxt", aliases: [])]

        #expect(DictionaryLearner.detectCorrection(
            original: "马克斯语音输入法",
            edited: "Voxt 语音输入法",
            knownTerms: known
        ) == nil)

        #expect(DictionaryLearner.detectCorrection(
            original: "I use voxt daily",
            edited: "I use Voxt daily",
            knownTerms: known
        ) == nil)
    }

    // MARK: - Field / Cross-Keyboard Detection

    @Test func detectsCorrectionAfterSwitchingAwayAndBack() {
        let now = Date()
        let docID = UUID().uuidString
        let tracked = TrackedInsertion(
            text: "马克斯语音输入法",
            prefixAnchor: DictionaryLearner.makePrefixAnchor(from: "我正在测试"),
            documentID: docID,
            insertedAt: now
        )

        let suggestion = DictionaryLearner.detectCorrectionInField(
            tracked: tracked,
            beforeCaret: "我正在测试Voxt 语音输入法",
            afterCaret: "",
            currentDocumentID: docID,
            now: now.addingTimeInterval(15)
        )
        #expect(suggestion == DictionarySuggestion(term: "Voxt", alias: ""))
    }

    @Test func rejectsExpiredOrDifferentDocumentCorrection() {
        let now = Date()
        let tracked = TrackedInsertion(
            text: "马克斯语音输入法",
            prefixAnchor: "",
            documentID: "doc-A",
            insertedAt: now
        )

        #expect(DictionaryLearner.detectCorrectionInField(
            tracked: tracked,
            beforeCaret: "Voxt 语音输入法",
            afterCaret: "",
            currentDocumentID: "doc-B",
            now: now.addingTimeInterval(10)
        ) == nil)

        #expect(DictionaryLearner.detectCorrectionInField(
            tracked: tracked,
            beforeCaret: "Voxt 语音输入法",
            afterCaret: "",
            currentDocumentID: "doc-A",
            now: now.addingTimeInterval(360)
        ) == nil)
    }

    // MARK: - End-to-End Keyboard -> App Group Channel -> AppModel Learning

    @Test @MainActor func keyboardCrossSwitchEditLearnsCleanVocabularyTermIntoAppModel() async throws {
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent("voxt-learn-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let channel = DictationChannel(directory: dir.appendingPathComponent("Dictation", isDirectory: true), name: "test.learn.\(UUID().uuidString)")
        let docID = UUID()

        final class MockField: TextInput {
            var isReadyForInput = true
            var documentIdentifier: UUID?
            var documentContextBeforeInput: String?
            var documentContextAfterInput: String?
            var selectedText: String?

            func insertText(_ text: String) {
                documentContextBeforeInput = (documentContextBeforeInput ?? "") + text
            }

            func deleteBackward() {
                guard var before = documentContextBeforeInput, !before.isEmpty else { return }
                before.removeLast()
                documentContextBeforeInput = before
            }
        }

        let field = MockField()
        field.documentIdentifier = docID
        field.documentContextBeforeInput = "测试："

        try channel.publish(DictationState(
            phase: .done,
            feature: .transcribe,
            result: "马克斯语音输入法",
            resultID: 1,
            command: 1,
            aliveUntil: Date().addingTimeInterval(30)
        ))

        let keyboard = KeyboardModel(channel: channel, input: field, openApp: { _ in })
        keyboard.appear()
        try channel.publish(DictationState(
            phase: .done,
            feature: .transcribe,
            result: "马克斯语音输入法",
            resultID: 2,
            command: 2,
            aliveUntil: Date().addingTimeInterval(30)
        ))
        keyboard.refresh(checkLanguage: false)
        #expect(field.documentContextBeforeInput == "测试：马克斯语音输入法")
        #expect(keyboard.dictionarySuggestion == nil)

        // User switches away to system keyboard, edits "马克斯" -> "Voxt ", and switches back!
        keyboard.disappear()
        field.documentContextBeforeInput = "测试：Voxt 语音输入法"
        keyboard.appear()

        #expect(keyboard.dictionarySuggestion == DictionarySuggestion(term: "Voxt", alias: ""))

        // User taps "Add to Dictionary" on the keyboard pill.
        keyboard.acceptDictionarySuggestion()
        #expect(keyboard.dictionarySuggestion == nil)
        #expect(keyboard.learnedDictionaryTerm == "Voxt")

        // Container app ingests the queued term as clean Term(term: "Voxt", aliases: []).
        let app = AppModel(
            core: FakeCore(),
            keys: MemoryKeyStore(),
            recorder: FakeRecorder(),
            directory: dir.appendingPathComponent("App", isDirectory: true),
            channel: channel,
            microphoneAllowed: { true }
        )

        #expect(app.settings.dictionary.enabled == true)
        #expect(app.settings.dictionary.terms.contains(Term(term: "Voxt", aliases: [])))
        #expect(channel.knownTerms().contains(KnownDictionaryTerm(term: "Voxt", aliases: [])))

        // Re-learning the same term does not duplicate it.
        app.learnDictionarySuggestion(DictionarySuggestion(term: "Voxt", alias: ""))
        let voxtTerms = app.settings.dictionary.terms.filter { $0.term == "Voxt" }
        #expect(voxtTerms.count == 1)
    }
}
