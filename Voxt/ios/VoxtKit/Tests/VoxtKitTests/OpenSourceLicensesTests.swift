import Foundation
import Testing
@testable import VoxtUI

@Suite struct OpenSourceLicensesTests {
    @Test func bundledLicensesDecodeAndContainKeyLibraries() {
        let licenses = OpenSourceLicensesStore.load()
        #expect(licenses.count >= 8)

        let ids = licenses.map(\.id)
        #expect(Set(ids).count == ids.count, "Duplicate license IDs found")

        let sorted = licenses.sorted { lhs, rhs in
            let cmp = lhs.name.localizedCaseInsensitiveCompare(rhs.name)
            if cmp == .orderedSame {
                return lhs.id < rhs.id
            }
            return cmp == .orderedAscending
        }
        #expect(licenses.map(\.id) == sorted.map(\.id), "Licenses should be sorted alphabetically")

        let names = Set(licenses.map(\.name))
        #expect(names.contains("github.com/coder/websocket"))
        #expect(names.contains("GTCRN"))
        #expect(names.contains("golang.org/x/text"))
        #expect(names.contains("Voxt (SGLang Omni)"))
        #expect(names.contains("qwen3-asr-ane"))
        #expect(!names.contains("Qwen3-ASR-1.7B-CoreAI-ANE"))

        let aneRepo = licenses.first { $0.name == "qwen3-asr-ane" }
        #expect(aneRepo?.url == "https://github.com/luokelabs/qwen3-asr-ane")
        #expect(aneRepo?.licenseName == "Apache-2.0")
        #expect(aneRepo?.licenseText.contains("https://huggingface.co/luokelabs/Qwen3-ASR-1.7B-CoreAI-ANE") == true)

        let cleanup = licenses.first { $0.name == "Qwen3.5-0.8B-Base-CoreAI-ANE" }
        #expect(cleanup?.url == "https://huggingface.co/luokelabs/Qwen3.5-0.8B-Base-CoreAI-ANE")
        #expect(cleanup?.licenseText.contains("Copyright 2026 Alibaba Cloud") == true)
    }

    @Test func everyBundledLicenseHasCompleteMetadataAndValidURL() {
        let licenses = OpenSourceLicensesStore.load()
        #expect(!licenses.isEmpty)

        for item in licenses {
            #expect(!item.id.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            #expect(!item.name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
            #expect(!item.author.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "Missing author for \(item.name)")
            #expect(!item.licenseName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "Missing licenseName for \(item.name)")
            #expect(item.licenseText.trimmingCharacters(in: .whitespacesAndNewlines).count >= 200, "License text too short for \(item.name)")

            let parsedURL = item.repositoryURL
            #expect(parsedURL != nil, "Invalid URL for \(item.name): \(item.url)")
            #expect(parsedURL?.scheme == "https", "Non-HTTPS URL for \(item.name): \(item.url)")
            #expect(!(parsedURL?.host?.isEmpty ?? true), "Missing host for \(item.name): \(item.url)")
        }
    }

    @Test func filterMatchesByNameAuthorLicenseAndURL() {
        let licenses = OpenSourceLicensesStore.load()

        #expect(OpenSourceLicensesStore.filter(licenses, query: "").count == licenses.count)
        #expect(OpenSourceLicensesStore.filter(licenses, query: "   ").count == licenses.count)

        let websocket = OpenSourceLicensesStore.filter(licenses, query: "websocket")
        #expect(websocket.contains { $0.name == "github.com/coder/websocket" })

        let gtcrnByName = OpenSourceLicensesStore.filter(licenses, query: "gtcrn")
        #expect(gtcrnByName.contains { $0.name == "GTCRN" })

        let gtcrnByAuthor = OpenSourceLicensesStore.filter(licenses, query: "Xiaobin")
        #expect(gtcrnByAuthor.contains { $0.name == "GTCRN" })

        let mitMatches = OpenSourceLicensesStore.filter(licenses, query: "MIT")
        #expect(!mitMatches.isEmpty)
        #expect(mitMatches.allSatisfy {
            $0.licenseName.localizedCaseInsensitiveContains("MIT")
                || $0.name.localizedCaseInsensitiveContains("MIT")
                || $0.author.localizedCaseInsensitiveContains("MIT")
                || $0.url.localizedCaseInsensitiveContains("MIT")
        })

        let none = OpenSourceLicensesStore.filter(licenses, query: "nonexistent-library-xyz-999")
        #expect(none.isEmpty)
    }

    @Test func trademarkNoticesAreSortedUniqueAndCoverAllSupportedBrands() {
        let entries = ThirdPartyTrademarkNotices.entries
        #expect(entries.count >= 25)
        let ids = entries.map(\.id)
        #expect(Set(ids).count == ids.count, "Duplicate trademark IDs found")

        let sorted = entries.sorted { lhs, rhs in
            lhs.id < rhs.id
        }
        #expect(entries.map(\.id) == sorted.map(\.id), "Trademark notices should stay sorted by ID")

        let allBrands = entries.map(\.brand).joined(separator: " ").lowercased()
        for expected in [
            "openai", "chatgpt", "notion", "feishu", "lark", "linear",
            "confluence", "jira", "asana", "google", "gemini", "anthropic",
            "deepseek", "xai", "alibaba", "qwen", "volcengine", "doubao",
            "zhipu", "minimax", "stepfun", "xiaomi", "mimo", "soniox", "muse",
            "moss", "siliconflow", "moonshot", "kimi", "openrouter",
            "ollama", "omlx", "lm studio", "apple", "siri"
        ] {
            #expect(allBrands.contains(expected), "Missing trademark attribution for \(expected)")
        }
        for item in entries {
            #expect(!item.owner.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, "Missing owner for \(item.brand)")
        }
    }
}
