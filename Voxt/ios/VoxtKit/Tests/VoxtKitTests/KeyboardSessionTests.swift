import Foundation
import Testing
@testable import VoxtBridge
@testable import VoxtKeyboard
@testable import VoxtKit

/// SESSION and INSERT: one request per press, named by the press, the answer and the receipt; a request to a session
/// that is gone is retired.
@MainActor
@Suite struct KeyboardSessionTests {
    private func json(_ url: URL) throws -> [String: Any] {
        try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any] ?? [:]
    }

    @Test func oneRequestNamesThePressTheStopTheAnswerAndTheReceipt() async throws {
        let k = await KeyboardAndHost()
        k.core.answer = ProcessResult(text: "Named.", latencyMillis: 1)
        k.keyboard.press()
        let request = try #require(k.channel.command()?.request)
        #expect(UUID(uuidString: request) != nil)
        k.host.handleCommand()
        await waitUntil { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        k.keyboard.finish()
        #expect(k.channel.command()?.action == .stop && k.channel.command()?.request == request)
        k.host.handleCommand()
        await k.session.settled()
        #expect(try json(k.channel.directory.appendingPathComponent("state.json"))["for"] as? String == request)
        k.keyboard.refresh()
        #expect(k.input.typed == ["Named."])
        #expect(try json(k.channel.directory.appendingPathComponent("ack.json"))["request"] as? String == request)
        #expect(k.channel.pendingRequest() == nil, "taken before it was typed")
    }

    /// The app was relaunched, or turned off and on, before the keyboard saw it go: the recording it showed went to a
    /// session that is gone. The keyboard stops showing it, cancels it in case the new session took the start, and the
    /// next press types its own answer once.
    @Test func aRequestToASessionThatIsGoneIsRetired() async throws {
        let k = await KeyboardAndHost()
        k.keyboard.press()
        k.host.handleCommand()
        await waitUntil { k.session.state == .recording }
        k.keyboard.refresh()
        k.keyboard.release()
        let request = try #require(k.channel.command()?.request)
        k.host.end()
        await k.host.activate()
        k.keyboard.refresh()
        #expect(!k.keyboard.isRecording && k.keyboard.status == .ready)
        #expect(k.channel.command()?.action == .cancel && k.channel.command()?.request == request)
        k.host.handleCommand()
        await k.dictate("New session.")
        #expect(k.input.typed == ["New session."])
    }
}
