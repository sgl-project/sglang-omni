import CoreGraphics
import Foundation
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

/// What the server does with a line of the app before anything else runs. No
/// watch, no look and no event: the acts here are held up.
final class ServerLineTests: XCTestCase {
    private func makeServer() -> (Server, LineReader) {
        let pipe = Pipe()
        let server = Server(out: Writer(handle: pipe.fileHandleForWriting))
        server.ready = true
        return (server, LineReader(pipe.fileHandleForReading))
    }

    /// The next answer; log lines are passed over.
    private func next(_ lines: LineReader) throws -> Incoming {
        while true {
            let line = try Incoming.decode(XCTUnwrap(lines.next(), "no answer"))
            if line.kind == .response { return line }
        }
    }

    /// A line can hold what the user types, also when it is cut or no request.
    func testABadLineIsToldByItsSize() throws {
        let (server, lines) = makeServer()
        var notes: [String] = []
        server.note = { notes.append($0) }
        for bad in [#"{"id":"1","method":"screen.target","params":{"text":"hunter2"#, #"hunter2"#, #""hunter2""#, #"["hunter2"]"#,
                    #"{"method":"hunter2"}"#, #"{"id":"1","result":"hunter2"}"#, #"{"id":"1","error":"hunter2"}"#, #"{"text":"hunter2"}"#] {
            notes = []
            server.receive("  " + bad)
            XCTAssertEqual(notes.count, 1, bad)
            XCTAssertTrue(notes.allSatisfy { $0.contains("\(bad.utf8.count) bytes") && !$0.contains("hunter2") }, "\(notes)")
        }
        notes = []
        server.receive("  ")
        server.receive(#"{"id":"2","method":"screen.act","params":{"target":["hunter2"]}}"#)
        server.receive(#"{"id":"3","method":"hotkey.configure","params":{"bindings":[{"id":"x","modifiers":{},"behavior":"hunter2"}]}}"#)
        XCTAssertEqual(notes, [])
        for _ in 0..<2 {
            let error = try XCTUnwrap(try next(lines).error)
            XCTAssertEqual(error.code, Code.badRequest)
            XCTAssertFalse(error.message.contains("hunter2"), error.message)
        }
    }

    /// The user's dictation can change the field that Return would send. This
    /// paste has no field of a task, so the helper refuses it and posts nothing.
    func testAPasteThatIsNoActEndsTheLook() async throws {
        let (server, lines) = makeServer()
        let seen = try look()
        XCTAssertTrue(server.acts.see(seen, since: server.acts.pasted))
        XCTAssertNotNil(server.acts.view)
        server.receive(#"{"id":"paste","method":"textio.paste","params":{"text":"","targetOnly":true}}"#)
        XCTAssertEqual(try next(lines).id, "paste")
        XCTAssertNil(server.acts.view)
    }

    func testALookDuringAPasteIsNotKept() async throws {
        let (server, _) = makeServer()
        let acts = server.acts, seen = try look(), before = acts.pasted
        await acts.outdated {
            XCTAssertFalse(acts.see(seen, since: before), "from before the paste")
            XCTAssertTrue(acts.see(seen, since: acts.pasted))
        }
        XCTAssertNil(acts.view, "from while the text arrived")
    }

    private func look() throws -> SeenView {
        let screen = CGRect(x: 0, y: 0, width: 4, height: 4)
        let target = try XCTUnwrap(ScreenTarget(pid: 1, windows: [(id: 2, bounds: screen)], focused: nil, displays: [(id: 3, bounds: screen)]))
        return SeenView(id: "v1", target: target, hide: 0, listed: [], focus: nil)
    }

    /// A job.cancel on the line after screen.act finds the job, because the
    /// reader thread itself registers it.
    func testACancelFindsTheActOfTheLineBefore() throws {
        let (server, lines) = makeServer()
        var asked: Thread?
        server.acts.watch.sees = {
            asked = asked ?? Thread.current
            return true
        }
        server.acts.gate.watch(true)
        server.acts.queue.suspend()
        defer { server.acts.queue.resume() }
        server.receive(#"{"id":"act","method":"screen.act","params":{"target":"t"}}"#)
        XCTAssertTrue(asked === Thread.current, "the act was not registered before the next line")
        server.receive(#"{"id":"cancel","method":"job.cancel","params":{"job":"act"}}"#)
        let act = try next(lines), cancel = try next(lines)
        XCTAssertEqual(act.id, "act")
        let result = try act.decodeResult(ScreenActResult.self)
        XCTAssertEqual(result.result, ScreenOutcome.refused)
        XCTAssertEqual(result.reason, ScreenReason.cancelled)
        XCTAssertEqual(cancel.id, "cancel")
        XCTAssertTrue(try cancel.decodeResult(CancelResult.self).cancelled)
    }
}
