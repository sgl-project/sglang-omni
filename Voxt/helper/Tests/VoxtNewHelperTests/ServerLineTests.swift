import Foundation
@testable import VoxtNewHelper
import VoxtNewHelperKit
import XCTest

/// What the server does with a line of the app before anything else runs.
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

    func testReaderDrainsTemporaryObjectsBeforeTheNextLine() {
        let (server, _) = makeServer()
        weak var pending: NSObject?
        var notified = false
        server.note = { _ in
            let object = NSObject()
            pending = object
            _ = Unmanaged.passRetained(object).autorelease()
            notified = true
        }
        autoreleasepool {
            server.receive(#"{"id":"1","result":{"ok":true}}"#)
            XCTAssertTrue(notified)
            XCTAssertNil(pending)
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
}
