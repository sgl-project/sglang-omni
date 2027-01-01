import SwiftUI

struct AnswerBlock {
  var text: AttributedString
  var marker = ""
  var heading = false
  var code = false

  static func parse(_ turn: Turn) -> [Self] {
    guard let body = try? AttributedString(markdown: turn.Answer), !body.characters.isEmpty else {
      return [Self(text: AttributedString(turn.Answer))]
    }
    var blocks = [Self]()
    var shownItems = Set<Int>()
    for (intent, range) in body.runs[\.presentationIntent] {
      var block = Self(text: AttributedString(body[range]))
      block.text.presentationIntent = nil
      var ordinal: Int?
      for part in intent?.components ?? [] {
        switch part.kind {
        case .header: block.heading = true
        case .codeBlock: block.code = true
        case .listItem(let n):
          if shownItems.insert(part.identity).inserted { ordinal = n }
        case .unorderedList:
          if ordinal != nil { block.marker = "•" }
          ordinal = nil
        case .orderedList:
          if let ordinal { block.marker = "\(ordinal)." }
          ordinal = nil
        default: break
        }
      }
      for (link, span) in block.text.runs[\.link] {
        if let link, !["http", "https"].contains(link.scheme?.lowercased()) {
          block.text[span].link = nil
        }
      }
      if !block.code {
        for (i, source) in turn.Sources.enumerated() {
          guard let url = URL(string: source.URL), ["http", "https"].contains(url.scheme) else {
            continue
          }
          var cursor = block.text.startIndex
          while let match = block.text[cursor...].range(of: "[\(i + 1)]") {
            if block.text[match].inlinePresentationIntent?.contains(.code) != true {
              block.text[match].link = url
              block.text[match].font = .system(size: 12, weight: .medium)
            }
            cursor = match.upperBound
          }
        }
      }
      blocks.append(block)
    }
    return blocks
  }
}

struct AnswerView: View {
  let blocks: [AnswerBlock]
  init(_ turn: Turn) { blocks = AnswerBlock.parse(turn) }

  var body: some View {
    VStack(alignment: .leading, spacing: 11) {
      ForEach(blocks.indices, id: \.self) { index in
        let block = blocks[index]
        HStack(alignment: .firstTextBaseline, spacing: 7) {
          if !block.marker.isEmpty {
            Text(block.marker).foregroundStyle(.secondary).frame(minWidth: 12, alignment: .trailing)
          }
          Text(block.text)
            .font(
              block.code
                ? .system(size: 13, design: .monospaced)
                : .system(
                  size: block.heading ? 16 : 15, weight: block.heading ? .semibold : .regular)
            )
            .lineSpacing(3).fixedSize(horizontal: false, vertical: true)
        }
      }
    }.textSelection(.enabled)
  }
}
