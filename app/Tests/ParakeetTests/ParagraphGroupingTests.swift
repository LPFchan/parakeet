import CoreGraphics
import Testing
@testable import ParakeetCore

@Suite("Paragraph grouping")
struct ParagraphGroupingTests {
    @Test("Filters non-text lines like timestamps and bare numbers")
    func filtersNonTextLines() {
        #expect(!Line(text: "02:39 ✓✓", box: CGRect(x: 0, y: 0, width: 60, height: 14)).isText)
        #expect(!Line(text: "12345", box: CGRect(x: 0, y: 0, width: 50, height: 14)).isText)
        #expect(!Line(text: "a", box: CGRect(x: 0, y: 0, width: 10, height: 14)).isText)
        // Single CJK letter counts as 2 letters' worth ("ん。" ends a sentence).
        #expect(Line(text: "ん。", box: CGRect(x: 0, y: 0, width: 20, height: 18)).isText)
        #expect(Line(text: "Hello", box: CGRect(x: 0, y: 0, width: 50, height: 16)).isText)
    }

    @Test("Groups stacked horizontal lines and separates distant blocks")
    func horizontalGrouping() {
        let lines = [
            Line(text: "This is the first line of a", box: CGRect(x: 100, y: 100, width: 300, height: 20)),
            Line(text: "wrapped paragraph that runs", box: CGRect(x: 100, y: 126, width: 295, height: 20)),
            Line(text: "across three lines cleanly.", box: CGRect(x: 100, y: 152, width: 280, height: 20)),
            // Distant second paragraph below.
            Line(text: "Separate paragraph below.", box: CGRect(x: 100, y: 240, width: 260, height: 20)),
        ]
        let grouped = Paragraph.group(lines)
        #expect(grouped.count == 2)
        #expect(grouped[0].text == "This is the first line of a wrapped paragraph that runs across three lines cleanly.")
        #expect(grouped[1].text == "Separate paragraph below.")
    }

    @Test("Joins wrapped CJK lines without spaces")
    func cjkWrappedJoin() {
        let lines = [
            Line(text: "日本語の文章が次の行に", box: CGRect(x: 40, y: 40, width: 240, height: 22)),
            Line(text: "そのまま折り返されます。", box: CGRect(x: 40, y: 68, width: 235, height: 22)),
        ]
        let grouped = Paragraph.group(lines)
        #expect(grouped.count == 1)
        #expect(grouped[0].text == "日本語の文章が次の行にそのまま折り返されます。")
    }

    @Test("Groups vertical manga columns right-to-left and absorbs trailing short kana")
    func verticalMangaColumns() {
        let lines = [
            // Leftmost trailing single-char row belonging to the vertical bubble.
            Line(text: "い。", box: CGRect(x: 148, y: 100, width: 22, height: 30), vertical: false),
            // Middle column.
            Line(text: "今日はいい天", box: CGRect(x: 180, y: 100, width: 24, height: 140), vertical: true),
            // Rightmost column (read first).
            Line(text: "おはよう", box: CGRect(x: 214, y: 100, width: 24, height: 120), vertical: true),
            // Separate speech bubble far to the left.
            Line(text: "本当だね", box: CGRect(x: 40, y: 100, width: 24, height: 120), vertical: true),
        ]
        let grouped = Paragraph.group(lines)
        #expect(grouped.count == 2)
        #expect(grouped[0].vertical)
        #expect(grouped[0].text == "おはよう今日はいい天い。")
        #expect(grouped[1].vertical)
        #expect(grouped[1].text == "本当だね")
    }

    @Test("Splits bullet lists and short headings in Paragraph.items")
    func splitsBulletsAndHeadings() {
        let bullets = [
            Line(text: "- First bullet item here", box: CGRect(x: 20, y: 20, width: 250, height: 18)),
            Line(text: "- Second bullet item here", box: CGRect(x: 20, y: 44, width: 255, height: 18)),
            Line(text: "1. Numbered third item", box: CGRect(x: 20, y: 68, width: 240, height: 18)),
        ]
        let bulletGroups = Paragraph.group(bullets)
        #expect(bulletGroups.count == 3)
        #expect(bulletGroups.map(\.text) == [
            "- First bullet item here",
            "- Second bullet item here",
            "1. Numbered third item",
        ])

        let headingAndBody = [
            Line(text: "Summary", box: CGRect(x: 20, y: 20, width: 90, height: 20)),
            Line(text: "This is the body text underneath the short heading line.", box: CGRect(x: 20, y: 46, width: 380, height: 20)),
        ]
        let split = Paragraph.group(headingAndBody)
        #expect(split.count == 2)
        #expect(split[0].text == "Summary")
        #expect(split[1].text == "This is the body text underneath the short heading line.")
    }
}
