import Foundation
import Testing
@testable import ParakeetCore

@MainActor
@Suite("Captions")
struct CaptionsTests {
    @Test("Attaches leading punctuation to prior transcript entry without space")
    func punctuationAttaches() {
        let captions = Captions()
        captions.lock("Hello world")
        captions.lock(".")
        #expect(captions.locked == "Hello world.")
        #expect(captions.transcript == ["Hello world."])

        captions.lock("次の文")
        captions.lock("。")
        #expect(captions.locked == "Hello world. 次の文。")
        #expect(captions.transcript == ["Hello world.", "次の文。"])
    }

    @Test("Joins CJK without spaces while keeping spaces for Latin and Korean")
    func spacingByScript() {
        let cjk = Captions()
        cjk.lock("最初の議題は")
        cjk.lock("来期の予算です。")
        #expect(cjk.locked == "最初の議題は来期の予算です。")

        let korean = Captions()
        korean.lock("안녕하세요")
        korean.lock("오늘 회의를 시작하겠습니다.")
        #expect(korean.locked == "안녕하세요 오늘 회의를 시작하겠습니다.")

        let english = Captions()
        english.lock("First sentence.")
        english.lock("Second sentence.")
        #expect(english.locked == "First sentence. Second sentence.")
    }

    @Test("Clears partial text when locking a segment")
    func lockClearsPartial() {
        let captions = Captions()
        captions.update("typing...")
        #expect(captions.partial == "typing...")
        captions.lock("Done.")
        #expect(captions.partial.isEmpty)
        #expect(captions.locked == "Done.")
    }

    @Test("Trims rolling window past 400 characters on a word boundary and adjusts revealed")
    func rollingWindowTrim() {
        let captions = Captions()
        // Build up to 398 characters (57 * 7 - 1 = 398) without triggering trim yet.
        for i in 0..<57 {
            captions.lock("word\(String(format: "%02d", i))")
        }
        #expect(captions.locked.count == 398)
        // Let the typing timer reveal past the ~105 chars that will be dropped.
        let deadline = Date().addingTimeInterval(1.0)
        while captions.revealed < 150 && Date() < deadline {
            RunLoop.main.run(until: Date().addingTimeInterval(0.02))
        }
        let revealedBefore = captions.revealed
        let lengthBefore = captions.locked.count
        #expect(revealedBefore > 110)

        // Crossing 400 triggers trim down to ~300 on a word boundary and shifts `revealed`.
        captions.lock("word57")
        let appendedLength = 1 + "word57".count
        let dropped = (lengthBefore + appendedLength) - captions.locked.count
        #expect(captions.locked.count <= 300)
        #expect(captions.locked.hasPrefix("word"))
        #expect(!captions.locked.hasPrefix("word00"))
        #expect(captions.locked.hasSuffix("word57"))
        #expect(captions.revealed == revealedBefore - dropped)
        // Transcript keeps full history while display window trims.
        #expect(captions.transcript.count == 58)
    }

    @Test("Trims unspaced CJK rolling window cleanly past 400 characters")
    func rollingWindowTrimUnspaced() {
        let captions = Captions()
        // 41 * 10 = 410 > 400 -> trims cleanly to exactly 300 characters on the 41st lock.
        for _ in 0..<41 {
            captions.lock("あいうえおかきくけこ")
        }
        #expect(captions.locked.count == 300)
        #expect(captions.revealed == 0)
    }
}
