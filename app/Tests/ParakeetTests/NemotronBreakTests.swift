import Testing
@testable import ParakeetCore

@Suite("NemotronEngine.lastBreak")
struct NemotronBreakTests {
    @Test("Does not split inside decimal numbers")
    func decimalIsNotSentenceBreak() {
        let text: Substring = "Version 3.5"
        #expect(NemotronEngine.lastBreak(in: text, at: ".?!。？！") == nil)
    }

    @Test("Splits sentence-ending period followed by space")
    func sentenceBreakBeforeNextSentence() {
        let text: Substring = "Runs fast. The model"
        let index = NemotronEngine.lastBreak(in: text, at: ".?!。？！")
        #expect(index != nil)
        if let index {
            #expect(text[..<index] == "Runs fast.")
            #expect(text[index...] == " The model")
        }
    }

    @Test("Splits trailing sentence punctuation after a letter, not after a digit")
    func trailingPunctuation() {
        let word: Substring = "Hello world."
        let wordEnd = NemotronEngine.lastBreak(in: word, at: ".?!。？！")
        #expect(wordEnd == word.endIndex)

        let question: Substring = "Ready?"
        #expect(NemotronEngine.lastBreak(in: question, at: ".?!。？！") == question.endIndex)

        let number: Substring = "Item 3."
        #expect(NemotronEngine.lastBreak(in: number, at: ".?!。？！") == nil)
    }

    @Test("Splits CJK sentence and clause punctuation without requiring a following space")
    func cjkBreaks() {
        let sentence: Substring = "最初の議題です。次の話題"
        let end = NemotronEngine.lastBreak(in: sentence, at: ".?!。？！")
        #expect(end != nil)
        if let end {
            #expect(sentence[..<end] == "最初の議題です。")
            #expect(sentence[end...] == "次の話題")
        }

        let clause: Substring = "東京、大阪、名古屋"
        let comma = NemotronEngine.lastBreak(in: clause, at: ",;:、，")
        #expect(comma != nil)
        if let comma {
            #expect(clause[..<comma] == "東京、大阪、")
            #expect(clause[comma...] == "名古屋")
        }
    }

    @Test("Does not split comma inside formatted numbers")
    func numericCommaIgnored() {
        let text: Substring = "About 3,500"
        #expect(NemotronEngine.lastBreak(in: text, at: ",;:、，") == nil)
    }

    @Test("Splits on space only after the next word has started")
    func spaceBreakRequiresFollowingCharacter() {
        let trailingSpace: Substring = "hello "
        #expect(NemotronEngine.lastBreak(in: trailingSpace, at: " ") == nil)

        let nextWordStarted: Substring = "hello w"
        let index = NemotronEngine.lastBreak(in: nextWordStarted, at: " ")
        #expect(index != nil)
        if let index {
            #expect(nextWordStarted[..<index] == "hello ")
            #expect(nextWordStarted[index...] == "w")
        }
    }
}
