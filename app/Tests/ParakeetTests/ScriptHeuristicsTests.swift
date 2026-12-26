import CoreGraphics
import Foundation
import Testing
@testable import ParakeetCore

@Suite("CJK & script heuristics")
struct ScriptHeuristicsTests {
    @Test("mostlyJapanese handles mixed Latin+Japanese, pure kana, and foreign quotes")
    func mostlyJapanese() {
        #expect(SnapJob.mostlyJapanese("AnthropicかOpenAiが解決してるだろ"))
        #expect(SnapJob.mostlyJapanese("最初の議題は来期の予算です。"))
        // No kana -> false (Han-only or katakana middle dot alone).
        #expect(!SnapJob.mostlyJapanese("日時：10月12日"))
        #expect(!SnapJob.mostlyJapanese("Hello・World"))
        // Long English or Korean sentence quoting a Japanese word stays non-Japanese.
        #expect(!SnapJob.mostlyJapanese("Thank you very much for everything you did today ありがとう"))
        #expect(!SnapJob.mostlyJapanese("오늘 정말 많이 도와주셔서 진심으로 감사해요 ありがとう"))
    }

    @Test("Issue #15 regression: a lone kana word beside a Traditional Chinese post does not make the screen Japanese")
    func chinesePostWithOneKanaStaysChinese() {
        let paragraphs = [
            "今天天氣真好，我們一起去台北吃晚餐吧，順便聊聊最近的工作計畫。",
            "日時：10月12日",
            "まぼろし",
        ]
        let eastAsianText = paragraphs.map { SnapJob.eastAsian($0) }.joined(separator: "\n")
        let detected = SnapJob.language(of: eastAsianText)
        #expect(detected?.languageCode != "ja")
    }

    @Test("eastAsian strips Latin, digits, and punctuation while keeping Han and kana")
    func eastAsianExtraction() {
        #expect(SnapJob.eastAsian("AnthropicかOpenAiが解決してるだろ 2026!") == "かが解決してるだろ")
        #expect(SnapJob.eastAsian("Hello World 123") == "")
    }

    @Test("onlyHan matches pure Han text with digits/punctuation and rejects kana, Hangul, Latin")
    func onlyHan() {
        #expect(SnapJob.onlyHan("日時：10月12日"))
        #expect(SnapJob.onlyHan("下载完成后"))
        #expect(!SnapJob.onlyHan("12345"))
        #expect(!SnapJob.onlyHan("日時です"))
        #expect(!SnapJob.onlyHan("漢字 ABC"))
        #expect(!SnapJob.onlyHan("漢字 한글"))
    }

    @Test("dashed normalizes vertical OCR trailing dashes after hiragana only")
    func dashedNormalization() {
        #expect(SnapJob.dashed("したが一") == "したが—")
        #expect(SnapJob.dashed("したがー") == "したが—")
        #expect(SnapJob.dashed("したが1") == "したが—")
        #expect(SnapJob.dashed("したが|") == "したが—")
        // Preserves kanji words and katakana long vowels.
        #expect(SnapJob.dashed("世界一") == "世界一")
        #expect(SnapJob.dashed("ハー") == "ハー")
        #expect(SnapJob.dashed("hello-") == "hello-")
    }

    @Test("weight counts CJK/Hangul characters as 2 and ASCII as 1")
    func weightScoring() {
        #expect(SnapJob.weight("abc") == 3)
        #expect(SnapJob.weight("日本語") == 6)
        #expect(SnapJob.weight("한글") == 4)
        #expect(SnapJob.weight("AI技術") == 6)
    }

    @Test("overlap returns intersection area divided by smaller rectangle area")
    func boxOverlap() {
        let a = CGRect(x: 0, y: 0, width: 100, height: 100)
        let b = CGRect(x: 50, y: 0, width: 100, height: 100)
        #expect(abs(SnapJob.overlap(a, b) - 0.5) < 1e-6)

        let inner = CGRect(x: 10, y: 10, width: 20, height: 20)
        #expect(abs(SnapJob.overlap(a, inner) - 1.0) < 1e-6)

        let disjoint = CGRect(x: 200, y: 200, width: 50, height: 50)
        #expect(SnapJob.overlap(a, disjoint) == 0)
    }

    @Test("Locale.Language.isSame distinguishes Chinese scripts and equates English regions")
    func languageEquality() {
        let zhHans = Locale.Language(identifier: "zh-Hans")
        let zhCN = Locale.Language(identifier: "zh-CN")
        let zhHant = Locale.Language(identifier: "zh-Hant")
        let zhTW = Locale.Language(identifier: "zh-TW")
        let enUS = Locale.Language(identifier: "en-US")
        let enGB = Locale.Language(identifier: "en-GB")
        let ja = Locale.Language(identifier: "ja")

        #expect(zhHans.isSame(as: zhCN))
        #expect(zhHant.isSame(as: zhTW))
        #expect(!zhHans.isSame(as: zhHant))
        #expect(enUS.isSame(as: enGB))
        #expect(!enUS.isSame(as: ja))
    }
}
