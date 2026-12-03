import json
import unicodedata
import unittest
from pathlib import Path

from src.linguistics.sentence_to_gloss import VietnameseToGlossConverter


ROOT = Path(__file__).resolve().parent.parent
with (ROOT / "assets" / "linguistics" / "lexicon.json").open(
    encoding="utf-8"
) as lexicon_file:
    LEXICON = json.load(lexicon_file)


class TestVietnameseToGlossConverter(unittest.TestCase):
    def convert(self, text, available):
        return VietnameseToGlossConverter(LEXICON, available).convert(text)

    def test_longest_phrase_and_unicode_normalization(self):
        decomposed = unicodedata.normalize("NFD", "chú rể")
        result = self.convert(f"  {decomposed.upper()}! ", {"chú rể"})
        self.assertEqual(result["gloss_sequence"], ["chú rể"])
        self.assertEqual(result["unmatched_tokens"], [])

    def test_moves_frequency_adverb_after_predicate(self):
        result = self.convert(
            "em trai thường xuyên học giỏi",
            {"em trai", "thường xuyên", "học giỏi"},
        )
        self.assertEqual(
            result["gloss_sequence"],
            ["em trai", "học giỏi", "thường xuyên"],
        )
        self.assertEqual(
            [rule["rule_id"] for rule in result["applied_rules"]],
            ["R_S2G_FREQUENCY"],
        )

    def test_moves_negation_after_predicate_only_when_both_assets_exist(self):
        result = self.convert("không hiểu", {"không", "hiểu"})
        self.assertEqual(result["gloss_sequence"], ["hiểu", "không"])
        self.assertEqual(
            [rule["rule_id"] for rule in result["applied_rules"]],
            ["R_S2G_NEGATION"],
        )

    def test_places_wh_marker_at_end_and_time_expression_at_front(self):
        result = self.convert(
            "gì bà ngày mai xem",
            {"gì", "bà", "ngày mai", "xem"},
        )
        self.assertEqual(
            result["gloss_sequence"],
            ["ngày mai", "bà", "xem", "gì"],
        )
        self.assertEqual(
            [rule["rule_id"] for rule in result["applied_rules"]],
            ["R_S2G_WH_FINAL", "R_S2G_TIME_TOPIC"],
        )

    def test_thanks_formula_removes_auxiliary_and_preserves_unrecognized_words(self):
        result = self.convert(
            "cảm ơn bà đã giúp đỡ gibberish",
            {"cảm ơn", "bà", "giúp đỡ"},
        )
        self.assertEqual(
            result["gloss_sequence"],
            ["cảm ơn", "bà", "giúp đỡ"],
        )
        self.assertEqual(result["unmatched_tokens"], ["gibberish"])
        self.assertEqual(result["unrecognized_tokens"], ["gibberish"])
        self.assertEqual(
            [rule["rule_id"] for rule in result["applied_rules"]],
            ["R_S2G_THANKS"],
        )

    def test_does_not_apply_thanks_rule_without_all_required_sign_assets(self):
        result = self.convert(
            "cảm ơn bà đã giúp đỡ",
            {"bà", "giúp đỡ"},
        )
        self.assertEqual(result["gloss_sequence"], ["bà", "giúp đỡ"])
        self.assertEqual(result["unmatched_tokens"], ["cảm ơn", "đã"])
        self.assertEqual(result["applied_rules"], [])


if __name__ == "__main__":
    unittest.main()
