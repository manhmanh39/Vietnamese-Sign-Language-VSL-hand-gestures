import unittest

from scripts.training.train_trivis_ctc_v4 import (
    decode_character_sequence,
    decode_subword_sequence,
    encode_target_sequence,
    train_subword_tokenizer,
    update_validation_progress,
)


class CtcTargetUnitTests(unittest.TestCase):
    def test_character_targets_preserve_gloss_boundaries(self):
        token_to_id = {"<blank>": 0, "a": 1, "b": 2, "<sep>": 3}
        self.assertEqual(
            encode_target_sequence(["ab", "ba"], token_to_id, "character"),
            [1, 2, 3, 2, 1],
        )

    def test_character_targets_reject_unseen_characters(self):
        token_to_id = {"<blank>": 0, "a": 1, "<sep>": 2}
        self.assertIsNone(
            encode_target_sequence(["a?", "a"], token_to_id, "character")
        )

    def test_character_decode_restores_unicode_gloss_tokens(self):
        token_names = ["<blank>", "á", "n", " ", "đ", "i", "<sep>"]
        self.assertEqual(
            decode_character_sequence([1, 2, 3, 4, 5, 6, 4, 5], token_names),
            ["án đi", "đi"],
        )

    def test_gloss_targets_keep_existing_vocabulary_behavior(self):
        token_to_id = {"<blank>": 0, "HELLO": 1}
        self.assertEqual(
            encode_target_sequence(["HELLO"], token_to_id, "gloss"),
            [1],
        )
        self.assertIsNone(
            encode_target_sequence(["UNKNOWN"], token_to_id, "gloss")
        )

    def test_subword_targets_round_trip_unseen_characters_and_gloss_boundaries(self):
        processor, _ = train_subword_tokenizer(["xin chào", "học sinh"], 300)
        pieces = [
            processor.id_to_piece(index)
            for index in range(processor.get_piece_size())
        ]
        token_names = ["<blank>"] + pieces + ["<sep>"]
        token_to_id = {piece: index + 1 for index, piece in enumerate(pieces)}
        token_to_id["<sep>"] = len(token_names) - 1

        encoded = encode_target_sequence(
            ["xin chào", "mới"], token_to_id, "subword", processor
        )

        self.assertIsNotNone(encoded)
        self.assertEqual(
            decode_subword_sequence(encoded, token_names, processor),
            ["xin chào", "mới"],
        )

    def test_raw_validation_best_is_saved_even_below_early_stop_min_delta(self):
        checkpoint_metric, patience_metric, stale_epochs, checkpoint_improved = (
            update_validation_progress(0.4994, 0.5, 0.5, 0, 0.001)
        )

        self.assertTrue(checkpoint_improved)
        self.assertEqual(checkpoint_metric, 0.4994)
        self.assertEqual(patience_metric, 0.5)
        self.assertEqual(stale_epochs, 1)


if __name__ == "__main__":
    unittest.main()
