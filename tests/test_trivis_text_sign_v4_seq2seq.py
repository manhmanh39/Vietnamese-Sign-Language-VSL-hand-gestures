from scripts.training.train_trivis_text_sign_v4_seq2seq import BOS, EOS, UNK, decode


def test_decode_maps_character_ids_from_offset_four():
    assert decode([BOS, 4, 5, EOS, 4], ["a", "b"]) == "ab"


def test_decode_preserves_unknown_output_marker():
    assert decode([UNK, EOS], ["a"]) == "\ufffd"
