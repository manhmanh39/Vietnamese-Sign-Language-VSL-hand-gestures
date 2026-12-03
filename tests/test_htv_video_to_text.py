from scripts.train_htv_video_to_text import decode_generated


class TokenizerStub:
    all_special_ids = {0, 1, 2}

    def __len__(self):
        return 10

    def convert_ids_to_tokens(self, token_id):
        return {5: "xin", 6: "▁<extra_id_0>", 7: "chào"}.get(token_id, "")

    def decode(self, token_ids, skip_special_tokens=False):
        return " ".join(self.convert_ids_to_tokens(token_id) for token_id in token_ids)


def test_decode_removes_reserved_sentinels_and_out_of_vocabulary_ids():
    assert decode_generated([5, 6, 2, 1, 7, 10], TokenizerStub()) == "xin chào"
