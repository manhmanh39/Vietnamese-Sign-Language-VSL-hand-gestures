from scripts.prepare_htv_slt import source_split


def test_source_split_is_deterministic_and_complete():
    splits = {source_split(f"video-{index}") for index in range(1000)}
    assert splits == {"train", "validation", "test"}
    assert source_split("same-video") == source_split("same-video")


def test_source_split_uses_only_video_identity():
    assert source_split("shared-source-video") == source_split("shared-source-video")
