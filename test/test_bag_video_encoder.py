"""Codec options every segment encoder opens with."""

import pytest

from rosetta.bag_video_encoder import segment_codec_options


@pytest.mark.parametrize("vcodec", ["h264_nvmpi", "hevc_nvmpi"])
def test_nvmpi_gets_a_packet_pool_that_cannot_overflow(vcodec):
    assert segment_codec_options(vcodec)["packet_pool_size"] == "32"


def test_caller_packet_pool_size_wins():
    options = segment_codec_options("h264_nvmpi", {"packet_pool_size": "24"})
    assert options["packet_pool_size"] == "24"


@pytest.mark.parametrize("vcodec", ["h264", "libx264", "libsvtav1", "h264_nvenc"])
def test_other_encoders_get_no_nvmpi_option(vcodec):
    assert segment_codec_options(vcodec, {"g": "2"}) == {"g": "2", "bf": "0"}


def test_b_frames_are_always_off():
    assert segment_codec_options("libx264", {"bf": "3"})["bf"] == "0"
