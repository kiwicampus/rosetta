"""Codec options PlannedBagVideoEncoder hands to every segment encoder."""

import pytest

from rosetta.bag_video_encoder import PlannedBagVideoEncoder


@pytest.mark.parametrize("vcodec", ["h264_nvmpi", "hevc_nvmpi"])
def test_nvmpi_gets_a_packet_pool_that_cannot_overflow(vcodec):
    enc = PlannedBagVideoEncoder(fps=30, vcodec=vcodec)
    assert enc._codec_options["packet_pool_size"] == "32"


def test_caller_packet_pool_size_wins():
    enc = PlannedBagVideoEncoder(
        fps=30, vcodec="h264_nvmpi", codec_options={"packet_pool_size": "24"}
    )
    assert enc._codec_options["packet_pool_size"] == "24"


@pytest.mark.parametrize("vcodec", ["h264", "libx264", "libsvtav1", "h264_nvenc"])
def test_other_encoders_get_no_nvmpi_option(vcodec):
    enc = PlannedBagVideoEncoder(fps=30, vcodec=vcodec, codec_options={"g": "2"})
    assert enc._codec_options == {"g": "2", "bf": "0"}
