"""Short public examples. The desktop uses these labels without querying YouTube."""

SAMPLE_VIDEOS = {
    "HVgFPheIoqo": "Video CV · 40 s",
    "H8VdMxTxgKA": "Introduction with slides · 1 min 20 s",
    "WidFT0_dAbg": "Speaker with glasses · 1 min 28 s",
    "wykdoHz4Nfs": "No-blinking challenge · 1 min 30 s",
    "naIkpQ_cIt0": "Two-person interview · 1 min 45 s",
    "qHDe6likyEY": "On-screen blink counter · 2 min 1 s",
}


def youtube_label(video_id: str) -> str:
    return SAMPLE_VIDEOS.get(video_id, f"YouTube · {video_id}")
