import numpy as np
from daio.video import VideoWriter

from napari_pyav import napari_get_reader


def _make_video(path, n=20, shape=(64, 96), audio_rate=None):
    """Write a short H.264 test video (25 fps); frame i has mean grey level about 10 * i (modulo 250).
    With audio_rate: a silent mono
    audio track as long as the video."""
    with VideoWriter(path, fps=25, audio_rate=audio_rate) as writer:
        for i in range(n):
            writer.write(np.full((*shape, 3), 10 * i % 250, np.uint8))
        if audio_rate:
            writer.write_audio(np.zeros(n * audio_rate // 25, np.float32))


# tmp_path is a pytest fixture
def test_reader(tmp_path):
    video_path = str(tmp_path / "test.mp4")
    _make_video(video_path)
    reader = napari_get_reader([video_path])([video_path])[0][0]
    assert reader.shape == (20, 64, 96, 3)
    assert reader.size == 20 * 64 * 96 * 3
    frames = list(reader)
    assert len(frames) == 20 and all(isinstance(f, np.ndarray) for f in frames)
    assert abs(reader[5].mean() - 50) < 5  # random access returns the right frame
    assert abs(reader[(5,)].mean() - 50) < 5  # (as napari indexes it)


def test_get_reader_pass():
    reader = napari_get_reader("fake.file")
    assert reader is None
