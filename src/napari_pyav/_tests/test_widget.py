import threading

import numpy as np
import pytest

from napari_pyav import napari_get_reader

from .test_reader import _make_video

try:
    import sounddevice as sd
except Exception:  # noqa: BLE001 (PortAudio library missing (OSError), or no audio system (PortAudioError), e.g. on CI)
    sd = None


class FakeOutputStream:
    """Stands in for the sound card: keeps the callback, so that the test can request audio blocks."""

    def __init__(self, channels, callback, blocksize, samplerate, finished_callback):
        self.channels, self.callback, self.blocksize = channels, callback, blocksize
        self.finished_callback = finished_callback
        FakeOutputStream.last = self

    def start(self):
        pass

    def stop(self):
        self.finished_callback()

    def block(self):
        """Run the callback once, in another thread (as PortAudio does); returns the samples played, or None when
        playback stopped."""
        out = np.full((self.blocksize, self.channels), np.nan, np.float32)
        stopped = []

        def run():
            try:
                self.callback(out, self.blocksize, None, None)
            except sd.CallbackStop:
                self.finished_callback()
                stopped.append(True)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        return None if stopped else out


@pytest.mark.skipif(sd is None, reason="sounddevice cannot start PortAudio")
def test_widget_plays_in_sync(make_napari_viewer, tmp_path, monkeypatch, qtbot):
    from napari_pyav import _widget

    monkeypatch.setattr(_widget.sd, "OutputStream", FakeOutputStream)
    monkeypatch.setattr(_widget, "_blocksize", 48000 // 25)  # (one audio block per video frame)
    video_path = str(tmp_path / "av.mp4")
    _make_video(video_path, n=50, audio_rate=48000)
    viewer = make_napari_viewer()
    layer = viewer.add_image(napari_get_reader(video_path)(video_path)[0][0])
    viewer.dims.set_current_step(0, 0)  # (napari opens at the middle frame; playback starts at the current frame)
    widget = _widget.get_widget()

    widget(image=layer, viewer=viewer, rewind=True)
    assert _widget.GLOBAL_STATE["playing"] and not widget.volume_dB.enabled and widget.call_button.enabled
    napari_play = viewer.window._qt_viewer.dims.slider_widgets[0].play_button
    assert not napari_play.isEnabled()  # napari's own playback is off while the widget plays
    stream = FakeOutputStream.last
    for i in range(10):
        assert not np.isnan(stream.block()).any()
        qtbot.waitUntil(lambda i=i: viewer.dims.current_step[0] == i, timeout=500)  # the viewer follows the audio

    viewer.dims.set_current_step(0, 40)  # jump ahead: audio follows the viewer
    stream.block()
    qtbot.wait(10)
    assert viewer.dims.current_step[0] == 40
    while stream.block() is not None:
        pass
    qtbot.waitUntil(lambda: not _widget.GLOBAL_STATE["playing"])
    assert widget.volume_dB.enabled and napari_play.isEnabled()
    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 0)  # rewound at the end
