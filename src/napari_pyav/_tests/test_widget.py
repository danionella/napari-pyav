import threading
import types

import napari
import numpy as np
import pytest

from napari_pyav import _widget, napari_get_reader

from .test_reader import _make_video


class FakeSounddevice(types.SimpleNamespace):
    """Stands in for the sounddevice module (no sound card or PortAudio needed)."""

    class CallbackStop(Exception):  # noqa: N818 (as in sounddevice)
        pass

    class PortAudioError(Exception):
        pass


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
            except FakeSounddevice.CallbackStop:
                self.finished_callback()
                stopped.append(True)

        thread = threading.Thread(target=run)
        thread.start()
        thread.join()
        return None if stopped else out


@pytest.fixture
def av_layer(make_napari_viewer, tmp_path):
    """A viewer showing a 2 s video with audio (25 fps, 48 kHz), at frame 0."""
    video_path = str(tmp_path / "av.mp4")
    _make_video(video_path, n=50, audio_rate=48000)
    viewer = make_napari_viewer()
    layer = viewer.add_image(napari_get_reader(video_path)(video_path)[0][0])
    viewer.dims.set_current_step(0, 0)  # (napari opens at the middle frame; playback starts at the current frame)
    return viewer, layer


@pytest.fixture
def errors(monkeypatch):
    """Error notifications shown by the widget."""
    shown = []
    monkeypatch.setattr(napari.utils.notifications, "show_error", shown.append)
    return shown


def test_widget_plays_in_sync(av_layer, monkeypatch, qtbot):
    viewer, layer = av_layer
    monkeypatch.setattr(_widget, "sd", FakeSounddevice(OutputStream=FakeOutputStream))
    monkeypatch.setattr(_widget, "_blocksize", 48000 // 25)  # (one audio block per video frame)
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


def test_widget_without_sounddevice(av_layer, monkeypatch, errors):
    """sounddevice could not be imported (PortAudio missing or no audio system): the widget says so."""
    viewer, layer = av_layer
    monkeypatch.setattr(_widget, "sd", None)
    monkeypatch.setattr(_widget, "_sound_error", OSError("PortAudio library not found"), raising=False)
    _widget.get_widget()(image=layer, viewer=viewer)
    assert errors == ["No sound device detected (PortAudio library not found)."]
    assert not _widget.GLOBAL_STATE["playing"]


def test_widget_without_output_device(av_layer, monkeypatch, errors):
    """PortAudio works, but there is no device to play on: the widget says so."""
    viewer, layer = av_layer

    def no_device(**kwargs):
        raise FakeSounddevice.PortAudioError("Error querying device -1")

    monkeypatch.setattr(_widget, "sd", FakeSounddevice(OutputStream=no_device))
    _widget.get_widget()(image=layer, viewer=viewer)
    assert errors == ["No sound device detected (Error querying device -1)."]
    assert not _widget.GLOBAL_STATE["playing"]
