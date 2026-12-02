import contextlib
import threading

import napari
from daio.video import AudioReader, VideoReader
from magicgui import magicgui
from napari.layers import Image
from qtpy import QtCore

try:
    import sounddevice as sd
except Exception as e:  # noqa: BLE001 (PortAudio missing (OSError), or no audio system (PortAudioError))
    sd, _sound_error = None, e  # (the widget still loads, and says so when asked to play)

GLOBAL_STATE = {"audio_stream": None, "playing": False}
_maxjitter = 10  # frames the viewer may be off from the audio before playback jumps to the viewer's frame
_blocksize = 1024  # audio samples per sound card callback


class CoalescedStepSetter(QtCore.QObject):
    """Moves the viewer along with the audio. The audio callback runs in a sound card thread, so its requests are
    carried out on the Qt main loop; frame requests made before that collapse to the latest one."""

    _finished = QtCore.Signal(bool)  # (queued to the main thread when emitted from the audio thread)

    def __init__(self, viewer, axis: int):
        super().__init__()
        self._viewer = viewer
        self._axis = axis
        self._lock = threading.Lock()
        self._latest = None
        self._scheduled = False
        self._finished.connect(self._on_finished)

    def request(self, step: int) -> None:
        with self._lock:
            self._latest = int(step)
            if self._scheduled:
                return
            self._scheduled = True
        QtCore.QTimer.singleShot(0, self._apply_latest)

    def finish(self, rewind: bool) -> None:
        """Playback reached the end: reset the widget (and go to the first frame if rewind)."""
        self._finished.emit(rewind)

    @QtCore.Slot()
    def _apply_latest(self) -> None:
        with self._lock:
            step = self._latest
            self._scheduled = False
        if step is not None:
            self._viewer.dims.set_current_step(self._axis, step)

    @QtCore.Slot(bool)
    def _on_finished(self, rewind: bool) -> None:
        with self._lock:
            self._latest = None  # (drop a frame request still pending)
        _set_playing(False, self._viewer)
        if rewind:
            self._viewer.dims.set_current_step(self._axis, 0)


def _set_playing(playing: bool, viewer):
    """Update the global state and the UI while playing: a pause button, disabled settings, and napari's own play
    buttons disabled (so that napari's animation does not fight the audio; the slider still works)."""
    GLOBAL_STATE["playing"] = playing
    w = _av_widget_function
    w.call_button.set_icon("pause" if playing else "play")
    w.call_button.text = " Pause" if playing else " Play with audio"
    for control in (w.image, w.volume_dB, w.rewind, w.playback_speed):
        control.enabled = not playing
    with contextlib.suppress(Exception):  # private napari API: may change
        for slider in viewer.window._qt_viewer.dims.slider_widgets:
            slider.play_button.setEnabled(not playing)


@magicgui(
    image={"label": "video layer"},
    call_button=" Play with audio",
    volume_dB={"widget_type": "FloatSlider", "min": -20, "max": 60},
)
def _av_widget_function(
    image: Image, viewer: napari.Viewer, playback_speed: float = 1.0, volume_dB: float = 20.0, rewind: bool = True
):
    with contextlib.suppress(Exception):  # stop napari's own playback (private napari API: may change)
        viewer.window._qt_viewer.dims.stop()

    if GLOBAL_STATE["playing"]:
        GLOBAL_STATE["audio_stream"].stop()
        _set_playing(False, viewer)
        return

    video = image.data
    if not isinstance(video, VideoReader):
        napari.utils.notifications.show_error("The selected layer is not a video layer opened with this plugin.")
        return
    if not image.visible:
        napari.utils.notifications.show_error("The selected video layer is not visible.")
        return
    if sd is None:
        napari.utils.notifications.show_error(f"No sound device detected ({_sound_error}).")
        return
    try:
        audio = AudioReader(video.filename)
    except ValueError as e:
        napari.utils.notifications.show_error(f"Cannot play audio: {e}.")
        return

    gain = 10 ** (volume_dB / 20)
    setter = CoalescedStepSetter(viewer, axis=0)
    pos = audio.sample_index(video.frame_time(viewer.dims.current_step[0]))  # next sample to play
    last_frame = -1

    def callback(outdata, frames, time, status):
        nonlocal pos, last_frame
        if status:
            print(status)
        frame = video.frame_index(audio.sample_time(pos), rounding="floor")
        current = viewer.dims.current_step[0]
        if abs(current - frame) > _maxjitter:  # the user moved the slider: continue from there
            pos = audio.sample_index(video.frame_time(current))
            frame = current
        if frame != last_frame:
            setter.request(frame)
            last_frame = frame
        chunk = audio.read(pos, pos + frames)[:2]  # (mono plays on both channels; more than 2: the first two)
        pos += chunk.shape[1]
        outdata[: chunk.shape[1]] = chunk.T * gain
        outdata[chunk.shape[1] :] = 0
        if pos >= audio.nsamples:
            setter.finish(rewind)
            raise sd.CallbackStop

    try:
        audio_stream = sd.OutputStream(
            channels=2,
            callback=callback,
            blocksize=_blocksize,
            samplerate=int(audio.sample_rate * playback_speed),
            finished_callback=audio.close,
        )
        audio_stream.start()
    except sd.PortAudioError as e:  # e.g. no output device
        audio.close()
        napari.utils.notifications.show_error(f"No sound device detected ({e}).")
        return
    GLOBAL_STATE["audio_stream"] = audio_stream
    _set_playing(True, viewer)


def get_widget():
    _av_widget_function.call_button.set_icon("play")
    return _av_widget_function
