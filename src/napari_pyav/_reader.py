"""
napari reader contribution: opens videos lazily, with frame-accurate random access, using daio's VideoReader.

See https://napari.org/stable/plugins/guides.html?#readers
"""

from daio.video import VideoReader


def napari_get_reader(path):
    """Return reader_function if all paths are videos this plugin opens, else None.

    Parameters
    ----------
    path : str or list of str
        Path to file, or list of paths.
    """
    paths = [path] if isinstance(path, str) else path
    if all(str(p).endswith(".mp4") for p in paths):
        return reader_function
    return None


def reader_function(path):
    """Return one image layer per video: (VideoReader, {}, 'image') LayerData tuples.

    VideoReader acts as a lazy array of shape (frames, height, width, 3), decoding frames only when napari shows them.
    """
    paths = [path] if isinstance(path, str) else path
    return [(VideoReader(str(p), format="rgb24"), {}, "image") for p in paths]
