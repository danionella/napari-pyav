# napari-pyav

![Python Version](https://img.shields.io/badge/python-3.10+-blue)
[![License MIT](https://img.shields.io/pypi/l/napari-pyav.svg?color=green)](https://github.com/danionella/napari-pyav/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/napari-pyav.svg?color=green)](https://pypi.org/project/napari-pyav)
[![Conda Version](https://img.shields.io/conda/v/danionella/napari_pyav)](https://anaconda.org/danionella/napari_pyav)
[![tests](https://github.com/danionella/napari-pyav/actions/workflows/test_and_deploy.yml/badge.svg)](https://github.com/danionella/napari-pyav/actions/workflows/test_and_deploy.yml)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/napari-pyav)](https://napari-hub.org/plugins/napari-pyav)

A [napari] plugin for fast video reading, frame-accurate seeking and a widget to play videos with sound. Based on [daio](https://github.com/danionella/daio) (video and audio reading with [PyAV](https://github.com/PyAV-Org/PyAV)) and [sounddevice](https://github.com/spatialaudio/python-sounddevice).

<img width="321" height="191" alt="image" src="https://github.com/user-attachments/assets/426f5977-e0ba-4ae5-a2cc-599c017e44a6" />


----------------------------------

This [napari] plugin was generated with [Cookiecutter] using [@napari]'s [cookiecutter-napari-plugin] template.

## Installation

Requires Python 3.10 or newer. You can install `napari-pyav` via [pip]:

    pip install napari-pyav


Or via [conda](https://github.com/conda-forge/miniforge?tab=readme-ov-file#miniforge): 

    conda install danionella::napari_pyav


To install latest development version :

    pip install git+https://github.com/danionella/napari-pyav.git


## Usage

Open a video (`.mp4`) via File > Open, or drag and drop it onto the napari window. napari's built-in reader also opens
`.mp4` files (by loading the whole video into memory), so napari may ask which reader to use: choose **AV plugin** (and
tick "Remember this choice" to skip the question next time). Frames are then decoded only when shown.

To play a video with its sound, open the widget via Plugins > AV player, select the video layer and press
**Play with audio**. While playing, the viewer follows the audio, and dragging the frame slider moves playback.

## Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

## License

Distributed under the terms of the [MIT] license,
"napari-pyav" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[napari]: https://github.com/napari/napari
[Cookiecutter]: https://github.com/audreyr/cookiecutter
[@napari]: https://github.com/napari
[MIT]: http://opensource.org/licenses/MIT
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
[GNU GPL v3.0]: http://www.gnu.org/licenses/gpl-3.0.txt
[GNU LGPL v3.0]: http://www.gnu.org/licenses/lgpl-3.0.txt
[Apache Software License 2.0]: http://www.apache.org/licenses/LICENSE-2.0
[Mozilla Public License 2.0]: https://www.mozilla.org/media/MPL/2.0/index.txt
[cookiecutter-napari-plugin]: https://github.com/napari/cookiecutter-napari-plugin

[file an issue]: https://github.com/danionella/napari-pyav/issues

[napari]: https://github.com/napari/napari
[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[PyPI]: https://pypi.org/
