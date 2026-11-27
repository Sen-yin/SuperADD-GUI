# SuperADD

[![arXiv](https://img.shields.io/badge/arXiv-2605.14808-b31b1b.svg)](https://arxiv.org/abs/2605.14808)

> **This is a fork of [LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD).**
>
> The original SuperADD is the authors' submission to the VAND 4.0
> Challenge; the publication is at
> [arXiv:2605.14808](https://arxiv.org/abs/2605.14808). All credit for the
> algorithm goes to the original authors.
>
> This fork adds a **PyQt5 desktop application** — a project-based workflow
> for training, inspecting detections and reading training reports without
> the command line. The CLI pipeline in `tracks/industrial/` is unchanged.
>
> The original work is licensed under **CC BY-NC 4.0** (see [`LICENSE`](LICENSE)
> and [`NOTICE`](NOTICE)), and this fork keeps that license: attribution to the
> original authors and non-commercial use only. The DINOv3 weights are
> covered by Meta's own separate license.

SuperADD is a class-agnostic anomaly detection model and trained using only anomaly-free images.
It is based on [SuperAD](https://github.com/Summerdayhurricane/SuperAD/tree/main) by Zhang et al.

Built with DINOv3.

## Graphical interface

A PyQt5 desktop application is included for training and inspecting defects
without using the command line.

```bat
run.bat
```

It provides a project-based workflow: pick a dataset folder, train a memory
bank with live progress and a stop button, browse the dataset, inspect
detections with heatmaps and bounding boxes, tune the detection threshold
interactively (re-thresholding is instant — the raw anomaly maps are cached),
and export results.

See [`GUI_GUIDE.md`](GUI_GUIDE.md) for the full walkthrough.

> On Windows, `torch` must be imported before `PyQt5` or the GUI fails with
> `WinError 1114`. `main.py` and `src/_bootstrap.py` handle this ordering —
> do not change it.

## Project layout

The GUI code follows the same four-layer, one-way architecture as the
sibling `autolabel-dock` project:

```
SuperADD/
├── main.py               Entry point (torch before PyQt5 — see above)
├── conftest.py           Pytest bootstrap (same import-order guarantee)
├── GUI_GUIDE.md          The GUI walkthrough
├── src/
│   ├── _bootstrap.py     torch-before-Qt guard
│   ├── app.py            MainWindow — the composition root
│   ├── core/             Domain layer, strictly Qt-free
│   │   ├── config.py       Global settings (~/.superadd/config.json)
│   │   ├── dataset.py      Dataset discovery & loading
│   │   ├── backbones.py    The DINOv3 backbone catalogue
│   │   ├── model_naming.py Model display names & run ids
│   │   ├── model_registry.py  Trained-model registry
│   │   ├── project.py      Project management
│   │   ├── results.py      Test-result persistence
│   │   ├── train_charts.py Training-chart data (Qt-free)
│   │   ├── train_report.py Metric history & report read/write
│   │   ├── types.py        Domain dataclasses
│   │   └── weight_download.py  Backbone weight download (multi-source)
│   ├── engine/           ML runtime, strictly Qt-free
│   │   ├── trainer.py      Training with progress + cancellation
│   │   ├── predictor.py    Inference, region extraction, overlay
│   │   └── evaluation.py   AUROC / TPR / FPR / segmentation F1
│   ├── controllers/      Orchestration — owns worker lifecycles
│   │   ├── project.py
│   │   ├── train.py
│   │   └── test.py
│   ├── ui/               Pure views
│   │   ├── theme.py       Dark industrial theme (QSS)
│   │   ├── icons.py       Inline SVG icons (zero asset files)
│   │   ├── canvas.py      Anomaly visualisation canvas
│   │   ├── charts.py      pyqtgraph chart grid (scrollable)
│   │   └── views/         The major screens
│   │       ├── welcome.py
│   │       ├── dataset.py
│   │       ├── new_project.py
│   │       ├── train.py
│   │       ├── testing.py
│   │       ├── models.py
│   │       └── report.py
│   └── utils/            Cross-cutting helpers
│       ├── fs.py           Filesystem & JSON helpers
│       ├── image.py        Image loading & conversion
│       ├── logging_config.py
│       └── workers.py      QThread workers
├── tests/                Mirrors src/ layer-for-layer
│   ├── core/  engine/  controllers/  ui/  utils/  integration/
├── tools/                Developer scripts (not imported by the app)
│   ├── inspect_structure.py
│   ├── check_dll_deps.py
│   ├── render_icon_sheet.py
│   └── capture_gui.py
├── tracks/industrial/    The CLI training pipeline (unchanged)
└── utils/industrial/     Shared CLI helpers (unchanged)
```

**Dependency direction is strictly one-way:**

```
ui  →  controllers  →  core  +  engine  →  utils
```

`core` and `engine` must never import PyQt5 — that keeps them testable
headlessly. `tests/integration/test_architecture.py` enforces this
mechanically, so a violation fails the test suite.

## Development

```bash
# Run the test suite (no GPU required).
uv run pytest

# Or with the venv directly.
.\.venv\Scripts\python.exe -m pytest tests -q
```

The suite covers every layer plus end-to-end workflows and the
architecture contracts. It needs neither a GPU nor the DINOv3 weights — the
engine tests substitute a stub model.

Developer utilities live in `tools/` (see `tools/README.md` for the full list):

```bash
python tools/inspect_structure.py   # module tree + line counts
python tools/render_icon_sheet.py   # render every icon to one PNG
python tools/capture_gui.py         # screenshot all five tabs
python tools/verify_submission.py   # check the CLI submission packaging
```

## Reproduce our results

### 1. Preparation
Download the DINOv3 weights from [the official meta ai site](https://ai.meta.com/resources/models-and-libraries/dinov3-downloads/).
Place the weights into the `./weights/` directory.
If weights are present elsewhere, you can adjust the `dino_weights_dir` parameter in the `config.json`.

> The GUI fetches the weights by itself when training starts, so this step is
> only needed for the command line. To fetch them ahead of time:
>
> ```powershell
> .\.venv\Scripts\python.exe tools\download_backbone_weights.py --download
> ```

Place the `mvtec_ad_2` dataset into the `./data/` directory.
If the dataset is stored elsewhere, you can adjust the `datasets_dir` parameter in the `config.json`.

### 2. Install
First, install uv (a fast Python package manager):

macOS / Linux:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):
```bash
irm https://astral.sh/uv/install.ps1 | iex
```

Then run the following to install all dependencies:
```bash
uv sync --all-packages
```

> The GUI additionally needs the dev group for the test suite:
> `uv sync --all-packages --group dev`.

### 3. Run

**Graphical interface** (the part this fork adds):
```bash
uv run python main.py
```
or, on Windows, `run.bat`.

**Command line** — train all models by running:
```bash
uv run train-industrial
```
By default, the test script generates predictions for `test_private` and `test_private_mixed` in the `./outputs/` directory.
If you want predictions for `test_public` you can add it to `test_split` in the `config.json` file.

To test models and generate anomaly maps and thresholded anomaly maps, run:
```bash
uv run test-industrial
```

To create the final submission, run:
```bash
uv run submit-industrial
```

## Configuration
The `config.json` file contains all relevant configuration parameters. Make sure to run train, test and submission after
any change.

## Pretrained Models
We provide “pretrained” models for each category for easier reproduction and to skip the training script when evaluating on `mvtec_ad_2`. In our case, a pretrained model does not contain weights and does not replace downloading the DINOv3 weights. Instead, the provided files contain a memory bank with reference embeddings stored in an .npz file, along with the corresponding model settings in a .json file for that category.

Models are available at: https://owncloud.fraunhofer.de/index.php/s/THkX7W8AhRd2RCs

Place all models in the `./models/` directory and make sure you installed DINOv3 weights. After that, you can run inference directly with:
```bash
uv run test-industrial
```

## Dependencies
For a full list of all dependencies, please refer to the `./pyproject.toml`, `./utils/pyproject.toml`,
and `./tracks/industrial/pyproject.toml` files. Additionally, the execution depends on the installed DINOv3 model weights.

## Citation
If you use SuperADD — the algorithm, the model or the CLI pipeline — please cite the original work:

```bibtex
@article{Roming_SuperADD_Training-free_Class-agnostic_2026,
  author = {Roming, Lukas and Lehnerer, Felix and Funk, Jonas V. and Michel, Andreas and Maier, Georg and Längle, Thomas and Beyerer, Jürgen},
  journal = {arXiv preprint arXiv:2605.14808},
  title = {{SuperADD: Training-free Class-agnostic Anomaly Segmentation -- CVPR 2026 VAND 4.0 Workshop Challenge Industrial Track}},
  url = {https://arxiv.org/abs/2605.14808},
  month = 5,
  year = {2026}
}
```

If you use the GUI added in this fork, please cite the original work as well
— the GUI is built on top of it and does not change the method.

## Upstream

This repository is a fork of [LukasRoom/SuperADD](https://github.com/LukasRoom/SuperADD).

- The algorithm, the model, the CLI pipeline (`tracks/industrial/`,
  `utils/industrial/`) and the pretrained models are the original authors'
  work and are **unchanged**.
- The PyQt5 application (`src/`, `tests/`, `main.py`, `GUI_GUIDE.md`) was
  added in this fork.

## Licensing
For licensing information see the `LICENSE` and `NOTICE` files.

This fork remains under the original project's **CC BY-NC 4.0** license:
attribution to the original authors, non-commercial use only. The DINOv3
model weights are covered by Meta's own separate license and are not
redistributed here.
