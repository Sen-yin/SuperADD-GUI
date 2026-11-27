# tools/

Developer utilities. Nothing here is imported by the application — these are
scripts you run by hand.

## Structure & diagnostics

| Script | Purpose |
|--------|---------|
| `inspect_structure.py` | Print the module tree with per-file line counts. |
| `check_dll_deps.py` | Audit the native DLL imports of torch / PyQt5 (the Windows DLL clash). |

## UI

| Script | Purpose |
|--------|---------|
| `render_icon_sheet.py` | Render every inline SVG icon into one contact sheet PNG. |
| `capture_gui.py` | Screenshot all five tabs of the real `MainWindow`. |

## Data & evaluation

| Script | Purpose |
|--------|---------|
| `contact_sheet.py` | Build a contact sheet from a folder of images. |
| `mark_anomalies.py` | Draw bounding boxes / contours around detected anomalies. |
| `viz_score_distribution.py` | Plot the normal-vs-abnormal score distribution. |
| `gui_smoke_test.py` | End-to-end smoke test of the GUI engine layer. |
| `verify_submission.py` | Verify the CLI submission packaging path. |
| `push_fork.py` | Create this fork's GitHub repository and push it (needs a `GITHUB_TOKEN`). |

## Dataset & weights

| Script | Purpose |
|--------|---------|
| `make_placeholder_categories.py` | Generate synthetic MVTec-AD-2-shaped categories for pipeline testing. |
| `convert_dinov3_weights.py` | Convert a HuggingFace safetensors DINOv3 checkpoint into the native `.pth` format. |
| `download_backbone_weights.py` | Fetch the DINOv3 weights for the backbones the app offers (and report what is missing). |

Run them from the repository root:

```powershell
.\.venv\Scripts\python.exe tools\inspect_structure.py
.\.venv\Scripts\python.exe tools\render_icon_sheet.py
.\.venv\Scripts\python.exe tools\download_backbone_weights.py --download
```

> `download_backbone_weights.py` reports which backbones are missing a weight
> file, and downloads only those. The GUI does the same thing by itself when
> training starts, so this script is only needed to fetch the weights ahead
> of time.
>
> The download tries three sources in order:
>
> 1. **Meta's direct link** — already in the native layout, so no conversion.
>    Answers `403` behind many proxies and from mainland China.
> 2. **ModelScope (魔搭)** — mirrors the `facebook/dinov3-*` repositories and is
>    reachable from mainland China. The checkpoint ships in the
>    `transformers` layout, so it is converted on the way in.
> 3. **Hugging Face** — the same repositories, but license-gated: accept
>    Meta's DINOv3 license once at `https://huggingface.co/facebook/<repo>`.
>
> The shared implementation lives in `src/core/weight_download.py`, so the
> command line and the GUI can never drift apart.

> The weight converter needs `safetensors`; the DLL auditor needs `pefile`:
> `uv pip install safetensors pefile`.

## Working with the upstream

This repository is a fork of `LukasRoom/SuperADD`. The two remotes are:

| Remote | Points at | Purpose |
|--------|-----------|---------|
| `origin` | this fork | Where your work is pushed |
| `upstream` | `LukasRoom/SuperADD` | The original project |

To pull in the upstream's changes:

```powershell
git fetch upstream
git merge upstream/main
```

To create the fork's own GitHub repository (once) and push it:

```powershell
$env:GITHUB_TOKEN = 'ghp_...'   # a token with the 'repo' scope
.\.venv\Scripts\python.exe tools\push_fork.py
```
