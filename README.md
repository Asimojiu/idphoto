# ID Photo Tool

A command-line tool to crop a headshot to a **2:3 portrait**, remove the background using AI (rembg), and export JPEGs under 2 MB (e.g. 800×1200 and 600×900).

## Requirements
- Python 3.9+
- pip

## Install
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
python id_photo.py /path/to/input.jpg --out out/ --sizes 800x1200 600x900 --white-bg --max-mb 2
```

**Common options**
- `--sizes` one or more WIDTHxHEIGHT outputs (default: 800x1200 600x900)
- `--white-bg` remove background and set to pure white using AI (enabled by default)
- `--no-white-bg` disable background removal
- `--max-mb` maximum JPEG size in MB (default: 2)
- `--crop-mode` `auto` (face-biased), or `center` (heuristic)
- `--preview` also writes an `_preview.jpg` showing the crop box

The tool uses AI-powered background removal (rembg) for clean results. It tries a face-aware crop first (OpenCV Haar cascade). If no face is detected, it falls back to a centred crop with a slight downward bias to include shoulders.

## Example
```bash
python id_photo.py sample.jpg --out out/
```

Outputs will be written to `out/`:
- `ID_photo_800x1200.jpg`
- `ID_photo_600x900.jpg`
- optionally `ID_photo_preview.jpg` if `--preview` was used.

## Features
- **AI Background Removal**: Uses rembg for professional-quality background removal
- **Face Detection**: Automatically detects faces for optimal cropping
- **Multiple Sizes**: Generate multiple output sizes in one run
- **File Size Control**: Automatically adjusts JPEG quality to stay under size limits
- **Preview Mode**: See the crop box and face detection overlay