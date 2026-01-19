# 2D CA-CFAR Radar Detector

A Python implementation of a Two-Dimensional Cell-Averaging Constant False Alarm Rate (CA-CFAR) detector for radar target detection.

## Overview

CA-CFAR is an adaptive thresholding algorithm used in radar systems to maintain a constant false alarm rate regardless of background noise levels. This implementation operates on Range-Doppler maps.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Project Structure

```
Radar EL/
├── main.py              # Main simulation script
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── src/
    ├── __init__.py
    ├── radar_signal.py    # Radar signal generation
    ├── cfar_detector.py   # 2D CA-CFAR implementation
    ├── visualization.py   # Plotting utilities
    └── utils.py           # Helper functions
```

## Features

- **Radar Signal Generation**: Synthetic Range-Doppler maps with configurable targets and noise
- **2D CA-CFAR Detection**: Cell-averaging CFAR with adaptive thresholding
- **Multiple CFAR Variants**: CA-CFAR, GO-CFAR, SO-CFAR
- **Comprehensive Visualization**: 2D/3D plots, detection overlays, statistics

## Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `guard_cells` | Guard band size (range, doppler) | (3, 3) |
| `training_cells` | Training window size | (5, 5) |
| `pfa` | Probability of false alarm | 1e-4 |

## License

MIT License
