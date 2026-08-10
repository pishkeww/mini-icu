# mini-icu

Contactless vitals and fall monitoring from a single cam, built as a research prototype toward cheap, single-camera home monitoring for post-stroke and Parkinson's patients.

**This is a research prototype, not a medical device.** Heart rate and respiration estimates have not been validated against a clinical reference (pulse oximeter, manual breath count). Do not use this as a sole basis for a real care decision.

## What it does

- **Heart rate** via remote photoplethysmography (rPPG) from the face
- **Respiration rate** via optical flow on the chest/shoulder region
- **Fall detection** via pose landmarks (posture, velocity, body area)
- **Fusion/alerting** combining all three into a single monitored state, with debounce and hysteresis to avoid alert flicker

## Architecture

```
camera -> video_thread -> processing_thread -> {heartrate, respiration, fall}
                                             -> signalquality -> fusion -> UI
```

Each signal is a self-contained module (`heartrate.py`, `respiration.py`, `fall.py`). `processing_thread.py` orchestrates them per frame. `fusion.py` is the single source of truth for the overall alert state. `main.py` is the PyQt5 UI.

## Algorithms used

- **CHROM** (De Haan & Jeanne) for rPPG heart rate — combines RGB channels to cancel lighting-driven intensity variation
- **Butterworth bandpass filtering** to isolate the physiological frequency band before spectral analysis
- **Welch's method** for power spectral density estimation
- **Farneback dense optical flow** for chest-motion extraction
- **Mediapipe pose and face-mesh models** for person/face landmark detection
- Adaptive, self-calibrating motion rejection (rolling-median threshold with a hard ceiling)
- A physiological plausibility gate with persistence — implausible or unstable candidate values are held back until they repeat consistently, instead of a raw smoothed average
- Hysteresis-based state machine for alerting (separate enter/exit thresholds, debounce window) to avoid flicker at a boundary

## Setup

```
pip install -r requirements.txt
python main.py
```

Camera source, thresholds, and physiological ranges are in `config.py`.

## Next Updates 

- Heart-rate estimation optimisation, particularly under facial motion and variable image quality
- Quantitative validation against clinical reference measurements
- Multi-region ROI consensus for heart-rate and respiration estimation
- Blink-based patient call button
- Tremor and freezing-of-gait detection for Parkinson's
- Immobility / "long lie" timeout alerting
- Robustness evaluation across camera positions, lighting conditions, and patient distances
