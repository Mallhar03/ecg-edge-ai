# System Architecture Overview

The project is an experimental pipeline for ECG classification and edge-hardware development. It is not clinically validated and must not be used for diagnosis, treatment, triage, or patient-care decisions.

```mermaid
flowchart TD
    A[Raw ECG Signal<br>MIT-BIH / ADC @ 360 Hz] --> B[R-Peak Detection<br>XQRS Algorithm]
    B --> C[Fixed Windowing<br>256 Samples / 711ms]
    C --> D[Patient-Level Split<br>Train / Val / Test]
    D --> E[Multi-Scale 1D-CNN<br>FP32 Baseline Training]
    E --> F[Experimental INT8 QAT<br>Brevitas]
    F --> G[Per-Class Threshold<br>F1 Optimization]
    G --> H[Embedded Deployment<br>C++ weights.h / STM32H747XI]
```

---

## Key Pipeline Stages

### 1. Data Ingestion & Preprocessing
- **Source**: MIT-BIH Arrhythmia Database (PhysioNet) sampled at 360 Hz.
- **R-Peak Extraction**: Detects ventricular depolarization peaks using the Pan-Tompkins / XQRS algorithm with physiological refractory period filtering (30 to 300 BPM).
- **Segmentation**: Extracts 256-sample windows centered around detected R-peaks (approx. 711 ms of ECG trace: 90 samples pre-R, 166 samples post-R).
- **Multi-Hot Labeling**: Matches peak locations against cardiologist annotations using $O(\log M)$ binary search within a 12-sample tolerance window.

### 2. Deep Learning Classifier
- **Multi-Scale Convolution**: Extracts multi-resolution temporal features using three parallel Conv1D branches (kernel sizes $k=3, 5, 7$).
- **Channel Attention**: Per-branch Squeeze-and-Excitation (SE) blocks dynamically weigh branch importance based on morphology.
- **Dual-Pooling**: Concatenates Adaptive Max-Pooling (peak amplitudes) and Adaptive Average-Pooling (wave morphology) per branch.

### 3. Quantization-Aware Training (QAT)
- **Quantization Scheme**: Uniform symmetric INT8 quantization on weights and activations using Brevitas.
- **Quantization Guardrail**: The configured QAT validation policy is not a clinical constraint and does not guarantee performance on an independent test set.

### 4. Edge Hardware Deployment
- **Target Platform**: Arduino Giga R1 WiFi (STM32H747XI dual-core ARM Cortex-M7 @ 480 MHz).
- **Firmware Pipeline**: Timer-driven sampling, circular-buffer windowing, and integer inference are implemented; sustained sampling and target latency remain to be measured.
- **Memory Footprint**: Measure the exported artifact and runtime memory use for the exact model/configuration and target firmware build; no footprint or latency claim is made here.
