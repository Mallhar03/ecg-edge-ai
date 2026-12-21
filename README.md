# Embedded Multi-Scale ECG Arrhythmia Classifier & Accelerator

> **Experimental ECG classification and embedded-deployment pipeline using a multi-scale 1D-CNN trained on the MIT-BIH Arrhythmia Database.**

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Quantization](https://img.shields.io/badge/Brevitas-INT8%20QAT-green.svg)](https://github.com/Xilinx/brevitas)
[![Target](https://img.shields.io/badge/Target-Arduino%20Giga%20R1%20%2F%20STM32H7-00979D.svg)](https://docs.arduino.cc/hardware/giga-r1-wifi/)

---

## 📌 Overview

This repository is an experimental framework for ECG classification and edge deployment. It includes signal ingestion, a project-defined five-output classifier, training with Focal Loss and Squeeze-and-Excitation (SE) attention, quantization-aware training, and C++ `weights.h` export. Standards conformance and clinical performance require independent validation; they are not implied by the implementation.

> **Research prototype only — not for diagnosis, treatment, triage, or other patient-care decisions.** The model has not been established as safe or clinically effective. “200% accuracy” is not a meaningful performance target; results must be measured on prespecified, independently annotated test data. Software tests and synthetic/noise stress checks are not clinical validation.

```mermaid
flowchart LR
    A[Dual-Lead ECG<br>MLII + V1 @ 360 Hz] --> B[Preprocessor & RR Extractor<br>256-sample window + RR ratios]
    B --> C[Multi-Scale 1D-CNN<br>k=3, 5, 7 + SE + RR Fusion]
    C --> D[Experimental INT8 Brevitas QAT]
    D --> E[C++ weights.h Export<br>hardware evaluation required]
    E --> F[Target inference pipeline<br>timing unverified]
```

### Key Highlights
- **Project Label Schema**: Five output categories are implemented; their mapping is project-specific and is not verified as the AAMI EC57 taxonomy.
- **Evaluation Target**: Patient-disjoint and external-dataset testing are goals. Verify exact record identities, labels, preprocessing, threshold provenance, and test-set independence for every reported result.
- **Dual-Lead & Timing Fusion**: The model is designed to combine two-lead morphology with pre-RR and post-RR features; classification performance is not established by this architecture description.
- **Deployment Target**: Arduino Giga R1 / STM32H7 is a development target. Model size, latency, memory use, and hardware performance require reproducible measurements on the target device.
- **Golden-Vector Harness (Experimental)**: A host C++ harness runs selected vectors, but its current pass rule accepts either a matching predicted class or a maximum logit error below 0.25. A reported pass count does not establish bit-exact agreement or classification accuracy.
- **External Data Limitation**: The supplied INCART, NSTDB, and VFDB CSVs contain ECG signal columns but no aligned ground-truth labels. They cannot establish classification accuracy; the current evaluation CLI evaluates the configured MIT-BIH split only.

---

## 📂 Repository Structure

```
├── documentation/              # Technical specifications, clinical mapping, and docs
│   ├── architecture/           # System and model design documents
│   ├── clinical/               # AAMI EC57 mapping and dataset guides
│   ├── software/               # Training and quantization pipelines
│   ├── hardware/               # Embedded deployment (Arduino Giga R1 / STM32H7)
│   └── resources/              # External references and bibliography
├── firmware/                   # Active MCU deployment (Arduino Giga R1 / STM32H7)
│   ├── firmware/               # firmware.ino, ADC sampler, and INT8 inference engine
│   └── tests/                  # Golden vector host C++ verification harness
└── software/                   # Core Python ML pipeline
    ├── config/                 # YAML configuration (hyperparameters, splits, mappings)
    ├── data/                   # Raw and processed MIT-BIH dataset directory
    ├── outputs/                # Model checkpoints, evaluation metrics, and export files
    ├── scripts/                # CLI entrypoints (download, train, evaluate, run_qat)
    ├── src/                    # Core Python modules (data, models, training, quantization)
    ├── tests/                  # Pytest test suite
    └── requirements.txt        # Python dependencies
```

---

## 🚀 Quick Start

### 1. Environment Setup

Clone the repository and install dependencies using `uv` (recommended) or `pip`:

```bash
# Using uv (fastest)
uv pip install -r software/requirements.txt

# Or using standard venv + pip
python3 -m venv .venv
source .venv/bin/activate
pip install -r software/requirements.txt
```

### 2. Download Dataset

Fetch the MIT-BIH Arrhythmia Database from PhysioNet:

```bash
python3 software/scripts/download_dataset.py --config software/config/config.yaml
```

### 3. Train Baseline Model (Phase 1)

Train the FP32 Multi-Scale 1D-CNN using the configured record lists. Verify the saved split/cache provenance before interpreting results:

```bash
python3 software/scripts/train.py --config software/config/config.yaml
```

### 4. Evaluate the Configured Test Records

Evaluate the configured test records. The output is not an external-dataset or clinical validation result:

```bash
python3 software/scripts/evaluate.py \
  --config software/config/config.yaml \
  --checkpoint software/outputs/checkpoints/best_model.pth
```

### 5. Quantization-Aware Training & Export (Phase 2)

Run experimental INT8 QAT and export C++ header (`weights.h`) for the microcontroller:

```bash
python3 software/scripts/run_qat.py \
  --config software/config/config.yaml \
  --baseline software/outputs/checkpoints/best_model.pth
```

### 6. Run Automated Tests & Golden Vector Verification

Execute the Python test suite:

```bash
PYTHONPATH=software pytest software/tests -v
```

Build and run the C++ golden vector verification test harness:

```bash
g++ -O3 -I firmware/firmware -I firmware/tests \
  firmware/tests/test_inference_golden.cpp firmware/firmware/inference.cpp \
  -o firmware/tests/test_golden_runner

./firmware/tests/test_golden_runner
```

---

## 📖 In-Depth Documentation

For detailed technical explanations, consult the [`documentation/`](documentation/) directory:

- [System Architecture & Dataflow](documentation/architecture/system_overview.md)
- [Multi-Scale 1D-CNN Model Topology](documentation/architecture/model_design.md)
- [AAMI EC57 Clinical Beat Taxonomy](documentation/clinical/aami_ec57_mapping.md)
- [MIT-BIH Preprocessing & Windowing](documentation/clinical/mitbih_dataset.md)
- [Loss Functions & Training Pipeline](documentation/software/training_pipeline.md)
- [INT8 Quantization & Export Pipeline](documentation/software/quantization_and_export.md)
- [MCU Hardware & ADC Sampling](documentation/hardware/embedded_deployment.md)
- [External Academic References](documentation/resources/references.md)

---

## 📄 License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
