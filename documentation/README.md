# Project Documentation Index

Welcome to the comprehensive technical documentation for the **Embedded ECG Arrhythmia Classifier & Accelerator**.

This documentation is structured into modular sections covering system architecture, clinical methodology, software engineering, hardware deployment, and academic references.

> **Validation status:** This is a research prototype, not a medical device or a tool for diagnosis, treatment, triage, or patient-care decisions. A project label map, patient split, test metric, or noise stress test does not by itself establish AAMI EC57 conformance, clinical validity, or performance on unseen patients and conditions. See the clinical and dataset documentation for validation requirements.

---

## 📚 Documentation Structure

### 1. [Architecture Overview](architecture/system_overview.md)
- [System Overview & Pipeline](architecture/system_overview.md) — High-level dataflow from ECG acquisition to edge inference.
- [Multi-Scale 1D-CNN Model Architecture](architecture/model_design.md) — Multi-branch convolution, Squeeze-and-Excitation (SE) channel attention, and dual-pooling.

### 2. [Clinical & Dataset Methodology](clinical/aami_ec57_mapping.md)
- [Project Label Mapping & AAMI EC57 Review](clinical/aami_ec57_mapping.md) — Project labels, mapping limitations, and leakage-prevention requirements.
- [MIT-BIH Database & Preprocessing](clinical/mitbih_dataset.md) — Ingestion, R-peak detection (XQRS), windowing, and patient-level splitting.

### 3. [Software & Training Pipeline](software/training_pipeline.md)
- [Training, Loss & Optimization](software/training_pipeline.md) — Focal Loss, Morphology-Weighted BCE, Cosine Annealing, and per-class threshold sweeps.
- [Quantization-Aware Training (QAT) & Weight Export](software/quantization_and_export.md) — Experimental INT8 QAT via Brevitas, `weights.h` C++ array generation, and FPGA `.mem` files.

### 4. [Hardware & Embedded Deployment](hardware/embedded_deployment.md)
- [Embedded Target (Arduino Giga R1 / STM32H7)](hardware/embedded_deployment.md) — Sampling design and hardware memory/timing requirements to measure.

### 5. [References & Further Reading](resources/references.md)
- [Academic Papers & External Resources](resources/references.md) — Links to research publications, standard definitions, dataset repositories, and tool documentation.
