# Quantization-Aware Training & Deployment Export

This document describes experimental quantization and export tooling. Successful quantization or firmware compilation does not establish clinical safety or model accuracy. This project is not for patient-care use.

---

## 1. Configured QAT validation guardrail (internal name: SP-QAT)

Quantization can change model performance. The current executable policy and the historical “2.0%” documentation claim do not match. The configuration currently sets `max_sensitivity_drop_pct` to 5.0, and the implementation allows a larger tolerance for the `Normal` class. These are validation-set software guardrails, not clinical bounds or evidence of acceptable performance. Verify the policy, its units, and every class-specific exception before reporting a limit.

```mermaid
flowchart LR
    A[FP32 Baseline<br>Trained Checkpoint] --> B[Insert Brevitas<br>INT8 Quantizers]
    B --> C[QAT Fine-Tuning<br>Focal Loss + Low LR]
    C --> D{Configured validation guardrail met?}
    D -- No --> E[Increase Loss Penalty<br>& Retrain]
    E --> C
    D -- Yes --> F[Export Weights<br>weights.h C++ Header]
```

- **Quantization Backend**: [Brevitas](https://github.com/Xilinx/brevitas) (PyTorch library for uniform integer quantization).
- **Bitwidth**: Signed INT8 ($\text{int8} \in [-128, 127]$) for weights and activations.
- **Performance claim**: No clinical or held-out-test sensitivity-drop guarantee is made by this training guardrail.

---

## 2. Microcontroller Export Formats

Running the export script converts PyTorch weights and scale factors into deployment-ready artifacts:

```bash
python software/scripts/run_qat.py \
  --config software/config/config.yaml \
  --baseline software/outputs/checkpoints/best_model.pth
```

### 1. C++ Header (`weights.h`) for Microcontrollers
Exports flattened `static const int8_t` weight arrays, layer floating-point scales, bias arrays, BatchNorm statistics ($\gamma, \beta, \mu, \sigma^2$), and Squeeze-and-Excitation FC weights for direct inclusion in the firmware:
```cpp
// Auto-generated weights.h
#ifndef WEIGHTS_H
#define WEIGHTS_H
#include <stdint.h>

static const float layer_branches_0_conv1_scale = 3.1894e-03f;
static const int8_t layer_branches_0_conv1_weights[192] = { ... };
static const float layer_branches_0_bn1_gamma[32] = { ... };
...
#endif
```

### 2. Golden Vector Export (`golden_vectors.h`)
To generate reference inputs and outputs for comparison with the host C++ inference implementation:
```bash
python software/scripts/export_golden_vectors.py \
  --config software/config/config.yaml \
  --checkpoint software/outputs/checkpoints/best_model.pth \
  --output firmware/tests/golden_vectors/golden_vectors.h
```
The current host C++ harness (`firmware/tests/test_inference_golden.cpp`) uses a permissive pass condition: either the predicted class matches or the maximum logit error is below 0.25. It does not establish bit-exact agreement or classification accuracy, and the prebuilt binary may not reflect current sources. Tighten this check and rebuild before treating its output as firmware validation.
