# CIFAR-10 & Fashion MNIST Classification Benchmark

An advanced benchmarking and comparative analysis project evaluating classical machine learning pipelines (shallow learning) against custom convolutional neural networks (CNNs) and deep transfer learning paradigms (MobileNetV2). This project systematically demonstrates the relationship between visual task complexity, model architectural capacity, and hardware-dependent runtime trade-offs.

Developed by [@AruzhanahzurA](https://github.com/AruzhanahzurA) and [@Ajkemon](https://github.com/Ajkemon).

---

## Comprehensive Experimental Benchmarks

This project evaluates and benchmarks model architectures across two foundational datasets:
* **FashionMNIST:** $28 \times 28$ grayscale images, 10 structural clothing categories (low visual variance).
* **CIFAR-10:** $32 \times 32$ RGB color images, 10 heterogeneous object classes (high texture, color, and background complexity).

###  Dataset Sourcing & Local Pipeline Variations
While both **FashionMNIST** and **CIFAR-10** can be fetched globally and loaded dynamically into memory from the `tensorflow.keras.datasets` module, this repository demonstrates multiple pipeline methods:
* The `data/` folder contains the raw, binary serialized source files for CIFAR-10.
* **`MobileNetV2_on_CIFAR.ipynb`** deliberately utilizes this local, physical file path—building a custom low-level binary stream parser to reconstruct the image arrays from scratch.
* The remaining experiment notebooks load the target data matrices seamlessly via standard automated TensorFlow API wrappers.

### Complete Empirical Performance Matrix

| Model Paradigm | Target Dataset | Data Augmentation | Test Accuracy (%) | Training Compute Time | Single-Batch Test Latency | $\Delta$ vs. Shallow Baseline | Experimental Insights & Bottlenecks |
| :--- | :--- | :---: | :---: | :--- | :--- | :---: | :--- |
| **HOG + LinearSVC** | FashionMNIST | None | 88.80% | 53.3 seconds | 0.028 seconds | *Baseline* | Handcrafted spatial histograms capture crisp silhouettes effectively. Feature extraction requires 20–24s overhead. |
| **Custom CNN** | FashionMNIST | None | 90.10% | 194.8 seconds | 0.715 seconds | +1.30 pp | Excellent parameter efficiency. Regularized with Batch Normalization and Dropout ($0.25/0.3$) for fast convergence. |
| **Custom CNN** | FashionMNIST | Applied (Mild) | 87.80% | ~200.0 seconds | 0.715 seconds | -1.00 pp | Training difficulty increases; mild regularization over-constrains the model capacity on highly uniform datasets. |
| **MobileNetV2** | FashionMNIST | None | **90.90%** | ~4,798.0 seconds | *N/A (CPU)* | **+2.10 pp** | Achieves peak performance. Extreme compute overhead due to in-graph $224 \times 224$ interpolation scaling forward pass data 64×. |
| **MobileNetV2** | FashionMNIST | Applied (Mild) | 90.10% | ~4,798.0 seconds | *N/A (CPU)* | +1.30 pp | Early stopping triggered prematurely at Phase 1 (Head training) due to translation-invariant data shifts. |
| **HOG + LinearSVC** | CIFAR-10 | None | 51.90% | 177.5 seconds | 0.040 seconds | *Baseline* | Collapses under severe color, background, and texture variance. Grayscale conversion discards critical diagnostic color spaces. |
| **Custom CNN** | CIFAR-10 | None | 65.50% | 215.6 seconds | 0.887 seconds | +13.60 pp | Significantly out-performs shallow methods, but architectural depth (2-block) presents a bottleneck for feature synthesis. |
| **Custom CNN** | CIFAR-10 | Applied (Strong) | 65.90% | ~210.0 seconds | 0.887 seconds | +14.00 pp | Marginally improves boundary tracking. Validation curves show high variance, indicating network saturation. |
| **MobileNetV2** | CIFAR-10 | None | 85.54% | ~28,624.0 s (CPU)<br>569.8 s (GPU) | *N/A* | +33.64 pp | Massive feature-representation lift (+20 pp over Custom CNN) utilizing ImageNet-pretrained generic weight weights. |
| **MobileNetV2** | CIFAR-10 | Applied (Strong) | **87.36%** | *N/A (CPU)*<br>524.4 s (GPU) | *N/A* | **+35.46 pp** | **Global Optima.** Data augmentation provides an additional +1.82 pp yield when backed by sufficient model capacity. |

---

##  Repository Directory Structure

```text
├── data/                             # Complete raw source datasets & local pipelines
│   ├── data_batch_1                  # CIFAR-10 binary training batch 1
│   ├── data_batch_2                  # CIFAR-10 binary training batch 2
│   ├── data_batch_3                  # CIFAR-10 binary training batch 3
│   ├── data_batch_4                  # CIFAR-10 binary training batch 4
│   ├── data_batch_5                  # CIFAR-10 binary training batch 5
│   ├── test_batch                    # CIFAR-10 binary evaluation batch
│   ├── batches.meta                  # Category labels mapping dictionary
│   └── readme.html                   # Official source serialization notes
├── notebooks/                        # Modular research and development environments
│   ├── Shallow+CustomCNN.ipynb       # HOG+SVM pipeline & baseline 2-block CNN code
│   ├── MobileNetV2_on_CIFAR.ipynb    # Transfer learning pipeline on 3-channel RGB data
│   └── MobileNetV2_on_Fashion_MNIST.ipynb # Grayscale-to-RGB upscaling transfer pipeline
├── requirements.txt                  # Strict environment manifest
└── README.md                         # Project documentation

```

##  Detailed Architectural & Preprocessing Pipeline

### 1. Shallow Pipeline: HOG + LinearSVC
* **Dimensionality Reduction:** Because the Histogram of Oriented Gradients (HOG) algorithm relies strictly on intensity gradients, CIFAR-10's 3-channel RGB images are flattened into a single-channel grayscale space using the standard ITU-R recommendation for luminosity mapping:
  $$Y = 0.299R + 0.587G + 0.114B$$
* **Feature Extraction:** Handcrafted features are extracted using `skimage.feature.hog` configured with highly granular parameters to capture fine visual textures:
  * **Orientation Bins:** `9` (spanning 0–180 degrees)
  * **Pixels per Cell:** `4 × 4` (optimized for low-resolution $28\times28$ and $32\times32$ inputs)
  * **Cells per Block:** `2 × 2`
  * **Block Normalization:** `L2-Hys` (L2-norm with hysteresis thresholding to account for illumination shifts)
* **Classification:** Scikit-learn’s `LinearSVC` is deployed as the classification backend, configured with a squared hinge loss function to penalize margins aggressively.

### 2. Deep Pipeline 1: Custom CNN
* **Topology:** A modular, regularized 2-block network designed from scratch to balance depth and parameter efficiency:
  $$\text{Input} \rightarrow \text{Conv2D}(32f, 3\times3) \rightarrow \text{BatchNormalization} \rightarrow \text{ReLU} \rightarrow \text{MaxPool} \rightarrow \text{Dropout}(0.25)$$
  $$\rightarrow \text{Conv2D}(64f, 3\times3) \rightarrow \text{BatchNormalization} \rightarrow \text{ReLU} \rightarrow \text{MaxPool} \rightarrow \text{Dropout}(0.25)$$
  $$\rightarrow \text{Flatten} \rightarrow \text{Dense}(128, \text{ReLU}) \rightarrow \text{Dropout}(0.30) \rightarrow \text{Dense}(10, \text{Softmax})$$
* **Optimization:** Models are compiled using the **Adam** optimizer tracking a `SparseCategoricalCrossentropy` loss metric. The network is trained over `15` standard epochs using a batch size of `64` and a fixed $10\%$ validation split.

### 3. Deep Pipeline 2: MobileNetV2 Transfer Learning
* **Grayscale Adaptation (FashionMNIST):** To make single-channel data compatible with an ImageNet backbone without manually rewriting arrays, a custom Keras `Lambda` layer executes a structural broadcast via `tf.image.grayscale_to_rgb()`, projecting the single array dimension identically across three channels.
* **Structural Upscaling:** To resolve the extreme mismatch between low-resolution inputs and the expected input size of pretrained networks, an in-graph Keras `Resizing(224, 224)` layer scales inputs dynamically during the forward pass.
* **Two-Phase Optimization Protocol:**
  * **Phase 1 (Head Training):** The entire MobileNetV2 feature-extraction base is frozen. A newly attached classification head consisting of an explicit sequence:
    $$\text{GlobalAveragePooling2D} \rightarrow \text{Dense}(128, \text{ReLU}) \rightarrow \text{Dropout} \rightarrow \text{Dense}(10)$$
    is trained for `5` epochs using a foundational learning rate ($\eta = 10^{-3}$) to establish coarse category boundaries.
  * **Phase 2 (Fine-Tuning):** The final `20` high-level semantic layers of the MobileNetV2 backbone are unfrozen. Backpropagation is restarted with an attenuated learning rate ($\eta = 10^{-4}$) to tune deep features for the target classification task while preventing catastrophic forgetting.

---

## 🚀 Reproduction Walkthrough

### 1. Environment Instantiation
Isolate your dependency tree from your global workspace using a native Python virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows platforms: .\\Scripts\\activate
```

### 2. Dependency Resolution

Upgrade your package manager and install the specific library distributions defined inside requirements.txt:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Running Experimental Notebooks

Launch your interactive server environment to execute the benchmarking notebooks in sequence:

```bash
jupyter lab
```

## Limitations & Future Work
1. Computational Capping & Hardware Boundaries

Due to training within a strictly local, CPU-bound execution environment, deep transfer learning presented massive computational bottlenecks. The MobileNetV2 models were hard-capped at an execution ceiling of 1 hour per run on the FashionMNIST dataset, and required nearly 8 hours when traversing the 3-channel CIFAR-10 matrix on standard CPU processors. Early stopping criteria and abbreviated epoch thresholds were implemented purely as time-constraint counter-measures.

2. Architectural Selection Trade-offs

While larger, state-of-the-art vision backbones (such as ResNet152V2, EfficientNetB7, or Vision Transformers) offer vastly deeper feature representations, MobileNetV2 was deliberately selected due to its lightweight parameter profile (3.4 million parameters).

Advanced standalone AutoML search systems—such as Auto-Sklearn or heavy multi-model ensemble search architectures—could not be deployed within this iteration due to critical library environment cross-compatibility conflicts, severe memory allocation faults, and RAM thrashing limitations on the available hardware.

3. Future Enhancements

Hardware Acceleration: Port training matrices entirely to dedicated GPU clusters (CUDA-enabled) to drop transfer-learning runtime loops from hours to minutes, allowing full un-capped convergence testing.

Alternative Serialization: Expand the local parsing architecture implemented in the CIFAR notebook to handle complex dynamic tf.data stream caching.

Containerization: Rebuild the runtime dependency tree within a standalone Docker container to bypass the local package installation issues that blocked native Auto-Sklearn searches.

## Academic License

This repository is open-sourced under the standard academic terms, conditions, and operational guidelines detailed in the root LICENSE file.
