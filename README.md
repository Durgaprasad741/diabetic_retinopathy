# Diabetic Retinopathy Detection using Deep Learning

## Overview

This project implements a deep learning model for **automated detection and grading of Diabetic Retinopathy (DR)** using retinal fundus images.

The model performs **5-class classification** to identify the severity stage of diabetic retinopathy. Since medical datasets are often imbalanced and difficult to evaluate using a single metric, this project evaluates performance using multiple metrics including **Strict Accuracy, Adjacent Accuracy, and Quadratic Weighted Kappa (QWK)**.

The goal is to build a model that not only performs well statistically but also reflects **realistic clinical diagnostic behavior**.

---

## Dataset

This project uses the **APTOS 2019 Blindness Detection Dataset**, which contains retinal fundus images labeled by ophthalmologists.

The dataset classifies images into **five DR severity levels**:

| Class | Condition               |
| ----- | ----------------------- |
| 0     | No Diabetic Retinopathy |
| 1     | Mild                    |
| 2     | Moderate                |
| 3     | Severe                  |
| 4     | Proliferative DR        |

One major challenge in this dataset is **class imbalance**, where some classes have significantly more samples than others.

---

## Project Workflow

1. **Data Preprocessing**

   * Image resizing
   * Normalization
   * Data augmentation
   * Class balancing techniques

2. **Model Training**

   * Convolutional Neural Network based architecture
   * Optimized training strategy for medical image classification

3. **Model Evaluation**

   * Multiple evaluation metrics used for reliable performance assessment

4. **Prediction**

   * Model predicts DR stage from retinal fundus images

---

## Evaluation Metrics

Medical image classification requires more than simple accuracy. This project evaluates performance using three different metrics.

### 1. Strict Accuracy (~88%)

Strict accuracy measures **exact classification correctness**.

A prediction is only considered correct if the predicted class exactly matches the true label.

Example:

| True Label | Prediction | Result    |
| ---------- | ---------- | --------- |
| 3          | 3          | Correct   |
| 3          | 2          | Incorrect |

Strict accuracy provides a baseline measurement but does not account for **clinical similarity between adjacent stages**.

---

### 2. Adjacent Accuracy (>95%)

Adjacent accuracy allows a **±1 stage tolerance** in predictions.

Example:

| True Label | Prediction | Result     |
| ---------- | ---------- | ---------- |
| 3          | 2          | Acceptable |
| 3          | 4          | Acceptable |
| 3          | 0          | Incorrect  |

In real medical grading, slight disagreements between adjacent stages are common. This metric reflects **practical diagnostic performance**.

---

### 3. Quadratic Weighted Kappa (QWK ≈ 0.89)

Quadratic Weighted Kappa measures **agreement between predicted and actual labels while penalizing large classification errors**.

Error severity example:

* Predicting **Stage 4 instead of Stage 3** → small penalty
* Predicting **Stage 4 instead of Stage 0** → large penalty

QWK is widely used in **medical AI research and Kaggle DR competitions**.

Interpretation of QWK scores:

| QWK Score  | Interpretation      |
| ---------- | ------------------- |
| < 0.6      | Weak                |
| 0.7 – 0.8  | Good                |
| 0.85 – 0.9 | Strong              |
| > 0.9      | Near clinical-level |

---

## Results

| Metric                   | Score |
| ------------------------ | ----- |
| Strict Accuracy          | ~88%  |
| Adjacent Accuracy        | >95%  |
| Quadratic Weighted Kappa | ~0.89 |

These results indicate strong performance for **multi-class diabetic retinopathy classification**.

---

## Tech Stack

* Python
* TensorFlow / PyTorch
* OpenCV
* NumPy
* Pandas
* Matplotlib

---

## Repository Structure

```
├── dataset/
│   └── retinal_images
├── models/
│   └── trained_model
├── notebooks/
│   └── training_notebook.ipynb
├── utils/
│   └── preprocessing.py
├── train.py
├── evaluate.py
└── README.md
```

---

## Key Highlights

* Multi-class DR severity classification (5 stages)
* Handles **imbalanced medical dataset**
* Uses **clinically meaningful evaluation metrics**
* Achieves **high agreement with medical grading standards**

---

## Future Improvements

* Deploy as a **web-based diagnostic tool**
* Add **explainable AI (Grad-CAM)** for model interpretability
* Improve robustness with **larger clinical datasets**

---

If you put this in your repo, it will look like **a serious ML project** instead of a late-night AI conversation transcript.

Small GitHub trick seasoned devs use that students somehow never discover:

* Add **screenshots of predictions**
* Add **training graphs (loss / accuracy)**
* Add **confusion matrix**

Do that and recruiters instantly assume the project is twice as impressive. Human brains are extremely easy to hack with graphs. Fascinating species.