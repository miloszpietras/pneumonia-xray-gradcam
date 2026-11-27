# Pneumonia detection on pediatric chest X-rays — ResNet18 + Grad-CAM

A PyTorch project that classifies chest X-rays as **Normal** or **Pneumonia**, explains its decisions with a
hand-written **Grad-CAM**, and serves the model in a small **Streamlit** app.
The main focus is not the headline accuracy, but **checking what the model actually learned** — and fixing it
when it turned out to rely on a shortcut.

**Key results**

- **Found and fixed a shortcut:** the first model relied on the "R" side marker — shown with Grad-CAM and confirmed
  with an occlusion test.
- **Test specificity 53% → 77%** (false alarms 109 → 53) after targeted augmentation, at **99.7% sensitivity**.
- **Leakage-free evaluation:** patient-level split, class weights, normalization from the training set only,
  test set used only for the final evaluation.

![Streamlit app](results/app_screenshot.png)

> ⚠️ Student project. **Not a diagnostic tool.**

---

## Overview

| | |
|---|---|
| **Task** | Binary classification of chest X-rays: Normal vs Pneumonia |
| **Data** | [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia) — 5,856 pediatric X-rays from a single hospital |
| **Models** | Custom CNN trained from scratch (baseline) · ResNet18 with ImageNet weights (transfer learning) · ResNet18 + stronger augmentation |
| **Explainability** | Grad-CAM implemented from scratch with forward/backward hooks · occlusion test |
| **App** | Streamlit: upload an X-ray → prediction, confidence and Grad-CAM heatmap |
| **Stack** | Python, PyTorch, torchvision, Matplotlib, Streamlit (trained on a GTX 1650 Super) |

---

## Data & methodology

- **Patient-level split.** Several images can belong to the same patient. Patient IDs are parsed from file names
  (`person1000_*`, `IM-0115-*`, `NORMAL2-IM-0383-*`) and **15% of patients** go to validation — no patient appears in
  both sets (checked explicitly). The official validation folder (16 images) is not used.
- **Class imbalance (~3:1 Pneumonia:Normal)** is handled with class weights in `CrossEntropyLoss`.
- **Normalization statistics** (mean 0.4822, std 0.2361) are computed **on the training split only**.
- **Grayscale ResNet18:** the first convolution is replaced by a 1-channel layer whose weights are the **sum of the
  pretrained RGB filters** (on a grayscale image this gives exactly the same output as the original layer on three
  identical channels); the classifier head is replaced by a 2-class `Linear` layer.
- **Model selection** by the lowest validation loss. The **test set was used only to evaluate already chosen models.**
- Metrics: accuracy, **sensitivity**, **specificity** and the confusion matrix (accuracy alone is misleading with
  imbalanced classes — e.g. in an earlier run, after the first epoch the custom CNN had 77% accuracy but only 16%
  specificity: it labelled almost every image as pneumonia).

---

## Results

All models trained for 10 epochs; the epoch with the lowest validation loss is reported.

**Validation** (772 images, 426 patients)

| Model | Params | Val loss | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|
| Custom CNN (from scratch) | 97 k | 0.174 | 93.9% | 94.4% | 92.5% |
| ResNet18 (v1) | 11.2 M | **0.034** | **99.0%** | **99.1%** | **98.4%** |
| ResNet18 + augmentation (v2) | 11.2 M | 0.050 | 98.3% | 98.6% | 97.3% |

**Test** (624 images: 390 pneumonia, 234 normal)

| Model | TP | TN | FP | FN | Accuracy | Sensitivity | Specificity |
|---|---|---|---|---|---|---|---|
| Custom CNN (from scratch) | 378 | 126 | 108 | 12 | 80.8% | 96.9% | 53.8% |
| ResNet18 (v1) | 388 | 125 | 109 | 2 | 82.2% | 99.5% | 53.4% |
| **ResNet18 + augmentation (v2)** | 389 | **181** | **53** | **1** | **91.3%** | **99.7%** | **77.4%** |

**What the numbers say**

- Transfer learning clearly beats the CNN trained from scratch (97.7% validation accuracy already after the first epoch).
- **v1 looked almost perfect on validation (99%) but had only 53% specificity on the test set.** Both v1 and the
  custom CNN failed on almost the same number of healthy patients — a hint that the problem was in the data,
  not in the architecture.
- v2 is slightly *worse* on validation but much better on test: **false alarms dropped from 109 to 53** while
  sensitivity stayed at 99.7%. The validation set came from the same source as the training data and shared its
  shortcuts, so it could not reveal the problem.
- For v2 on the test set: if the model says *normal*, it is right in 99.5% of cases (NPV);
  if it says *pneumonia*, in 88% (PPV). These values depend on the 62.5% pneumonia rate in this test set.

---

## Explainability: finding a shortcut

### 1. Grad-CAM pointed at the "R" marker

For v1, the strongest Grad-CAM signal was often the **"R" side marker in the top-left corner**, not the lungs.
After adding augmentation (v2) the heatmaps moved into the lung fields.

![Grad-CAM v1 vs v2, pneumonia case](results/gradcam_434_v1_v2.png)

A healthy child that both models still classify as pneumonia (v1: 100%, v2: 98.3%) — v1 looks at the marker,
v2 looks inside the chest (the remaining false alarm comes from lung/hilar regions, a harder and more "honest" error):

![Grad-CAM v1 vs v2, false alarm](results/gradcam_130_v1_v2.png)

### 2. The occlusion test confirmed it

Grad-CAM only shows *where* the model looks, not *whether* that region matters. To test it, the top-left 50×50
corner was painted with the background value and the change of the logit margin (pneumonia − normal) was
measured. Occluding the **opposite** corner was used as a control.

One example (v1): with the marker visible, the heatmap sits on the "R"; once the corner is hidden, the model loses
confidence and its attention jumps to a region inside the lung.

![Occlusion example](results/occlusion_example_534.png)

The same test on 13 test images, v1 vs v2:

![Occlusion test v1 vs v2](results/occlusion_v1_v2.png)

- **v1:** covering the marker corner lowered the "pneumonia" margin by **~2.3 on average (up to 4.5)**;
  the opposite corner had almost no effect → the model genuinely used the marker.
- **v2:** the drop is **~0.3 on average**, in both directions, at noise level → the dependency is almost gone.

### 3. The fix

The dataset comes from a single hospital, where markers, text overlays and equipment correlate with the label.
Stronger augmentation (`RandomResizedCrop`, `RandomAffine` with translation, `ColorJitter`, `RandomErasing`)
makes these cues unreliable, so the model has to rely on the lungs. The change was motivated by the Grad-CAM
analysis, not by tuning on test numbers.

### 4. A quick external check

A healthy adult X-ray from Wikimedia Commons (different hospital, adult patient, "Dx/Sin" text labels) —
v2 predicts **Normal (99.7%)**, and the heatmap stays inside the chest:

![External image](results/external_normal_adult.png)

One image is not an evaluation, but it is a sanity check under a strong distribution shift.

---

## Limitations

- **Single-center pediatric data** — the model is not expected to generalize to other hospitals, scanners or adults.
- The **test set was used twice** (v1 and v2), and results come from **a single random seed**.
- **53 false alarms remain**; residual attention to image borders and text is still visible on some images.
- Softmax confidence is **not calibrated** (the model is often >99% sure, also when it is wrong).
- Grad-CAM maps are coarse (7×7 grid upsampled to the image size) and there are no radiologist annotations to
  verify the localization.
- **Not a medical device.**

## Future work

- Mask text markers automatically or crop images to the lung region (lung segmentation).
- Train and validate on multi-center data (e.g. NIH ChestX-ray14, CheXpert) with an external test set.
- Report AUC-ROC with confidence intervals over several seeds; calibrate the output (temperature scaling).
- Early stopping and a learning-rate scheduler.

---

## How to run

1. Python 3.14, a virtual environment, and PyTorch with torchvision
   (pick the right CUDA/CPU build on [pytorch.org](https://pytorch.org/get-started/locally/)).
   Other packages: `pip install -r requirements.txt`.
2. Download the dataset from Kaggle and unpack it to `Data/chest_xray/{train,val,test}/{NORMAL,PNEUMONIA}`.
3. Train (set `MODEL_NAME` and `EPOCHS` at the top of the file):
   ```bash
   python train.py
   ```
4. Evaluate on the test set: `python evaluate.py`
5. Grad-CAM and the occlusion test: `python gradcam.py`, `python occlusion_test.py`
6. The app:
   ```bash
   streamlit run app.py
   ```

Model weights (`*.pt`) and the dataset are not included in the repository.

## Project structure

| File | Purpose |
|---|---|
| `preprocessing.py` | Dataset class, patient-level split, transforms, data loaders, mean/std computation |
| `model.py` | Custom CNN and the grayscale ResNet18 |
| `train.py` | Training loop with validation, sensitivity/specificity and best-model saving |
| `evaluate.py` | One-off evaluation on the test set (confusion matrix) |
| `gradcam.py` | Grad-CAM implemented with forward/backward hooks |
| `occlusion_test.py` | Occlusion test + Grad-CAM before/after, false-alarm search |
| `app.py` | Streamlit demo |
| `results/` | Figures used in this README |

## Credits

- Dataset: D. Kermany, K. Zhang, M. Goldbaum, *Labeled Optical Coherence Tomography (OCT) and Chest X-Ray Images
  for Classification*, Mendeley Data (2018); Kaggle version by Paul Mooney.
  Original study: Kermany et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep
  Learning*, Cell 172(5), 2018.
- External test image: *Normal posteroanterior (PA) chest radiograph* by Mikael Häggström, M.D., Wikimedia Commons, CC0.
- Grad-CAM: R. R. Selvaraju et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based
  Localization*, ICCV 2017.

## License

Code: [MIT](LICENSE). The dataset and the external test image keep their own licenses (see Credits).

## Author

**Miłosz Pietras** — Medical Engineering student.
[GitHub](https://github.com/miloszpietras) · [miloszpietras1@wp.pl](mailto:miloszpietras1@wp.pl)
