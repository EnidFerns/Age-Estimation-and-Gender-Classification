# Age Estimation and Gender Classification using CNNs

A computer vision project investigating deep learning approaches for simultaneous age estimation and gender label prediction from facial images.

The project compares a custom Convolutional Neural Network (CNN) trained from scratch with transfer learning using a pretrained VGG16 backbone. Both architectures adopt a multi-task learning approach, sharing facial feature representations while maintaining task-specific prediction heads.

The project covers an end-to-end machine learning workflow, including exploratory data analysis, data quality assessment, preprocessing, baseline development, model training, transfer learning and performance evaluation.

## 1. Problem Statement

Given a dataset of facial images annotated with age and gender labels, develop a machine learning model capable of estimating age and predicting the supplied gender category from previously unseen images.

| Component | Identification |
|---|---|
| Input (X) | Facial image |
| Output (y₁) | Age estimate |
| Output (y₂) | Gender label probability |
| Learning paradigm | Supervised learning |
| Domain | Computer vision |
| Task 1 | Regression |
| Task 2 | Binary classification |
| Modelling approach | Multi-task deep learning |

Although age annotations are represented as integers, age estimation is formulated as a regression problem because age is an ordered numerical quantity and the magnitude of prediction errors is meaningful.

Multi-task learning is adopted to investigate whether a shared feature representation can support both prediction tasks within a single network.

## 2. Dataset

- **Source:** [UTKFace Dataset](https://susanqq.github.io/UTKFace/)
- **Original subset:** 5,000 facial images
- **Cleaned dataset:** 4,945 images
- **Input dimensions:** 128 × 128 × 3
- **Colour representation:** RGB

### Labels

Annotations are extracted directly from image filenames following the UTKFace naming convention:

`[age]_[gender]_[race]_[date&time].jpg`

- Age: Numerical age annotation in years.
- Gender:
  - 0 — Male
  - 1 — Female
- Race: Dataset-provided demographic annotation, available for exploratory analysis.

The gender classification task predicts the binary labels provided by UTKFace rather than attempting to determine an individual's gender identity.

## 3. Project Workflow

1. Exploratory data analysis
2. Data quality assessment and cleaning
3. Dataset splitting and preprocessing
4. Naive baseline development
5. Custom CNN development
6. Transfer learning with VGG16
7. Fine-tuning
8. Model evaluation and comparison
9. Hyperparameter optimisation — planned
10. Independent test set evaluation — planned

## 4. Environment Setup

### Technologies

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow

GPU acceleration is recommended for model training.

### Dependency Management with uv

[uv](https://docs.astral.sh/uv/) can be used to manage the Python environment and project dependencies.

Clone the repository:

```bash
git clone https://github.com/EnidFerns/Age-Estimation-and-Gender-Classification.git

cd Age-Estimation-and-Gender-Classification
```

Install uv if it is not already available:

```bash
pip install uv
```

Initialise the project if a `pyproject.toml` file does not already exist:

```bash
uv init
```

Create a virtual environment:

```bash
uv venv --python 3.11
```

Install the required dependencies:

```bash
uv add tensorflow numpy pandas scikit-learn matplotlib seaborn pillow jupyter
```

Synchronise dependencies for an existing uv-managed project:

```bash
uv sync
```

Add or remove individual dependencies:

```bash
uv add <package-name>
uv remove <package-name>
```

<!-- Launch Jupyter Notebook:

```bash
uv run jupyter notebook
``` -->

The dataset must be downloaded separately, and the local dataset and model paths must be configured before executing the notebooks.

## 5. Exploratory Data Analysis

Exploratory data analysis is performed before model development to understand the dataset characteristics and identify potential data quality issues.

The analysis focuses on:

- Image dimensions and colour modes
- Filename structure and label extraction
- Age distribution
- Gender label distribution
- Sample image visualisation
- Dataset quality and consistency
- Potential demographic imbalances

Understanding the distribution of the target variables is particularly important for age estimation, where uneven representation across age groups may affect model generalisation.

## 6. Data Preparation and Preprocessing

Following data cleaning, the dataset is divided into training, validation and independent test sets.

| Split | Samples | Approximate proportion |
|---|---:|---:|
| Training | 3,461 | 70% |
| Validation | 742 | 15% |
| Test | 742 | 15% |
| Total | 4,945 | 100% |

The same training and validation splits are used across model experiments to ensure consistent comparisons.

The independent test set is reserved for final evaluation after model selection and optimisation.

### Preprocessing

- Age and gender labels are extracted from image filenames.
- Images are represented as 128 × 128 RGB inputs.
- Dataset split metadata is stored in CSV files.
- TensorFlow data pipelines are used to prepare model inputs.
- A fixed random seed is used to improve reproducibility.

Architecture-specific image preprocessing is incorporated into the models:

| Model | Preprocessing |
|---|---|
| Custom CNN | Pixel rescaling to the range [0, 1] |
| VGG16 | ImageNet-specific VGG16 preprocessing |

This ensures that input images are processed appropriately for each architecture.

## 7. Data Augmentation

On-the-fly data augmentation is incorporated into the model pipelines to improve generalisation and reduce overfitting.

Augmentation introduces variations in training images while preserving their associated labels.

Augmentation is restricted to training, ensuring that validation performance is measured using unaugmented images.

## 8. Evaluation Metrics

Different evaluation metrics are used for the regression and classification tasks.

### Age Estimation

| Metric | Purpose |
|---|---|
| Mean Absolute Error (MAE) | Average absolute prediction error in years |
| Root Mean Squared Error (RMSE) | Penalises larger prediction errors |
| R² Score | Measures explained variance |
| Age Bias | Identifies systematic overestimation or underestimation |
| Within 5 Years (%) | Percentage of predictions within five years of the actual age |

MAE is the primary age estimation metric because it provides a directly interpretable error in years.

### Gender Classification

| Metric | Purpose |
|---|---|
| Accuracy | Overall proportion of correct predictions |
| Macro F1 Score | Evaluates performance with equal importance assigned to both classes |
| Precision | Proportion of positive predictions that are correct |
| Recall | Proportion of positive samples correctly identified |

Accuracy and Macro F1 are used in the final validation comparison, while precision and recall are also monitored during training.

## 9. Naive Baseline

A naive baseline is established before training deep learning models to provide a minimum performance benchmark.

### Age Estimation

The median age of the training dataset is predicted for every validation image.

The median is selected because it minimises absolute error among constant predictions.

### Gender Classification

The most frequent gender label in the training dataset is predicted for every validation image.

### Baseline Performance

| Metric | Validation result |
|---|---:|
| Age MAE | 14.833 years |
| Age RMSE | 20.181 years |
| Gender accuracy | 51.9% |
| Gender Macro F1 | 0.342 |

This baseline provides a reference for determining whether the CNN architectures learn meaningful facial representations beyond simple target distribution statistics.

## 10. Model A — Custom CNN

A convolutional neural network is developed from scratch to learn hierarchical facial features directly from the training dataset.

### Architecture

| Component | Configuration |
|---|---|
| Input | 128 × 128 × 3 |
| Preprocessing | Data augmentation and pixel rescaling |
| Convolutional blocks | 4 |
| Convolutional filters | 32, 64, 128, 256 |
| Activation | ReLU |
| Downsampling | Max pooling |
| Feature aggregation | Flatten |
| Shared dense layer | 128 neurons |
| Age-specific dense layer | 64 neurons |
| Age output | 1 neuron, ReLU |
| Gender output | 1 neuron, sigmoid |
| Regularisation | Dropout and L2 |

### Architecture Overview

```text
Input Image (128 × 128 × 3)
             |
      Data Augmentation
             |
       Pixel Rescaling
             |
       Conv2D (32)
        Max Pooling
             |
       Conv2D (64)
        Max Pooling
             |
       Conv2D (128)
        Max Pooling
             |
       Conv2D (256)
        Max Pooling
             |
          Flatten
             |
      Shared Dense (128)
          /        \
         /          \
  Dense (64)      Gender Head
       |           Sigmoid
    Age Head          |
      ReLU       Gender Probability
       |
  Estimated Age
```

The convolutional layers progressively extract higher-level features, while the shared dense representation supports both prediction tasks.

Dropout and L2 regularisation are incorporated to mitigate overfitting.

## 11. Model B — VGG16 Transfer Learning

VGG16 pretrained on ImageNet is used as a feature extraction backbone.

The original ImageNet classification head is removed and replaced with shared and task-specific prediction layers.

### Architecture

| Component | Configuration |
|---|---|
| Backbone | VGG16 |
| Pretrained weights | ImageNet |
| Original classification head | Removed |
| Feature aggregation | Global Average Pooling |
| Shared dense layer | 256 neurons |
| Age-specific dense layers | 128, 64 neurons |
| Gender-specific dense layer | 128 neurons |
| Age output | 1 neuron, Softplus |
| Gender output | 1 neuron, sigmoid |
| Regularisation | Dropout |

Global Average Pooling is used to reduce the number of parameters required by the newly added dense layers.

### Architecture Overview

```text
Input Image (128 × 128 × 3)
             |
      Data Augmentation
             |
     VGG16 Preprocessing
             |
       VGG16 Backbone
             |
   Global Average Pooling
             |
      Shared Dense (256)
          /         \
         /           \
   Dense (128)     Dense (128)
       |               |
   Dense (64)      Gender Head
       |             Sigmoid
    Age Head           |
    Softplus     Gender Probability
       |
  Estimated Age
```

### Stage 1 — Feature Extraction

- Initialise VGG16 using ImageNet weights.
- Freeze the entire pretrained convolutional backbone.
- Train only the newly added prediction layers.
- Use a learning rate of 0.0001.

### Stage 2 — Fine-Tuning

- Unfreeze the final VGG16 convolutional block (`block5`).
- Keep earlier convolutional blocks frozen.
- Recompile the model with a reduced learning rate of 0.00001.
- Continue training to adapt higher-level pretrained features to the target dataset.

The two-stage approach enables an evaluation of frozen pretrained features followed by task-specific feature adaptation.

## 12. Multi-Task Learning

Both architectures share feature extraction layers and produce two independent outputs:

- A numerical age estimate.
- A probability corresponding to the positive gender label.

### Loss Functions

| Task | Loss function |
|---|---|
| Age estimation | Mean Absolute Error |
| Gender classification | Binary Crossentropy |

The combined training objective is:

`Total Loss = Age Loss + Gender Loss + Regularisation Loss`

Both task losses are currently assigned equal weights.

Although this provides a simple initial training objective, the two losses operate on different numerical scales. Investigating alternative loss weights remains an opportunity for further experimentation.

## 13. Training Configuration

| Parameter | Custom CNN | VGG16 Frozen | VGG16 Fine-tuned |
|---|---|---|---|
| Optimiser | Adam | Adam | Adam |
| Initial learning rate | 0.001 | 0.0001 | 0.00001 |
| Maximum epochs | 160 | 60 | 60 |
| Early stopping patience | 25 | 15 | 15 |
| Age loss | MAE | MAE | MAE |
| Gender loss | BCE | BCE | BCE |
| Age loss weight | 1.0 | 1.0 | 1.0 |
| Gender loss weight | 1.0 | 1.0 | 1.0 |

### Training Callbacks

- **EarlyStopping:** Terminates training when validation loss stops improving and restores the best weights.
- **ReduceLROnPlateau:** Reduces the learning rate when validation loss stagnates.
- **ModelCheckpoint:** Saves the model achieving the lowest validation loss.

Reusable model compilation and callback functions are implemented to maintain consistency across experiments.

## 14. Model Evaluation

Training and validation learning curves are examined to understand:

- Model convergence
- Generalisation performance
- Potential overfitting and underfitting
- Differences between training from scratch and transfer learning
- Changes in performance following fine-tuning

The best saved checkpoint from each experiment is reloaded and evaluated on the same validation dataset.

Gender probabilities are converted into binary predictions using a threshold of 0.5.

A reusable evaluation function generates both aggregate performance metrics and sample-level prediction results, including:

- Actual and predicted age
- Actual and predicted gender label
- Predicted gender probability
- Signed age prediction error
- Absolute age prediction error

These sample-level results provide a foundation for subsequent error analysis.

## 15. Results

### Validation Performance

| Model | MAE ↓ | RMSE ↓ | Accuracy ↑ | Macro F1 ↑ |
|---|---:|---:|---:|---:|
| Naive Baseline | 14.833 | 20.181 | 51.9% | 0.342 |
| Custom CNN | 7.571 | **10.521** | 80.5% | 0.805 |
| VGG16 Frozen | 9.345 | 13.020 | 81.8% | 0.817 |
| VGG16 Fine-tuned | **7.508** | 10.559 | **85.7%** | **0.856** |

### Additional Age Estimation Metrics

| Model | R² ↑ | Age Bias (years) | Within 5 Years ↑ |
|---|---:|---:|---:|
| Custom CNN | **0.718** | -1.226 | 47.98% |
| VGG16 Frozen | 0.568 | -1.896 | 42.72% |
| VGG16 Fine-tuned | 0.716 | -1.775 | **49.06%** |

### Results Interpretation

All CNN-based approaches substantially outperform the naive baseline on both prediction tasks.

**Custom CNN vs Frozen VGG16**

The custom CNN achieves better age estimation performance than the frozen VGG16 model. However, frozen pretrained features provide slightly better gender classification performance.

This suggests that the effectiveness of pretrained feature representations differs between the two tasks.

**Impact of Fine-Tuning**

Fine-tuning VGG16 improves both tasks compared with using the frozen backbone:

- Age MAE decreases from 9.345 to 7.508 years.
- Gender accuracy increases from 81.8% to 85.7%.
- Macro F1 increases from 0.817 to 0.856.

This demonstrates the benefit of adapting higher-level pretrained features to the target dataset.

**Custom CNN vs Fine-Tuned VGG16**

Fine-tuned VGG16 achieves the highest gender classification accuracy and the lowest age MAE.

Compared with the custom CNN:

- Gender accuracy improves by 5.2 percentage points.
- Macro F1 improves from 0.805 to 0.856.
- Age MAE improves by approximately 0.06 years.

However, the custom CNN achieves marginally better RMSE and R² scores.

Therefore, transfer learning provides a clearer improvement for gender classification than for age estimation.

**Age Prediction Bias**

All three CNN configurations exhibit a negative mean age prediction error, indicating a tendency to underestimate age on average.

Further age-group and residual analysis is required to understand whether this behaviour is consistent across different age ranges.

### Overall Findings

Fine-tuned VGG16 currently provides the strongest overall validation performance across the two tasks. However, the custom CNN remains competitive for age estimation.

These results are preliminary validation results and do not represent final independent test performance.

## 16. Saved Models

Model checkpoints are saved in the Keras model format.

| File | Description |
|---|---|
| `custom_cnn.keras` | Best custom CNN checkpoint |
| `vgg16_frozen.keras` | Best frozen VGG16 checkpoint |
| `vgg16_finetuned.keras` | Best fine-tuned VGG16 checkpoint |

Saved checkpoints enable consistent evaluation without retraining the models.

## 17. Limitations

- The experiments use a relatively small subset of the UTKFace dataset.
- Uneven representation across age groups may affect age estimation performance.
- Dataset-provided gender labels are limited to two categories and do not represent the complexity of gender identity.
- Equal task loss weights may not provide optimal multi-task learning.
- Hyperparameters have not yet been systematically optimised.
- Validation performance has not yet been confirmed on the independent test set.
- Performance on external datasets and real-world images has not yet been evaluated.
- Repeated experiments across multiple random seeds are required to assess performance variability.

## 18. Future Work

### Model Development

- Improve the custom CNN architecture.
- Experiment with alternative pretrained backbones, including EfficientNet and MobileNet.
- Compare multi-task learning with independent single-task models.
- Investigate task-specific loss weighting.
- Compare MAE, MSE and Huber loss for age estimation.
- Perform Bayesian hyperparameter optimisation using Optuna.

### Evaluation and Error Analysis

- Analyse prediction errors across different age groups.
- Investigate the effect of demographic representation on model performance.
- Generate confusion matrices and classification reports.
- Examine residual distributions and systematic prediction bias.
- Visualise high-error predictions.
- Apply Grad-CAM to investigate the image regions contributing to model predictions.
- Evaluate the selected model on the independent test set.

### Reproducibility and Deployment

- Introduce MLflow for experiment tracking.
- Introduce DVC for dataset and pipeline versioning.
- Compare model size, parameter count and inference latency.
- Develop an interactive inference demonstration.
- Containerise the application for reproducible deployment.

## 19. Project Status

- [x] Exploratory data analysis
- [x] Dataset cleaning and preparation
- [x] Training, validation and test split preparation
- [x] Naive baseline development
- [x] Custom CNN development
- [x] VGG16 feature extraction
- [x] VGG16 fine-tuning
- [x] Learning curve analysis
- [x] Validation performance comparison
- [ ] Detailed error analysis
- [ ] Alternative architecture experiments
- [ ] Hyperparameter optimisation
- [ ] Experiment tracking
- [ ] Independent test set evaluation
- [ ] Model deployment

## References

- [UTKFace Dataset](https://susanqq.github.io/UTKFace/)
- [Very Deep Convolutional Networks for Large-Scale Image Recognition — VGG](https://arxiv.org/abs/1409.1556)
- [TensorFlow and Keras Documentation](https://www.tensorflow.org/)
- [Keras Transfer Learning and Fine-Tuning](https://keras.io/guides/transfer_learning/)
- [uv Documentation](https://docs.astral.sh/uv/)

---

**Project status:** In active development.