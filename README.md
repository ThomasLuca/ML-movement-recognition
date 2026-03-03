## Project Overview: Action Recognition from Keypoint Data

This project, developed for **Group 16's first sprint**, focuses on classifying physical actions using coordinates of body keypoints extracted from video recordings. The objective was to understand the dataset's structure, ensure data quality through anomaly detection, and evaluate several machine learning models to classify seven distinct actions.


## Data Understanding and Exploratory Data Analysis (EDA)

The team began by analyzing the format and distribution of the dataset to ensure a solid foundation for training.

### 1. File Structure and Actions

The dataset consists of `.npy` files containing video recordings of seven specific actions:

* **Actions [0-6]**: Jumping jack, squat, in-place running, side lung, boxing, overhead-press, and bicep-curl.
* **Recording Format**: Each file is a 3D numpy array with dimensions **(450, 18, 3)**.
* **450 frames** per recording.
* **18 keypoints** per frame (e.g., nose, neck, shoulders, elbows, wrists, hips, knees, and ankles).
* **3 values per keypoint**: x-coordinate, y-coordinate, and a confidence score.

### 2. Dataset Quality and Anomaly Detection

* **Distribution**: The dataset is perfectly balanced, with exactly **58 recordings per action**.
* **Format Verification**: All files were confirmed to match the expected (450, 18, 3) shape.
* **Movement Anomalies**: The team used Euclidean distance to track keypoint movement between frames. They identified outliers where keypoints "jumped" significantly (over 250 units), often due to the subject walking out of the frame or standing sideways.
* **Spatial Range**: Coordinate ranges were found to exceed the expected $640\times480$ resolution, attributed to extraction errors where keypoints shifted to the far edges of the frame.

---

## Preprocessing and Data Splitting

To improve model robustness and handle positional shifts, the following steps were taken:

* **Data Split**: The data was divided into a **training set (80%)** and a **test set (20%)**, maintaining an even action distribution (46 training/12 test samples per class).
* **Centering (Spatial Normalization)**: All keypoints were translated relative to the **neck (index 1)**, setting the neck coordinate to (0,0) to reduce the impact of where the person stands in the frame.
* **Data Augmentation**: To compensate for the small dataset, 20% of training samples were augmented using **horizontal flips** and **random rotations** (between -10 and 10 degrees).


---

## Model Training and Evaluation

Four Scikit-learn models were evaluated using **RandomizedSearchCV** for hyperparameter optimization.

### Performance Comparison

| Model | Best Configuration | Best Accuracy |
| --- | --- | --- |
| **Random Forest** | No Preprocessing + RandomSearch | **82.83%** |
| **K-Neighbors (KNN)** | No Preprocessing + RandomSearch | **78.79%** |
| **LinearSVC (SVM)** | StandardScaler + RandomSearch | **77.29%** |
| **SGD Classifier** | StandardScaler + Default Params | **76.20%** |

### Feature Importance and Reduction

Using the Random Forest model, the team determined which body parts were most critical for action identification:

* **Most Important Keypoints**: Wrists, elbows, ankles, and knees (both left and right).
* **Least Important Keypoints**: Face features like eyes, ears, and nose.
* **Reduced Model Performance**: After retraining the model using only the 8 most important keypoints, accuracy only dropped by ~1% (from 82.83% to **81.77%**), significantly reducing model complexity without sacrificing much performance.

