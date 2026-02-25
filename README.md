# Fake Speech Detection

This project detects fake (spoofed) audio using deep learning techniques. It leverages the Conformer architecture to analyze Mel-spectrograms of audio files and classify them as either "Real" or "Fake". The model is trained on the ASVspoof 2019 Logical Access (LA) dataset.

## Table of Contents
- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Project Structure](#project-structure)
- [Results & Tracking](#results--tracking)
- [Credits](#credits)

## Project Overview
With the rise of DeepFakes and synthesized speech, distinguishing between genuine and spoofed audio is critical. This project implements a robust pipeline including:
- **Audio Preprocessing:** Converting raw audio to Mel-spectrogram images.
- **Data Augmentation:** Techniques like TimeShift, GaussianNoise, SpecAugment (Time/Freq Masking), MixUp, and CutMix.
- **Model:** A Conformer-based architecture (Convolution + Transformer) pretrained on audio data.

## Dataset
This project is designed to work with the **ASVspoof 2019 Logical Access (LA)** dataset.
- The pipeline expects data in `TFRecord` format for efficient training.
- Data location: `tfrecords_data/` (train, valid, and test splits).

## Methodology
1.  **Input:** Raw audio is decoded, trimmed, padded/cropped to a fixed length (3.5s), and converted to a Mel-spectrogram (128x80).
2.  **Backbone:** [Conformer](https://arxiv.org/abs/2005.08100) Encoder.
3.  **Training:** The model optimizes Binary Crossentropy loss using the Adam optimizer with a Cosine Decay learning rate scheduler.
4.  **Evaluation:** Metrics include F1 Score, Precision, Recall, and AUC.

## Requirements
The project relies on the following major libraries:
- Python 3.x
- TensorFlow
- TensorFlow Addons (`tfa`)
- TensorFlow I/O (`tfio`)
- TensorFlow Probability (`tfp`)
- NumPy, Pandas, Matplotlib, Scikit-learn
- Weights & Biases (`wandb`) for experiment tracking
- `audio_classification_models` (for the Conformer architecture)

## Installation

1.  Clone the repository:
    ```bash
    git clone <repository-url>
    cd Fake\ Audio
    ```

2.  Install dependencies (create a virtual environment recommended):
    ```bash
    pip install tensorflow tensorflow-addons tensorflow-io tensorflow-probability pandas matplotlib scikit-learn tqdm wandb
    ```
    *Note: `audio_classification_models` may need to be installed from its source or added to the python path.*

## Usage
The core logic is contained within the Jupyter Notebook `main.ipynb`.

1.  **Prepare Data:** Ensure `tfrecords_data/` contains the necessary `.tfrec` files.
2.  **Run Notebook:** Open `main.ipynb` in VS Code or Jupyter Lab.
    - Configure the `CFG` class for hyperparameters (epochs, batch size, augmentations).
    - Run the cells to train the model.
3.  **Inference:** The notebook includes sections for prediction and generating a submission file.
4.  **TFLite:** A TFLite model (`spoof_detector.tflite`) is available for mobile/edge inference.

## Project Structure
```
Fake Audio/
├── main.ipynb               # Main training and evaluation notebook
├── requirements.txt         # Dependencies list
├── spoof_detector.tflite    # Converted TFLite model
├── checkpoints/             # Saved model weights
│   └── best.ckpt            # Best model checkpoint based on validation F1 score
└── tfrecords_data/          # (External) TFRecord dataset files
```

## Results & Tracking
- **WandB Integration:** The project logs metrics (Loss, F1-Score, LR) to Weights & Biases.
- **Checkpoints:** The best model weights are saved to `checkpoints/best.ckpt`.
- **Visualization:** The notebook includes functions to plot confusion matrices and training history.

## Credits
- **Model Architecture:** Based on `audio_classification_models` by [awsaf49](https://github.com/awsaf49/audio_classification_models).
- **Dataset:** [ASVspoof 2019](https://www.asvspoof.org/data2019).
