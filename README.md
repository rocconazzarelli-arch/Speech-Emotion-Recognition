# Speech Emotion Recognition

A machine learning and deep learning project for classifying human emotions from speech signals using audio feature extraction, neural networks, and numerical optimization.

The project was developed for the **Numerical Analysis for Machine Learning** course and studies Speech Emotion Recognition (SER) using the **Toronto Emotional Speech Set (TESS)**.

## Project Overview

The pipeline converts raw speech recordings into numerical representations based on **Mel-Frequency Cepstral Coefficients (MFCCs)** and uses them to classify seven emotion categories.

The project explores two main modelling approaches:

- an Artificial Neural Network (ANN), implemented with numerical / ML tools and evaluated with several first-order optimization algorithms;
- a Long Short-Term Memory (LSTM) neural network implemented with Keras for sequential speech modelling.

The report also investigates the MFCC extraction process mathematically and compares a manual implementation with a library-based implementation.

## Dataset

The project uses the **Toronto Emotional Speech Set (TESS)**:

- 2,800 audio recordings
- 2 speakers
- 200 target words
- 7 emotion classes
- 400 samples per emotion

The seven emotions are anger, disgust, fear, happiness, pleasant surprise, sadness, and neutral.

## Audio Feature Engineering

The feature-extraction pipeline includes:

1. pre-emphasis;
2. framing and windowing;
3. Fast Fourier Transform and power spectrum;
4. Mel filter banks;
5. logarithmic compression;
6. Discrete Cosine Transform;
7. MFCC extraction;
8. delta and delta-delta coefficients;
9. mean normalization.

With 40 MFCCs, the project constructs a final numerical representation of 119 features.

The manually extracted MFCC representation was compared with the library-based implementation, obtaining:

- **MSE:** 1.174
- **RMSE:** 1.08

## Artificial Neural Network

The ANN uses 119 input features and predicts seven emotion classes. Hyperparameters were selected through grid search.

Best reported grid-search configuration:

| Parameter | Value |
| --- | --- |
| Validation accuracy | 0.99 |
| Architecture | 119 → 256 → 512 → 256 → 7 |
| Epochs | 100 |
| Batch size | 64 |
| Learning rate | 0.00367 |
| Decay rate | 0.9 |
| Delta | 1e-7 |

### Optimizer Comparison

The report evaluates multiple first-order optimization strategies:

| Optimizer | Reported test accuracy |
| --- | ---: |
| RMSProp | 99.00% |
| Adagrad | 98.81% |
| SGD | 97.38% |
| Gradient Descent | 79.09% |
| SGD with Momentum | 13.30% |

> The values above reproduce the results reported in the project report.

## LSTM Model

The LSTM approach uses:

- an LSTM layer with 123 units;
- three dense layers with 128 neurons and `tanh` activation;
- dropout of 0.2 after each dense layer;
- a seven-class softmax output layer;
- categorical cross-entropy loss;
- RMSProp optimization;
- 100 training epochs.

The reported **LSTM test accuracy is 95.2%**.

## Results

### LSTM — Training and Validation Accuracy

![LSTM accuracy](results/lstm_training_validation_accuracy.png)

### LSTM — Training and Validation Loss

![LSTM loss](results/lstm_training_validation_loss.png)

### ANN — RMSProp

![RMSProp](results/ann_rmsprop_metrics.png)

### ANN — Adagrad

![Adagrad](results/ann_adagrad_metrics.png)

### ANN — SGD

![SGD](results/ann_sgd_metrics.png)

### ANN — Gradient Descent

![Gradient Descent](results/ann_gradient_descent_metrics.png)

### ANN — SGD with Momentum

![SGD with Momentum](results/ann_sgd_momentum_metrics.png)

## Repository Structure

```text
speech-emotion-recognition/
├── src/
│   └── speech_emotion_recognition.py
├── results/
│   ├── ann_adagrad_metrics.png
│   ├── ann_gradient_descent_metrics.png
│   ├── ann_rmsprop_metrics.png
│   ├── ann_sgd_metrics.png
│   ├── ann_sgd_momentum_metrics.png
│   ├── lstm_training_validation_accuracy.png
│   ├── lstm_training_validation_loss.png
│   └── speech_signal_pitch_loudness.png
├── report/
│   └── speech_emotion_recognition_report.pdf
├── README.md
├── requirements.txt
└── .gitignore
```

## Full Project Report

The complete mathematical formulation, feature-extraction methodology, optimization algorithms, experiments, and conclusions are available in:

`report/speech_emotion_recognition_report.pdf`

## Tech Stack

- Python
- NumPy
- pandas
- Librosa
- JAX
- TensorFlow / Keras
- scikit-learn
- Matplotlib
- SciPy

## Applications

Speech Emotion Recognition can support applications such as human-computer interaction, virtual assistants, call-center analytics, and emotion-aware AI systems.

## Author

**Rocco Nazzarelli**  
M.Sc. Computer Science and Engineering – Artificial Intelligence  
Politecnico di Milano
