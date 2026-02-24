# Cloud IDS - Cloud-Log Anomaly Detection

This project provides a complete, self-contained pipeline for detecting anomalies in cloud-log data (specifically modeled after AWS CloudTrail logs). It utilizes deep learning techniques—specifically a Long Short-Term Memory (LSTM) Autoencoder—to model normal behavior and flag anomalous activity based on reconstruction error. An Isolation Forest baseline model is also included for performance comparison.

## Project Description

In modern cloud environments, securing user identities, API calls, and resource accesses is paramount. This project demonstrates an end-to-end framework to:
1. **Preprocess and extract features** from raw cloud audit logs (like event name, source IP, region, identity).
2. **Generate Sequences** of time-series data for each user/entity to capture temporal patterns.
3. **Train an LSTM Autoencoder** that learns the normal sequence of actions.
4. **Detect Anomalies** by computing the Mean Squared Error (MSE) of the reconstructed sequences. Activities deviating significantly from normal behavior yield a high MSE and are flagged.

## Architecture & Components

- **`utils.py`**: Common helper functions including data loading, timestamp standardizations, and IP-to-Integer conversions.
- **`preprocess.py`**: Generates a standard set of numerical features from categorical fields (AWS Region, Event Name, Error Codes) and contextual fields (Day of week, Hour, Weekend). Time-series sequences are generated directly per-user spanning a defined `SEQ_LEN` (default 30).
- **`baseline_rf.py`**: Implements a traditional Machine Learning baseline using `IsolationForest` (despite the `rf` naming). It aggregates sequence properties (mean, std, max, min) to perform anomaly scoring.
- **`lstm_model.py`**: Defines the Keras Deep Learning LSTM Autoencoder architecture logic.
- **`train_lstm.py`**: Handles training, validation, early stopping, and computing sequence reconstruction errors to identify global anomalies based on a calculated threshold.
- **`evaluate.py`**: Compares the top recorded anomalies from both the LSTM model and the Baseline Isolation Forest model.

## Quick Start Guide

### 1. Requirements and Setup
Ensure you have Python 3.8+ installed. Set up your virtual environment and install the required dependencies:

```bash
pip install -r requirements.txt
```

### 2. Data Preprocessing
Run the preprocessing script to clean the data, map IP addresses, configure label encoders, and transform the timeline into continuous time-series blocks.

```bash
python preprocess.py
```
*Outputs are stored in the `./processed` directory.*

### 3. Baseline Model (Optional)
To generate an anomaly baseline quickly using an Isolation Forest ML model:

```bash
python baseline_rf.py
```
*Outputs are saved to `./baseline_out`.*

### 4. Train LSTM Autoencoder
Train the autoencoder on the processed sequences to establish normal behavioral metrics. Once trained, the model predicts anomalies on the test set.

```bash
python train_lstm.py
```
*The `lstm_ae.h5` model and an `anomalies.csv` file are outputted to the `./lstm_out` directory.*

### 5. Evaluation
Review the highest flagged anomalies from both models directly in the console:

```bash
python evaluate.py
```

## Dataset Notes
- The default `data/dec12_18features_sample.csv` is a small synthetic dataset provided so you can run and test the pipeline quickly.
- To use a larger dataset (e.g., from Kaggle or AWS CloudTrail dumps), replace the CSV in the `data/` directory and update `CSV_FILENAME` in `preprocess.py`.
