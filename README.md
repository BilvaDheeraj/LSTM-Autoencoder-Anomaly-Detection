# cloud_ids - LSTM Autoencoder Anomaly Detection (Sample Project)

This is a self-contained project demonstrating a cloud-log (CloudTrail-like) anomaly detection pipeline.
It uses a small synthetic dataset and an LSTM autoencoder as the main model. Designed to run in PyCharm or any IDE.

Project structure:
```
cloud_ids/
├─ requirements.txt
├─ README.md
├─ data/
│  └─ dec12_18features_sample.csv
├─ utils.py
├─ preprocess.py
├─ baseline_rf.py
├─ lstm_model.py
├─ train_lstm.py
├─ evaluate.py
```

Quick start:
1. Create a virtual env and install packages:
   ```bash
   pip install -r requirements.txt
   ```
2. Run preprocessing to build sequences:
   ```bash
   python preprocess.py
   ```
3. Train LSTM autoencoder:
   ```bash
   python train_lstm.py
   ```
4. Evaluate / inspect anomalies:
   ```bash
   python evaluate.py
   ```

Notes:
- The `data/dec12_18features_sample.csv` is synthetic and small so you can run quickly.
- To use the real Kaggle dataset, replace the CSV in `data/` with the Kaggle CSV and adjust filename in `preprocess.py`.
