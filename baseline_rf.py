


























































































import os, numpy as np, pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
import joblib

PROC_DIR = "processed"
OUT_DIR = "baseline_out"
os.makedirs(OUT_DIR, exist_ok=True)

def aggregate(seqs):
    means = seqs.mean(axis=1); stds = seqs.std(axis=1); maxs = seqs.max(axis=1); mins = seqs.min(axis=1)
    return np.concatenate([means,stds,maxs,mins], axis=1)

def main():
    train = np.load(os.path.join(PROC_DIR,'train_seqs.npy'))
    test = np.load(os.path.join(PROC_DIR,'test_seqs.npy'))
    X_train = aggregate(train); X_test = aggregate(test)
    iso = IsolationForest(n_estimators=200, contamination=0.01, random_state=42)
    iso.fit(X_train)
    scores = -iso.decision_function(X_test)
    out = pd.DataFrame({'anomaly_score': scores})
    out.sort_values('anomaly_score', ascending=False).to_csv(os.path.join(OUT_DIR,'baseline_isolation_scores.csv'), index=False)
    joblib.dump(iso, os.path.join(OUT_DIR,'isolation_model.joblib'))
    print('Baseline saved to', OUT_DIR)

if __name__=='__main__':
    main()
