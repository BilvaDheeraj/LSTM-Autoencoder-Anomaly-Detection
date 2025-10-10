import os, numpy as np, pandas as pd, joblib
from utils import load_csv, ensure_time_col, ip_to_int, save_obj
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

DATA_DIR = "data"
CSV_FILENAME = "dec12_18features_sample.csv"
SEQ_LEN = 30
OUT_DIR = "processed"
TRAIN_SPLIT = 0.8
os.makedirs(OUT_DIR, exist_ok=True)

def main():
    path = os.path.join(DATA_DIR, CSV_FILENAME)
    df = load_csv(path)
    time_col, df = ensure_time_col(df)
    df = df.dropna(subset=[time_col]).reset_index(drop=True)
    uid_col = None
    for c in ['userIdentity.userName','userIdentity.arn','userIdentity.principalId','userIdentity']:
        if c in df.columns:
            uid_col = c; break
    if uid_col is None:
        df['synthetic_user'] = df['sourceIPAddress'].fillna('0') + '_' + df['eventName'].astype(str)
        uid_col = 'synthetic_user'

    df['hour'] = df[time_col].dt.hour
    df['dayofweek'] = df[time_col].dt.dayofweek
    df['is_weekend'] = df['dayofweek'].isin([5,6]).astype(int)
    for c in ['eventName','eventSource','awsRegion','errorCode']:
        if c in df.columns:
            le = LabelEncoder(); df[c+'_le'] = le.fit_transform(df[c].astype(str))
            joblib.dump(le, os.path.join(OUT_DIR, c+'_le.joblib'))

    if 'sourceIPAddress' in df.columns:
        df['src_ip_int'] = df['sourceIPAddress'].fillna('0').apply(ip_to_int)
    else:
        df['src_ip_int'] = 0
    if 'resources' in df.columns:
        df['resources_len'] = df['resources'].astype(str).apply(len)
    else:
        df['resources_len'] = 0
    if 'requestParameters' in df.columns:
        df['reqparam_len'] = df['requestParameters'].astype(str).apply(len)
    else:
        df['reqparam_len'] = 0

    numeric_cols = []
    for c in ['hour','dayofweek','is_weekend','src_ip_int','resources_len','reqparam_len']:
        if c in df.columns: numeric_cols.append(c)
    for c in ['eventName_le','eventSource_le','awsRegion_le','errorCode_le']:
        if c in df.columns: numeric_cols.append(c)

    df_proc = df[[time_col, uid_col] + numeric_cols].copy()
    df_proc = df_proc.sort_values(by=[uid_col, time_col]).reset_index(drop=True)

    sequences = []
    seq_meta = []
    users = df_proc[uid_col].unique()
    for user in users:
        user_df = df_proc[df_proc[uid_col]==user]
        arr = user_df[numeric_cols].values
        n = len(arr)
        if n < SEQ_LEN: continue
        for start in range(0, n-SEQ_LEN+1):
            sequences.append(arr[start:start+SEQ_LEN])
            seq_meta.append({'user': user, 'last_time': user_df.iloc[start+SEQ_LEN-1][time_col], 'start_idx': start})

    sequences = np.array(sequences)
    if sequences.size==0:
        raise SystemExit('No sequences created. Try lower SEQ_LEN.')

    train_seqs, test_seqs = train_test_split(sequences, train_size=TRAIN_SPLIT, random_state=42)
    n_features = train_seqs.shape[2]
    scaler = StandardScaler()
    train_flat = train_seqs.reshape(-1, n_features)
    test_flat = test_seqs.reshape(-1, n_features)
    scaler.fit(train_flat)
    train_scaled = scaler.transform(train_flat).reshape(train_seqs.shape)
    test_scaled = scaler.transform(test_flat).reshape(test_seqs.shape)

    np.save(os.path.join(OUT_DIR,'train_seqs.npy'), train_scaled)
    np.save(os.path.join(OUT_DIR,'test_seqs.npy'), test_scaled)
    save_obj(os.path.join(OUT_DIR,'scaler.pkl'), scaler)
    save_obj(os.path.join(OUT_DIR,'numeric_cols.pkl'), numeric_cols)
    save_obj(os.path.join(OUT_DIR,'seq_meta.pkl'), seq_meta)
    print('Saved processed files in', OUT_DIR)

if __name__=='__main__':
    main()
