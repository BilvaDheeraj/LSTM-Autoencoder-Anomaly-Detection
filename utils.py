import pandas as pd, numpy as np, joblib
from sklearn.preprocessing import LabelEncoder, StandardScaler

def ip_to_int(ip):
    try:
        parts = str(ip).split('.')
        if len(parts)==4:
            return (int(parts[0])<<24) | (int(parts[1])<<16) | (int(parts[2])<<8) | int(parts[3])
    except:
        pass
    return 0

def load_csv(path, nrows=None):
    return pd.read_csv(path, nrows=nrows, low_memory=False)

def ensure_time_col(df):
    for c in df.columns:
        if 'time' in c.lower() and 'event' in c.lower():
            df[c] = pd.to_datetime(df[c], errors='coerce')
            return c, df
    for name in ['eventTime','event_time','timestamp','time']:
        if name in df.columns:
            df[name] = pd.to_datetime(df[name], errors='coerce')
            return name, df
    raise ValueError('No event time column found')

def save_obj(path, obj):
    joblib.dump(obj, path)

def load_obj(path):
    return joblib.load(path)
