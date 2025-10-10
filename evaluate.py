import os, pandas as pd, numpy as np
def main():
    a = os.path.join('lstm_out','anomalies.csv')
    b = os.path.join('baseline_out','baseline_isolation_scores.csv')
    if os.path.exists(a):
        print('LSTM anomalies (top 20):'); print(pd.read_csv(a).head(20))
    else:
        print('Run train_lstm.py first')
    if os.path.exists(b):
        print('\nBaseline top anomalies:'); print(pd.read_csv(b).head(20))
    else:
        print('Run baseline_rf.py first')
if __name__=='__main__': main()
