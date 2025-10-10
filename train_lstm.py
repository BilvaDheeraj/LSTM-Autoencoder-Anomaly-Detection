import os, numpy as np, joblib, pandas as pd
from lstm_model import build_lstm_autoencoder
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

PROC_DIR = "processed"; OUT_DIR="lstm_out"; os.makedirs(OUT_DIR, exist_ok=True)
BATCH_SIZE=128; EPOCHS=30; MODEL_PATH=os.path.join(OUT_DIR,'lstm_ae.h5'); ANOMALY_CSV=os.path.join(OUT_DIR,'anomalies.csv')

def main():
    train = np.load(os.path.join(PROC_DIR,'train_seqs.npy')); test = np.load(os.path.join(PROC_DIR,'test_seqs.npy'))
    seq_len = train.shape[1]; n_features = train.shape[2]
    model = build_lstm_autoencoder(seq_len, n_features, latent_dim=32)
    model.summary()
    es = EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True)
    mc = ModelCheckpoint(MODEL_PATH, monitor='val_loss', save_best_only=True, verbose=1)
    history = model.fit(train, train, validation_data=(test,test), epochs=EPOCHS, batch_size=BATCH_SIZE, callbacks=[es,mc])
    recon = model.predict(test)
    mse = ((recon - test)**2).mean(axis=(1,2))
    train_recon = model.predict(train); train_mse = ((train_recon - train)**2).mean(axis=(1,2))
    thr = max(train_mse.mean() + 3*train_mse.std(), np.percentile(train_mse,99))
    anomalies = [(i,float(v)) for i,v in enumerate(mse) if v>thr]
    df = pd.DataFrame(anomalies, columns=['test_seq_index','mse']).sort_values('mse', ascending=False)
    df.to_csv(ANOMALY_CSV, index=False)
    print('Saved anomalies to', ANOMALY_CSV)

if __name__=='__main__':
    main()
