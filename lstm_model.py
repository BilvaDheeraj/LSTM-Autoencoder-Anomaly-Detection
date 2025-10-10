import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense

def build_lstm_autoencoder(seq_len, n_features, latent_dim=32):
    inputs = Input(shape=(seq_len, n_features))
    x = LSTM(64, activation='tanh', return_sequences=True)(inputs)
    x = LSTM(32, activation='tanh', return_sequences=False)(x)
    bottleneck = Dense(latent_dim, activation='relu')(x)
    x = RepeatVector(seq_len)(bottleneck)
    x = LSTM(32, activation='tanh', return_sequences=True)(x)
    x = LSTM(64, activation='tanh', return_sequences=True)(x)
    outputs = TimeDistributed(Dense(n_features))(x)
    model = Model(inputs, outputs)
    model.compile(optimizer='adam', loss='mse')
    return model
