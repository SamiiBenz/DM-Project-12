"""
lstm/lstm_model.py - LSTM forecasting of PM2.5 and NO2
======================================================
Part: LSTM forecasting (BOUCHATAL Zakaria)

Architecture:
    Input (24 h x n_features)
      -> LSTM(64 units)       : reads the sequence hour by hour
      -> Dropout(0.2)         : regularisation (limits overfitting)
      -> Dense(32, relu)
      -> Dense(2)             : next-hour model : [PM2.5(t+1), NO2(t+1)]
                                 next-day model  : [mean PM2.5, max NO2] over t+1..t+24
                                 (standardised values)
Loss: MSE. Optimiser: Adam. Early stopping on the VALIDATION loss, with
the best weights restored.
"""
from __future__ import annotations

import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np  # noqa: E402

import config  # noqa: E402


def _network(layer_cls, window: int, n_features: int, n_outputs: int, units: int):
    import tensorflow as tf
    tf.keras.utils.set_random_seed(config.RANDOM_SEED)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, n_features)),
        layer_cls(units),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(n_outputs),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mse", metrics=["mae"])
    return model


def build_lstm(window: int, n_features: int, n_outputs: int = 2, units: int = config.LSTM_UNITS):
    import tensorflow as tf
    return _network(tf.keras.layers.LSTM, window, n_features, n_outputs, units)


def build_simple_rnn(window: int, n_features: int, n_outputs: int = 2, units: int = config.LSTM_UNITS):
    """Simple RNN of the same size: only used as a comparison, to show what
    the gates and the memory of the LSTM add."""
    import tensorflow as tf
    return _network(tf.keras.layers.SimpleRNN, window, n_features, n_outputs, units)


def train_model(model, X_train, y_train, X_val, y_val,
                epochs: int = config.LSTM_EPOCHS, batch_size: int = config.LSTM_BATCH_SIZE):
    import tensorflow as tf
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
          tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    hist = model.fit(X_train, y_train, validation_data=(X_val, y_val), epochs=epochs,
                     batch_size=batch_size, callbacks=cb, verbose=2, shuffle=True)
    # shuffle=True mixes the TRAINING windows with each other: this is safe because
    # each window already contains its own past; validation and test stay in the future.
    return hist.history


def predict_original_scale(model, X, target_mean: np.ndarray, target_std: np.ndarray) -> np.ndarray:
    """The model predicts standardised values: convert back to physical units
    (ug/m3 and ppb). Negative concentrations are set to 0."""
    pred = model.predict(X, verbose=0)
    return np.clip(pred * target_std + target_mean, 0, None)
