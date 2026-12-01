"""Unit V optional: Keras neural MMM for comparison with the PyTorch model."""
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tensorflow import keras
from tensorflow.keras import layers


def main():
    data = pd.read_csv("outputs/featured_marketing_data.csv")
    features = ["tv_adstock", "search_adstock", "social_adstock", "display_adstock"]
    scaler = StandardScaler()
    X = scaler.fit_transform(data[features]).astype("float32")
    y = data["sales"].to_numpy(dtype="float32")
    model = keras.Sequential([
        layers.Input(shape=(X.shape[1],)),
        layers.Dense(32, activation="relu"),
        layers.Dense(16, activation="relu"),
        layers.Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    model.fit(X, y, epochs=100, batch_size=8, verbose=1)
    model.save("outputs/keras_neural_mmm.keras")
    print("Saved outputs/keras_neural_mmm.keras")


if __name__ == "__main__":
    main()
