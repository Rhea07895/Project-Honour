"""Unit V optional: small PyTorch neural MMM demonstration."""
import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

class NeuralMMM(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.network(x)

def main():
    data = pd.read_csv("outputs/featured_marketing_data.csv")
    features = ["tv_adstock", "search_adstock", "social_adstock", "display_adstock"]
    scaler = StandardScaler()
    X = scaler.fit_transform(data[features]).astype(np.float32)
    y = data["sales"].to_numpy(dtype=np.float32).reshape(-1, 1)
    X_tensor = torch.tensor(X)
    y_tensor = torch.tensor(y)

    model = NeuralMMM(X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.MSELoss()

    for epoch in range(300):
        optimizer.zero_grad()
        prediction = model(X_tensor)
        loss = loss_fn(prediction, y_tensor)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 50 == 0:
            print(f"Epoch {epoch + 1}/300 - loss: {loss.item():.2f}")

    torch.save(model.state_dict(), "outputs/neural_mmm.pt")
    print("Saved outputs/neural_mmm.pt")

if __name__ == "__main__":
    main()
