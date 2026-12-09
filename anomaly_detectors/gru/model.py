from torch import nn

from anomaly_detectors.base_model import WindowModel

# One layer of 64 units. Nine rows predict the tenth on the CPU partition and three predict the fourth on M100.
SETTINGS = {
    "cpu-partition": dict(window=10, latent=64, lr=1e-3, weight_decay=1e-4, batch_size=256, epochs=30, warmup_epochs=5),
    "m100": dict(window=4, latent=64, lr=1e-3, weight_decay=1e-4, batch_size=256, epochs=30, warmup_epochs=5),
}


# Runs a GRU over every row but the last and returns its final hidden state.
class GruEncoder(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.gru = nn.GRU(channels, hidden, batch_first=True)

    def forward(self, x):
        _, hidden = self.gru(x[:, :-1])
        return hidden[-1]


class ForecastHead(nn.Module):
    def __init__(self, hidden, channels):
        super().__init__()
        self.out = nn.Linear(hidden, channels)

    def forward(self, z):
        return self.out(z)


# Predicts the last row of the window from the rows before it, scored by the mean squared error of that prediction.
class GruForecaster(WindowModel):
    def __init__(self, window, channels, *args, **kwargs):
        if window < 2:
            raise ValueError("the GRU forecaster needs a window of at least 2 rows")
        super().__init__(window, channels, *args, **kwargs)

    @property
    def input_shape(self):
        return self.config["window"], self.config["channels"]

    def build_networks(self, window, channels, latent):
        return GruEncoder(channels, latent), ForecastHead(latent, channels)

    def reconstruction_error(self, x):
        return ((self.reconstruct(x) - x[:, -1]) ** 2).mean(dim=1)
