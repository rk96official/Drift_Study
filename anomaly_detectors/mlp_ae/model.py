from torch import nn

from anomaly_detectors.base_model import WindowModel

# Ten 1-minute rows on the CPU partition and four 15-minute rows on M100.
SETTINGS = {
    "cpu-partition": dict(window=10, latent=128, lr=1e-4, weight_decay=1e-4, batch_size=256, epochs=30, warmup_epochs=5),
    "m100": dict(window=4, latent=128, lr=1e-4, weight_decay=1e-4, batch_size=256, epochs=30, warmup_epochs=5),
}


class Encoder(nn.Module):
    def __init__(self, input_size, latent):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, input_size // 2),
            nn.ReLU(),
            nn.Linear(input_size // 2, input_size // 4),
            nn.ReLU(),
            nn.Linear(input_size // 4, latent),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Decoder(nn.Module):
    def __init__(self, input_size, latent):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent, input_size // 4),
            nn.ReLU(),
            nn.Linear(input_size // 4, input_size // 2),
            nn.ReLU(),
            nn.Linear(input_size // 2, input_size),
        )

    def forward(self, z):
        return self.net(z)


# Autoencoder over the flattened window, scored by its mean squared reconstruction error.
class MlpAutoencoder(WindowModel):
    input_shape = (-1,)

    def build_networks(self, window, channels, latent):
        return Encoder(window * channels, latent), Decoder(window * channels, latent)

    def reconstruction_error(self, x):
        return ((self.reconstruct(x) - x) ** 2).mean(dim=1)
