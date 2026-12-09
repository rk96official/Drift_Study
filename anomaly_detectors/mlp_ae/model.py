from torch import nn

from anomaly_detectors.base_model import WindowModel

# Ten 1-minute rows on the CPU partition and four 15-minute rows on M100.
SETTINGS = {"cpu-partition": dict(window=10, latent=128, lr=1e-4, weight_decay=1e-4, batch_size=256, epochs=30, warmup_epochs=5),
            "m100": dict(window=4, latent=128, lr=1e-4, weight_decay=1e-4, batch_size=256, epochs=30, warmup_epochs=5)}


# Linear layers of the given sizes with a ReLU after each, the last one kept only when asked. The saved weights are named net.<layer>.
class Stack(nn.Module):
    def __init__(self, sizes, last_relu):
        super().__init__()
        layers = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.ReLU())]
        self.net = nn.Sequential(*(layers if last_relu else layers[:-1]))

    def forward(self, x):
        return self.net(x)


# Autoencoder over the flattened window, scored by its mean squared reconstruction error.
class MlpAutoencoder(WindowModel):
    input_shape = (-1,)

    def build_networks(self, window, channels, latent):
        n = window * channels
        return Stack((n, n // 2, n // 4, latent), True), Stack((latent, n // 4, n // 2, n), False)

    def reconstruction_error(self, x):
        return ((self.reconstruct(x) - x) ** 2).mean(dim=1)
