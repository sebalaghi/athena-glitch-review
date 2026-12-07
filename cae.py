"""Train and run a masked 1D convolutional autoencoder locally."""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

PATCH = 64

class Conv:
    def __init__(self, inputs, outputs, rng, stride=1):
        self.w = rng.normal(0, np.sqrt(2 / (5 * inputs)), (inputs, 5, outputs)).astype("f")
        self.b = np.zeros(outputs, dtype="f")
        self.stride = stride

    def forward(self, x, activate=True):
        self.shape = x.shape
        self.windows = sliding_window_view(np.pad(x, ((0, 0), (2, 2), (0, 0))), 5, axis=1)
        self.windows = self.windows[:, ::self.stride]
        y = self.windows.reshape(-1, self.w.shape[0] * 5) @ self.w.reshape(-1, len(self.b))
        y = y.reshape(*self.windows.shape[:2], -1) + self.b
        self.active = np.where(y > 0, np.float32(1), np.float32(.1)) if activate else None
        return y * self.active if activate else y

    def backward(self, dy):
        if self.active is not None:
            dy = dy * self.active
        flat = dy.reshape(-1, dy.shape[-1])
        dw = (self.windows.reshape(len(flat), -1).T @ flat).reshape(self.w.shape)
        db = flat.sum(axis=0)
        dx_local = (flat @ self.w.reshape(-1, len(self.b)).T).reshape(self.windows.shape)
        dx = np.zeros((self.shape[0], self.shape[1] + 4, self.shape[2]), dtype="f")
        for offset in range(5):
            dx[:, offset:offset + self.shape[1]:self.stride] += dx_local[..., offset]
        return dx[:, 2:-2], (dw, db)


class CAE:
    """Two strided convolutions, a 16x2 bottleneck, and upsampling convolutions."""
    def __init__(self, rng):
        self.layers = [Conv(2, 12, rng, 2), Conv(12, 12, rng, 2), Conv(12, 2, rng),
                       Conv(2, 12, rng), Conv(12, 12, rng), Conv(12, 1, rng)]
        self.layers[-1].w *= .1
        self.state = [(np.zeros_like(p), np.zeros_like(p)) for layer in self.layers
                      for p in (layer.w, layer.b)]
        self.iteration = 0

    def predict(self, x):
        for i, layer in enumerate(self.layers):
            if i in (3, 4):
                x = np.repeat(x, 2, axis=1)
            x = layer.forward(x, activate=i != 5)
        return x[..., 0]

    def train(self, x, y, mask):
        prediction = self.predict(x)
        delta = prediction - y
        weight = np.where(mask, np.float32(6), np.float32(1))
        grad = np.clip(delta, -1, 1) * weight / weight.sum()
        derivative = np.clip(np.diff(delta), -1, 1) * np.float32(.35 / (delta.size - len(delta)))
        grad[:, :-1] -= derivative
        grad[:, 1:] += derivative
        grad = grad[..., None]
        grads = []
        for i in reversed(range(len(self.layers))):
            grad, parameters = self.layers[i].backward(grad)
            grads[0:0] = parameters
            if i in (3, 4):
                grad = grad[:, ::2] + grad[:, 1::2]
        self.iteration += 1
        params = [p for layer in self.layers for p in (layer.w, layer.b)]
        for p, g, (first, second) in zip(params, grads, self.state, strict=True):
            first *= .9
            first += .1 * g
            second *= .999
            second += .001 * g * g
            p -= .0015 * (first / (1 - .9**self.iteration)) / (np.sqrt(second / (1 - .999**self.iteration)) + 1e-8)
        return float(np.mean(abs(delta[mask])))

    def save(self, path):
        np.savez_compressed(path, **{f"{name}{i}": getattr(layer, name)
                                   for i, layer in enumerate(self.layers) for name in ("w", "b")})


def preprocess(observed, mask):
    outside = observed[~mask]
    offset = np.median(outside)
    scale = max(float(np.quantile(outside, .9) - np.quantile(outside, .1)), 1e-5)
    values = (observed - offset) / scale
    features = np.stack((values, mask), axis=-1).astype("f")
    return features, offset, scale


def corrupt(clean, rng, width, biphasic):
    left = PATCH // 2 - width // 2
    mask = np.zeros(PATCH, dtype=bool)
    mask[left:left + width] = True
    rough = np.diff(clean)
    noise = 1.4826 * np.median(abs(rough - np.median(rough)))
    amplitude = rng.uniform(5, 16) * max(noise, 1e-5)
    profile = np.sin(np.pi * np.arange(1, width + 1) / (width + 1))
    if biphasic and width > 1:
        profile[width // 2:] *= -1
    observed = clean.copy()
    observed[mask] += rng.choice([-1, 1]) * amplitude * profile
    return observed, mask


def load_model(path):
    model = CAE(np.random.default_rng(0))
    with np.load(path, allow_pickle=False) as archive:
        for index, layer in enumerate(model.layers):
            for name in ("w", "b"):
                weights = archive[f"{name}{index}"]
                if weights.shape != getattr(layer, name).shape or not np.isfinite(weights).all():
                    raise ValueError("Invalid CAE weights.")
                setattr(layer, name, weights)
    return model


def masked_repair(spectrum, mask, model):
    """Apply the decoder only within supported, bracketed native-grid masks."""
    repaired = spectrum.mu.copy()
    indices = np.flatnonzero(mask)
    if not len(indices):
        return repaired
    if len(repaired) < PATCH:
        raise ValueError("CAE requires at least 64 acquired points.")
    for run in np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1):
        if len(run) > 10:
            raise ValueError("CAE supports up to 10 consecutive masked points per window.")
        start = int(run[0]) + len(run) // 2 - PATCH // 2
        if start < 0 or start + PATCH > len(repaired):
            raise ValueError("CAE requires a centered 64-point window away from the scan endpoints.")
        patch = slice(start, start + PATCH)
        mask_in_patch = mask[patch]
        if mask_in_patch.sum() != len(run):
            raise ValueError("CAE requires isolated masks with one interval per 64-point window.")
        features, offset, scale = preprocess(spectrum.mu[patch], mask_in_patch)
        output = model.predict(features[None])[0].astype(float) * scale + offset
        if not np.isfinite(output[mask_in_patch]).all():
            raise ValueError("CAE reconstruction returned non-finite values.")
        repaired[run] = output[mask_in_patch]
    return repaired
