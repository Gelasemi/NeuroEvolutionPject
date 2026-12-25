import numpy as np


class NumpyMLP:
    def __init__(self, layer_sizes):
        """Ex: layer_sizes = [4, 8, 3] pour Iris."""
        self.layer_sizes = layer_sizes
        self.shapes = []
        for i in range(len(layer_sizes) - 1):
            in_d, out_d = layer_sizes[i], layer_sizes[i + 1]
            self.shapes.append(((in_d, out_d), (out_d,)))
        self.num_params = sum(w[0] * w[1] + b[0] for w, b in self.shapes)

    def unpack_weights(self, flat_weights):
        params = []
        idx = 0
        for w_shape, b_shape in self.shapes:
            w_size = w_shape[0] * w_shape[1]
            W = flat_weights[idx: idx + w_size].reshape(w_shape)
            idx += w_size
            b = flat_weights[idx: idx + b_shape[0]].reshape(b_shape)
            idx += b_shape[0]
            params.append((W, b))
        return params

    def forward(self, X, flat_weights):
        params = self.unpack_weights(flat_weights)
        a = X
        for i, (W, b) in enumerate(params):
            z = a @ W + b
            if i < len(params) - 1:
                a = np.tanh(z)  # Activation cachée
            else:
                # Softmax numériquement stable
                exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
                a = exp_z / np.sum(exp_z, axis=1, keepdims=True)
        return a

    def evaluate(self, X, y, flat_weights):
        probs = self.forward(X, flat_weights)
        n = len(y)
        # Cross-entropy loss
        correct_probs = np.clip(probs[np.arange(n), y], 1e-12, 1.0)
        loss = -np.mean(np.log(correct_probs))
        preds = np.argmax(probs, axis=1)
        acc = np.mean(preds == y)
        return loss, acc
