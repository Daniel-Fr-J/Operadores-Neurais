import numpy as np

# ============================================================
# 1. DENSE LAYER (FIXED BATCH SAFE)
# ============================================================

class DenseLayer:
    def __init__(self, in_features, out_features):
        self.W = np.random.randn(in_features, out_features) * np.sqrt(2 / in_features)
        self.b = np.zeros((1, out_features))

        self.x = None
        self.dW = None
        self.db = None

    def forward(self, x):
        self.x = x
        return x @ self.W + self.b

    def backward(self, grad):

        x = self.x

        # flatten batch/sequence se necessário
        if x.ndim == 3:
            B, N, C = x.shape
            x2 = x.reshape(B * N, C)
            g2 = grad.reshape(B * N, -1)
        else:
            x2 = x
            g2 = grad

        self.dW = x2.T @ g2
        self.db = np.sum(g2, axis=0, keepdims=True)

        return grad @ self.W.T

    def update(self, lr):
        self.W -= lr * self.dW
        self.b -= lr * self.db


# ============================================================
# 2. ACTIVATION
# ============================================================

class Tanh:
    def forward(self, x):
        self.out = np.tanh(x)
        return self.out

    def backward(self, grad):
        return grad * (1 - self.out ** 2)


# ============================================================
# 3. REAL NEURAL OPERATOR (STABLE VERSION)
# ============================================================

class IntegralOperatorLayer:
    """
    y(x_i) = sum_j K(x_i, x_j) * u(x_j) * dx
    K = MLP([u_i, u_j, |xi-xj|])
    """

    def __init__(self, width, grid):

        self.width = width
        self.grid = grid.reshape(-1, 1)

        self.input_dim = 2 * width + 1

        self.Wk1 = np.random.randn(self.input_dim, width) * 0.1
        self.Wk2 = np.random.randn(width, 1) * 0.1

        self.u = None
        self.K_cache = None

    # --------------------------------------------------------
    # kernel robusto
    # --------------------------------------------------------
    def kernel_function(self, ui, uj, xi, xj):

        ui = ui.reshape(-1)
        uj = uj.reshape(-1)

        dist = np.abs(xi - xj).reshape(1)

        z = np.concatenate([ui, uj, dist], axis=0).reshape(1, -1)

        if z.shape[1] != self.Wk1.shape[0]:
            raise ValueError(f"Kernel mismatch z={z.shape}, Wk1={self.Wk1.shape}")

        h = np.tanh(z @ self.Wk1)
        k = h @ self.Wk2

        return float(k)

    # --------------------------------------------------------
    # forward
    # --------------------------------------------------------
    def forward(self, u):

        if u.ndim == 2:
            u = u[None, :, :]

        self.u = u

        B, N, C = u.shape

        out = np.zeros_like(u)
        self.K_cache = np.zeros((B, N, N))

        dx = float(self.grid[1] - self.grid[0])

        for b in range(B):
            for i in range(N):
                for j in range(N):

                    k = self.kernel_function(
                        u[b, i],
                        u[b, j],
                        self.grid[i],
                        self.grid[j]
                    )

                    self.K_cache[b, i, j] = k
                    out[b, i] += k * u[b, j] * dx

        return out

    # --------------------------------------------------------
    # backward (simplificado estável)
    # --------------------------------------------------------
    def backward(self, grad):

        B, N, C = self.u.shape
        dx = float(self.grid[1] - self.grid[0])

        grad_input = np.zeros_like(self.u)

        for b in range(B):
            for i in range(N):
                for j in range(N):
                    grad_input[b, j] += grad[b, i] * self.K_cache[b, i, j] * dx

        return grad_input


# ============================================================
# 4. OPERATOR MLP
# ============================================================

class OperatorMLP:

    def __init__(self):
        self.layers = []

    def add_layer(self, layer):
        self.layers.append(layer)

    def forward(self, x):
        out = x
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def backward(self, grad):
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return grad

    def update(self, lr):
        for layer in self.layers:
            if hasattr(layer, "update"):
                layer.update(lr)


# ============================================================
# 5. LOSS (MSE)
# ============================================================

class MSE:
    def loss(self, y_true, y_pred):
        return np.mean((y_true - y_pred) ** 2)

    def backward(self, y_true, y_pred):
        return 2 * (y_pred - y_true) / y_true.size


# ============================================================
# 6. MODEL BUILDER
# ============================================================

def build_model(input_dim, grid, width=8):

    net = OperatorMLP()

    net.add_layer(DenseLayer(input_dim, width))
    net.add_layer(Tanh())

    net.add_layer(IntegralOperatorLayer(width, grid))

    net.add_layer(DenseLayer(width, width))
    net.add_layer(Tanh())

    net.add_layer(DenseLayer(width, width))
    net.add_layer(Tanh())

    net.add_layer(DenseLayer(width, 1))

    return net
