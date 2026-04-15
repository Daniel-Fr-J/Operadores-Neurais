#############################################################################
########################## IMPORTS ##########################################
#############################################################################

import numpy as np
import os

#############################################################################
########################## DENSE + ATIVAÇÕES ################################
#############################################################################

class DenseLayer:
    def __init__(self, in_features, out_features):
        self.weights = np.random.randn(in_features, out_features) * 0.02
        self.bias = np.zeros((1, out_features))

    def forward(self, x):
        self.input = x
        return x @ self.weights + self.bias

    def backward(self, grad_output):
        self.grad_w = self.input.T @ grad_output
        self.grad_b = np.sum(grad_output, axis=0, keepdims=True)
        return grad_output @ self.weights.T

    def update(self, lr):
        self.weights -= lr * self.grad_w
        self.bias -= lr * self.grad_b


class ReLU:
    def forward(self, x):
        self.mask = x > 0
        return x * self.mask

    def backward(self, grad_output):
        return grad_output * self.mask


#############################################################################
########################## SUB MLP ##########################################
#############################################################################

class SubMLP:
    def __init__(self, input_size, output_size, hidden_size=64):
        self.layers = [
            DenseLayer(input_size, hidden_size),
            ReLU(),
            DenseLayer(hidden_size, output_size)
        ]

    def forward(self, x):
        for l in self.layers:
            x = l.forward(x)
        return x

    def backward(self, grad):
        for l in reversed(self.layers):
            grad = l.backward(grad)

    def update(self, lr):
        for l in self.layers:
            if hasattr(l, "update"):
                l.update(lr)


#############################################################################
########################## INTEGRAL OPERATOR ################################
#############################################################################

class IntegralOperatorLayer:
    def __init__(self, coord_size, func_size):
        self.kernel = SubMLP(coord_size * 2, func_size)
        self.bias = SubMLP(coord_size, func_size)

    def forward(self, f, x, y, delta):

        # 🔥 NORMALIZAÇÃO
        f = (f - np.mean(f)) / (np.std(f) + 1e-8)

        N_e = x.shape[0]
        N_j = y.shape[0]

        X_rep = np.repeat(x, N_j, axis=0)
        Y_tile = np.tile(y, (N_e, 1))

        inp = np.hstack([X_rep, Y_tile])

        K = self.kernel.forward(inp)
        K = K.reshape(N_e, N_j, -1)

        K = np.clip(K, -10, 10)

        delta = delta.reshape(-1, 1) + 1e-8

        f_weighted = f * delta

        integral = np.einsum('ijk,ik->jk', K, f_weighted)

        b = self.bias.forward(y)

        out = integral + b
        out = np.clip(out, -50, 50)

        # salvar
        self.K = K
        self.f = f
        self.delta = delta

        return out

    def backward(self, grad):

        grad = np.nan_to_num(grad)

        self.bias.backward(grad)

        f_weighted = self.f * self.delta

        dK = np.einsum('ik,jk->ijk', f_weighted, grad)
        dK = dK.reshape(-1, grad.shape[1])
        dK = np.clip(dK, -5, 5)

        self.kernel.backward(dK)

        d_f = np.einsum('ijk,jk->ik', self.K, grad)
        d_f = d_f / self.delta

        return np.nan_to_num(d_f)

    def update(self, lr):
        self.kernel.update(lr)
        self.bias.update(lr)


#############################################################################
########################## LIMPEZA DE DADOS #################################
#############################################################################

def clean_dataset(X, Y):
    X_clean = []
    Y_clean = []

    for i in range(len(X)):
        if (
            X[i].size > 0 and
            not np.isnan(X[i]).any() and
            not np.isnan(Y[i]).any()
        ):
            X_clean.append(X[i])
            Y_clean.append(Y[i])
        else:
            print(f"⚠️ removendo amostra {i}")

    return np.array(X_clean), np.array(Y_clean)


#############################################################################
########################## DATASET FAKE (TESTE) #############################
#############################################################################

def generate_dataset(n_samples=200, n_points=50):

    X = []
    Y = []

    for _ in range(n_samples):
        x = np.linspace(0, 1, n_points).reshape(-1, 1)

        f = np.sin(2 * np.pi * x) + 0.1*np.random.randn(n_points,1)

        y = f * 0.5 + 0.2*np.cos(2*np.pi*x)

        X.append(f)
        Y.append(y)

    return np.array(X), np.array(Y), x


#############################################################################
########################## TREINO ###########################################
#############################################################################

def train():

    # =========================
    # DATA
    # =========================
    X, Y, coords = generate_dataset()

    # limpeza
    X, Y = clean_dataset(X, Y)

    # split
    split = int(0.8 * len(X))

    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]

    # delta
    delta = np.ones((coords.shape[0], 1)) * (1.0 / coords.shape[0])

    # modelo
    model = IntegralOperatorLayer(coord_size=1, func_size=1)

    # treino
    epochs = 50
    lr = 1e-3

    for epoch in range(epochs):

        train_loss = 0

        for i in range(len(X_train)):

            pred = model.forward(X_train[i], coords, coords, delta)

            loss = np.nanmean((pred - Y_train[i])**2)

            if np.isnan(loss):
                print(" NaN no treino!")
                continue

            grad = 2 * (pred - Y_train[i]) / pred.size

            model.backward(grad)
            model.update(lr)

            train_loss += loss

        train_loss /= len(X_train)

        # =========================
        # TESTE
        # =========================
        test_loss = 0

        for i in range(len(X_test)):
            pred = model.forward(X_test[i], coords, coords, delta)
            loss = np.nanmean((pred - Y_test[i])**2)
            test_loss += loss

        test_loss /= len(X_test)

        print(f"Epoch {epoch+1}: Train {train_loss:.6f} | Test {test_loss:.6f}")


#############################################################################
########################## RUN ##############################################
#############################################################################

if __name__ == "__main__":
    train()
