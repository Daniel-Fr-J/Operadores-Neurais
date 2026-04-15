import numpy as np

# ====================================================================
# 1. Funções de Ativação
# ====================================================================

class Tanh:
    def __init__(self):
        self.last_output = None

    def forward(self, x):
        self.last_output = np.tanh(x)
        return self.last_output

    def backward(self, d_output):
        # A derivada da tanh(x) é 1 - tanh^2(x)
        return d_output * (1 - self.last_output**2)

class ReLU:
    """Função de Ativação: Rectified Linear Unit"""
    def forward(self, x):
        self.input = x
        return np.maximum(0, x)

    def backward(self, d_output):
        # O gradiente é 1 onde a entrada era positiva, 0 caso contrário.
        # A máscara (self.input > 0) tem o mesmo shape da entrada (N_batch x Features).
        mask = (self.input > 0).astype(d_output.dtype) 
        return d_output * mask

class Sigmoid:
    """Função de Ativação: Sigmoid"""
    def forward(self, x):
        self.output = 1 / (1 + np.exp(-x))
        return self.output

    def backward(self, d_output):
        s = self.output
        return d_output * s * (1 - s)

# ====================================================================
# 2. Camada Densa (Totalmente Conectada - FCL)
# ====================================================================

class DenseLayer:
    """Camada Densa do Perceptron Multicamadas"""
    def __init__(self, input_size, output_size, seed=42):
        #self.weights = np.random.randn(input_size, output_size) * 0.05
        self.weights = np.random.randn(input_size, output_size) * np.sqrt(1/input_size)

        self.bias = np.zeros((1, output_size))

          ##        np.random.seed(seed)
##        # Inicialização He para pesos
##        limit = np.sqrt(6 / (input_size + output_size))
##        #self.weights = np.random.randn(input_size, output_size) * np.sqrt(1. / input_size)
##        # Em vez de uma inicialização muito pequena, use 0.1 ou 0.2
##        self.weights = np.random.randn(input_size, output_size) * 0.2 
##        self.bias = np.zeros((1, output_size))
##        #self.weights = np.random.uniform(-limit, limit, (input_size, output_size))
##        # O viés é uma linha (1, output_size) para broadcasting correto
##        #self.bias = np.zeros((1, output_size)) 
        
        # Variáveis para armazenar gradientes e input
        self.input = None
        self.d_weights = None
        self.d_bias = None

    def forward(self, x):
        self.input = x
        # Cálculo: X * W + b
        return np.dot(x, self.weights) + self.bias

    def backward(self, d_output):
        # 1. Gradiente do Viés (dE/db)
        # SOMA sobre o eixo do batch (axis=0), mantendo a dimensão de linha para update.
        # 🔑 Correção de shape para evitar o erro de broadcasting:
        self.d_bias = np.sum(d_output, axis=0, keepdims=True)
        
        # 2. Gradiente do Peso (dE/dW)
        self.d_weights = np.dot(self.input.T, d_output)
        
        # 3. Gradiente do Input (dE/dInput) para a camada anterior
        d_input = np.dot(d_output, self.weights.T)
        return d_input
    
    def update(self, learning_rate):
        """Atualiza os pesos e vieses usando os gradientes calculados."""
        self.weights -= learning_rate * self.d_weights
        self.bias -= learning_rate * self.d_bias

# ====================================================================
# 3. Função de Perda
# ====================================================================

class MSE:
    """Mean Squared Error (Erro Quadrático Médio)"""
    def loss(self, y_true, y_pred):
        # Calcula a média do quadrado das diferenças
        return np.mean(np.square(y_true - y_pred))

    def backward(self, y_true, y_pred):
        # Gradiente da perda em relação à saída (dL/dY_pred)
        return 2 * (y_pred - y_true) / y_true.size 

# ====================================================================
# 4. Perceptron Multicamadas (MLP)
# ====================================================================

class MLP:
    """Estrutura base do Perceptron Multicamadas"""
    def __init__(self, loss_fn=MSE()):
        self.layers = []
        self.loss_fn = loss_fn

    def add_layer(self, layer):
        """Adiciona uma camada (Dense, ReLU, Sigmoid, etc.) à rede."""
        self.layers.append(layer)

    def forward(self, X):
        """Propagação para Frente (para MLP clássica)."""
        output = X
        for layer in self.layers:
            output = layer.forward(output)
        return output

    def backward(self, y_true, y_pred):
        """Retropropagação (para MLP clássica)."""
        grad = self.loss_fn.backward(y_true, y_pred)
        
        for layer in reversed(self.layers):
            grad = layer.backward(grad)

    def update(self, learning_rate):
        """Atualiza os pesos de todas as camadas com gradientes calculados."""
        for layer in self.layers:
            # As camadas DenseLayer têm o método update
            if hasattr(layer, 'update'):
                layer.update(learning_rate)
            # Funções de ativação não têm parâmetros para atualizar, então são ignoradas.

    def train(self, X_train, y_train, epochs, learning_rate):
        """Loop de Treinamento Padrão da MLP."""
        for epoch in range(1, epochs + 1):
            # 1. Forward Pass
            y_pred = self.forward(X_train)
            
            # 2. Calcular Perda
            loss = self.loss_fn.loss(y_train, y_pred)
            
            # 3. Backward Pass
            self.backward(y_train, y_pred)
            
            # 4. Atualizar Parâmetros
            self.update(learning_rate)
            
            if epoch % 100 == 0:
                print(f"Época {epoch}/{epochs} - Perda: {loss:.6f}")
