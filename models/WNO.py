import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

np.random.seed(1234)
torch.manual_seed(1234)

try:
    from pytorch_wavelets import DWT1D, IDWT1D
except ImportError:
    print("Instale pytorch_wavelets")


##############################################################
# Wavelet Convolution (CORRIGIDO)
##############################################################

class WaveConv1d(nn.Module):
    def __init__(self, in_channels, out_channels, level, size, wavelet='db4', mode='symmetric'):
        super(WaveConv1d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.level = level
        self.size = size
        self.wavelet = wavelet
        self.mode = mode

        self.dwt_ = DWT1D(wave=self.wavelet, J=self.level, mode=self.mode)

        # CORREÇÃO: Não inicializar weights aqui
        self.weights1 = None
        self.weights2 = None
        self.modes1 = None
        self.last_size = None  # Guarda o último tamanho usado

        self.scale = 1 / (in_channels * out_channels)

    def _initialize_weights(self, input_size, device):
        """Inicializa pesos dinamicamente baseado no tamanho real da entrada"""
        dummy = torch.randn(1, self.in_channels, input_size, device=device)
        mode_data, _ = self.dwt_(dummy)
        self.modes1 = mode_data.shape[-1]
        
        self.weights1 = nn.Parameter(
            self.scale * torch.rand(self.in_channels, self.out_channels, self.modes1, device=device)
        )
        self.weights2 = nn.Parameter(
            self.scale * torch.rand(self.in_channels, self.out_channels, self.modes1, device=device)
        )
        self.last_size = input_size

    def mul1d(self, input, weights):
        return torch.einsum("bix,iox->box", input, weights)

    def forward(self, x):
        current_size = x.shape[-1]
        
        # CORREÇÃO: Reinicializar se tamanho mudou
        if self.weights1 is None or self.last_size != current_size:
            self._initialize_weights(current_size, x.device)

        dwt = DWT1D(wave=self.wavelet, J=self.level, mode=self.mode).to(x.device)
        x_ft, x_coeff = dwt(x)

        # LOW PASS
        out_ft = self.mul1d(x_ft, self.weights1)

        # HIGH PASS
        out_coeff = []
        for i in range(len(x_coeff)):
            if i == len(x_coeff) - 1:
                out_coeff.append(self.mul1d(x_coeff[i], self.weights2))
            else:
                out_coeff.append(x_coeff[i])

        idwt = IDWT1D(wave=self.wavelet, mode=self.mode).to(x.device)
        x = idwt((out_ft, out_coeff))

        return x


##############################################################
# WNO (SEM MUDANÇAS)
##############################################################

class WNO1d(nn.Module):
    def __init__(self, width, level, layers, size, wavelet,
                 in_channel, grid_range, padding=0, debug=False):
        super(WNO1d, self).__init__()

        self.level = level
        self.width = width
        self.layers = layers
        self.size = size
        self.wavelet = wavelet
        self.in_channel = in_channel
        self.grid_range = grid_range
        self.padding = padding
        self.debug = debug

        self.conv = nn.ModuleList()
        self.w = nn.ModuleList()

        self.fc0 = nn.Linear(self.in_channel + 1, self.width)

        for _ in range(self.layers):
            self.conv.append(
                WaveConv1d(self.width, self.width, self.level, self.size, self.wavelet)
            )
            self.w.append(nn.Conv1d(self.width, self.width, 1))

        self.fc1 = nn.Linear(self.width, 128)
        self.fc2 = nn.Linear(128, 1)

        print("FC0 ESPERA:", self.fc0.weight.shape)

    def forward(self, x):

        if x.dim() == 4:
            if self.debug:
                print("Corrigindo 4D -> 3D")
            x = x.squeeze(2)

        if self.debug:
            print("INPUT:", x.shape)

        grid = self.get_grid(x.shape, x.device)

        if self.debug:
            print("GRID:", grid.shape)

        x = torch.cat((x, grid), dim=-1)

        if self.debug:
            print("APÓS CONCAT:", x.shape)

        x = self.fc0(x)

        x = x.permute(0, 2, 1)

        if self.padding != 0:
            x = F.pad(x, [0, self.padding])

        for i, (convl, wl) in enumerate(zip(self.conv, self.w)):

            x = x + convl(x)

            if i != self.layers - 1:
                x = F.gelu(x)

        if self.padding != 0:
            x = x[..., :-self.padding]

        x = x.permute(0, 2, 1)

        x = F.gelu(self.fc1(x))
        x = self.fc2(x)

        if self.debug:
            print("SAÍDA:", x.shape)

        return x

    def get_grid(self, shape, device):
        batchsize, size_x = shape[0], shape[1]

        gridx = torch.linspace(0, self.grid_range, size_x, dtype=torch.float)
        gridx = gridx.reshape(1, size_x, 1).repeat(batchsize, 1, 1)

        return gridx.to(device)


##############################################################
# TESTE
##############################################################

if __name__ == "__main__":

    model = WNO1d(
        width=32,
        level=3,
        layers=4,
        size=256,
        wavelet='db4',
        in_channel=3,
        grid_range=1.0,
        debug=True
    )

    x = torch.randn(32, 256, 3)
    out = model(x)
    print("Output normal:", out.shape)

    x_forc = torch.randn(32, 256, 1, 3)
    out_forc = model(x_forc)
    print("Output FORC:", out_forc.shape)
