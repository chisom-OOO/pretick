"""DeepLOB (Zhang, Zohren & Roberts, 2019) written from the paper, in PyTorch.

Layer shapes follow the authors' public PyTorch notebook so that their released
weights load into it unchanged. This is the *reference* model: every tick it reads
the whole 100-row window. The streaming engine is tested against it.
"""
import torch
from torch import nn

WINDOW, LEVEL_COLS, CLASSES = 100, 40, 3


def _block(c_in, width_kernel, stride, act):
    layers = [nn.Conv2d(c_in, 32, (1, width_kernel), stride=(1, stride)), act(), nn.BatchNorm2d(32)]
    for _ in range(2):
        layers += [nn.Conv2d(32, 32, (4, 1)), act(), nn.BatchNorm2d(32)]
    return nn.Sequential(*layers)


class DeepLOB(nn.Module):
    def __init__(self, classes=CLASSES):
        super().__init__()
        leaky = lambda: nn.LeakyReLU(0.01)
        self.conv1 = _block(1, 2, 2, leaky)
        self.conv2 = _block(32, 2, 2, nn.Tanh)
        self.conv3 = _block(32, 10, 1, leaky)
        self.inp1 = nn.Sequential(nn.Conv2d(32, 64, 1), leaky(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (3, 1), padding=(1, 0)), leaky(), nn.BatchNorm2d(64))
        self.inp2 = nn.Sequential(nn.Conv2d(32, 64, 1), leaky(), nn.BatchNorm2d(64),
                                  nn.Conv2d(64, 64, (5, 1), padding=(2, 0)), leaky(), nn.BatchNorm2d(64))
        self.inp3 = nn.Sequential(nn.MaxPool2d((3, 1), stride=1, padding=(1, 0)),
                                  nn.Conv2d(32, 64, 1), leaky(), nn.BatchNorm2d(64))
        self.lstm = nn.LSTM(192, 64, batch_first=True)
        self.fc1 = nn.Linear(64, classes)

    def forward(self, x):
        """x: (batch, 1, 100, 40). Returns logits (batch, 3): down, flat, up."""
        x = self.conv3(self.conv2(self.conv1(x)))
        x = torch.cat((self.inp1(x), self.inp2(x), self.inp3(x)), dim=1)   # (B,192,82,1)
        x, _ = self.lstm(x.squeeze(3).transpose(1, 2))
        return self.fc1(x[:, -1])
