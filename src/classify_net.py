# small resnet for 32x32 grayscale inputs
import torch.nn as nn, torch.nn.functional as F

def block(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.GELU(),
                         nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout))

class Res(nn.Module):
    def __init__(s, cin, cout, stride):
        super().__init__(); s.b = block(cin, cout, stride)
        s.sc = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
    def forward(s, x): return F.gelu(s.b(x) + s.sc(x))

def make_net(n_out):
    return nn.Sequential(nn.Conv2d(1, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
                         Res(64, 64, 1), Res(64, 64, 1), Res(64, 128, 2), Res(128, 128, 1),
                         Res(128, 256, 2), Res(256, 256, 1), Res(256, 512, 2), Res(512, 512, 1),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(512, n_out))
