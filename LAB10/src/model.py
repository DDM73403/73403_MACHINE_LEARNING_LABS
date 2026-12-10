import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """Same architecture as Lab 7/8. Baseline: c=(32,64,128), h=768."""
    def __init__(self, c=(32, 64, 128), h=768):
        super().__init__()
        self.conv1 = nn.Conv2d(1, c[0], 3, padding=1)
        self.conv2 = nn.Conv2d(c[0], c[1], 3, padding=1)
        self.conv3 = nn.Conv2d(c[1], c[2], 3, padding=1)
        self.fc1 = nn.Linear(c[2] * 9, h)   # 28 -> 14 -> 7 -> 3
        self.fc2 = nn.Linear(h, 10)

    def forward(self, x):
        for conv in (self.conv1, self.conv2, self.conv3):
            x = F.max_pool2d(F.relu(conv(x)), 2)
        return self.fc2(F.relu(self.fc1(x.flatten(1))))


def load_model(path: str) -> nn.Module:
    ck = torch.load(path, map_location="cpu")
    if isinstance(ck, dict) and "state" in ck:      # Lab 7 format
        model = CNN(tuple(ck.get("c", (32, 64, 128))), ck.get("h", 768))
        model.load_state_dict(ck["state"])
    else:                                           # plain state_dict (your file)
        model = CNN()
        model.load_state_dict(ck)
    model.eval()
    return model