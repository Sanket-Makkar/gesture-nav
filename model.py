import torch
from torch import nn
from torch.nn import functional as F

INPUT_DIM = 63
HIDDEN_DIM = 32
WINDOW_SIZE = 120
CLASSES = ["No Gesture", "Swipe Left", "Swipe Right", "Open Twice",
           "Grab", "Swipe Up", "Swipe Down"]


class CausalConv1d(nn.Conv1d):
    def forward(self, x):
        left_pad = self.dilation[0] * (self.kernel_size[0] - 1)
        return super().forward(F.pad(x, (left_pad, 0)))


class GestureCNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM, hidden_dim=HIDDEN_DIM,
                 num_classes=len(CLASSES)):
        super().__init__()
        self.projection = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        layers = [CausalConv1d(hidden_dim, hidden_dim, 5), nn.ReLU()]
        for dilation in (2, 4, 8, 16, 32):
            layers.extend((CausalConv1d(hidden_dim, hidden_dim, 3,
                                       dilation=dilation), nn.ReLU()))
        self.temporal = nn.Sequential(*layers)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        features = self.projection(x).transpose(1, 2)
        return self.classifier(self.temporal(features)[:, :, -1])


def get_model(**kwargs):
    # Used by the training notebook.
    return GestureCNN(**kwargs)


def load_model(weights_path, device="cpu"):
    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    # Preserve compatibility with plain checkpoints trained at another width.
    model = get_model(hidden_dim=state["projection.0.weight"].shape[0])
    model.load_state_dict(state)
    return model.to(device).eval()
