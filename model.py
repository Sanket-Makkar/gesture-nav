import torch
import torch.nn as nn
import torch.nn.functional as F

INPUT_DIM = 63
HIDDEN_DIM = 32
WINDOW_SIZE = 120

CLASSES = [
    "No Gesture", "Swipe Left", "Swipe Right",
    "Open Twice", "Grab", "Swipe Up", "Swipe Down"
]


class CausalConv1d(nn.Conv1d):
    def forward(self, x):
        padding = (self.kernel_size[0] - 1) * self.dilation[0]
        return super().forward(F.pad(x, (padding, 0)))


class GestureCNN(nn.Module):
    def __init__(self, input_dim=INPUT_DIM,
                 hidden_dim=HIDDEN_DIM, num_classes=len(CLASSES)):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU()
        )
        self.temporal = nn.Sequential(
            CausalConv1d(hidden_dim, hidden_dim, 5),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, 3, dilation=2),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, 3, dilation=4),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, 3, dilation=8),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, 3, dilation=16),
            nn.ReLU(),
            CausalConv1d(hidden_dim, hidden_dim, 3, dilation=32),
            nn.ReLU()
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        x = self.projection(x)
        x = self.temporal(x.transpose(1, 2))
        return self.classifier(x[:, :, -1])


def get_model(**kwargs):
    return GestureCNN(**kwargs)


def load_model(weights_path=None, device="cpu"):
    if weights_path is None:
        return get_model().to(device).eval()

    state = torch.load(weights_path, map_location="cpu", weights_only=True)
    for key in ("model_state_dict", "state_dict", "model", "weights"):
        if isinstance(state, dict) and isinstance(state.get(key), dict):
            state = state[key]
            break

    state = {k.removeprefix("module."): v for k, v in state.items()}
    hidden_dim = state["projection.0.weight"].shape[0]
    model = get_model(hidden_dim=hidden_dim)
    model.load_state_dict(state)
    return model.to(device).eval()
