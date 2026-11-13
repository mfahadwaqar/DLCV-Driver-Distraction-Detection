"""One encoder reused for cabin, eye and face views; missing cues stay unknown."""

from torch import nn

from src.models.baseline import build_baseline

HEAD_SIZES = {"distraction": 5, "eye_state": 2, "yawning": 2}


class SharedDriverCNN(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        self.encoder = build_baseline(2, pretrained, "efficientnet_b0")
        width = self.encoder.classifier[-1].in_features
        self.encoder.classifier = nn.Identity()
        self.distraction = nn.Linear(width, HEAD_SIZES["distraction"])
        self.drowsiness_cues = nn.ModuleDict(
            {name: nn.Linear(width, HEAD_SIZES[name]) for name in ("eye_state", "yawning")}
        )

    def forward(self, images):
        features = self.encoder(images)
        return {"distraction": self.distraction(features)} | {
            name: head(features) for name, head in self.drowsiness_cues.items()
        }

    def train(self, mode=True):
        super().train(mode)
        # Mixed input domains must not overwrite ImageNet running statistics.
        for module in self.encoder.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                module.eval()
        return self
