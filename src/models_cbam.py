import torch
from torch import nn
import timm


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        attn = self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x))
        return x * self.sigmoid(attn)


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        if kernel_size not in (3, 7):
            raise ValueError("SpatialAttention kernel_size must be 3 or 7.")
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_map = torch.mean(x, dim=1, keepdim=True)
        max_map = torch.max(x, dim=1, keepdim=True)[0]
        attn = self.sigmoid(self.conv(torch.cat([avg_map, max_map], dim=1)))
        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel=7):
        super().__init__()
        self.channel_attention = ChannelAttention(channels, reduction)
        self.spatial_attention = SpatialAttention(spatial_kernel)

    def forward(self, x):
        x = self.channel_attention(x)
        return self.spatial_attention(x)


class ConvNeXtCBAM(nn.Module):
    """
    ConvNeXt-Tiny feature extractor -> CBAM -> global average pooling -> classifier.
    `backbone` is created without a classification head so CBAM receives a
    [batch, channels, height, width] feature map.
    """
    def __init__(self, model_name, num_classes, pretrained=True, dropout=0.30,
                 reduction=16, spatial_kernel=7):
        super().__init__()
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool=""
        )
        channels = self.backbone.num_features
        self.cbam = CBAM(channels, reduction, spatial_kernel)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(channels, num_classes)

    def forward(self, x):
        x = self.backbone.forward_features(x)
        x = self.cbam(x)
        x = self.pool(x).flatten(1)
        x = self.dropout(x)
        return self.classifier(x)


def build_model(model_key, cfg, num_classes):
    if model_key != "convnext_cbam":
        raise ValueError(f"Unsupported model key: {model_key}")
    model_name = cfg["models"]["convnext_cbam"]
    model = ConvNeXtCBAM(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=cfg.get("pretrained", True),
        dropout=cfg.get("dropout", 0.30),
        reduction=cfg.get("cbam_reduction", 16),
        spatial_kernel=cfg.get("cbam_spatial_kernel", 7),
    )
    return model, model_name + "+CBAM"


def load_exp2_backbone_weights(model, checkpoint_path):
    """
    Transfer only matching ConvNeXt backbone tensors from Experiment 2.
    CBAM and the new classifier are intentionally initialized from scratch.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state", checkpoint.get("model_state_dict", checkpoint))
    target = model.backbone.state_dict()
    matched = {}
    for key, value in state.items():
        if key in target and target[key].shape == value.shape:
            matched[key] = value
    if not matched:
        raise RuntimeError(
            "No matching backbone weights were found in the Experiment 2 checkpoint. "
            "Check that it was trained with the same timm ConvNeXt-Tiny architecture."
        )
    missing, unexpected = model.backbone.load_state_dict(matched, strict=False)
    print(f"Transferred {len(matched)}/{len(target)} backbone tensors from Experiment 2.")
    print(f"Backbone tensors still missing (normally none): {len(missing)}")
    return checkpoint
