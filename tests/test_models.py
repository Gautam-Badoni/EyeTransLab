import importlib.util
import unittest

HAS_TORCH = all(importlib.util.find_spec(p) is not None for p in ("torch", "torchvision", "timm"))


@unittest.skipUnless(HAS_TORCH, "Requires PyTorch, torchvision and timm")
class ModelSmokeTests(unittest.TestCase):
    def test_cbam_shape_and_gradients(self):
        import torch
        from src.models_cbam import CBAM
        x = torch.randn(2, 16, 8, 8, requires_grad=True)
        y = CBAM(16)(x)
        self.assertEqual(tuple(y.shape), tuple(x.shape))
        y.mean().backward()
        self.assertTrue(bool(torch.isfinite(x.grad).all()))

    def test_timm_builder_offline_forward(self):
        import torch
        from src.models import build_model
        cfg = {"models": {"smoke": "resnet18"}, "pretrained": False}
        model, _ = build_model("smoke", cfg, 4)
        model.eval()
        with torch.no_grad():
            y = model(torch.randn(1, 3, 64, 64))
        self.assertEqual(tuple(y.shape), (1, 4))
