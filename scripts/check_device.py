import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

try:
    import torch_directml
    dml = torch_directml.device()
    a = torch.tensor([1.0, 2.0]).to(dml)
    b = torch.tensor([3.0, 4.0]).to(dml)
    print("DirectML device:", dml)
    print("DirectML test result:", (a + b).cpu().tolist())
    x = torch.randn(2, 3, 224, 224).to(dml)
    conv = torch.nn.Conv2d(3, 8, kernel_size=3, padding=1).to(dml)
    y = conv(x)
    loss = y.mean()
    loss.backward()
    print("DirectML forward/backward: PASS", tuple(y.shape))
except Exception as e:
    print("DirectML test FAILED:", repr(e))
    raise
