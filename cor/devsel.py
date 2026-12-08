import torch
try:
    import intel_extension_for_pytorch  # noqa
except Exception:
    pass
_DEV = 'xpu' if hasattr(torch,'xpu') and torch.xpu.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
