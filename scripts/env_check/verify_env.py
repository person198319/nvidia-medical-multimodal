import torch
import monai
import tensorrt

print("PyTorch  :", torch.__version__)
print("CUDA     :", torch.version.cuda)
print("GPU      :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")
if torch.cuda.is_available():
    vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
    print(f"VRAM     : {vram:.1f} GB")
print("MONAI    :", monai.__version__)
print("TensorRT :", tensorrt.__version__)
print("OK")
