import importlib
import platform

import torch


PACKAGES = (
    "numpy",
    "transformers",
    "datasets",
    "accelerate",
    "einops",
    "pytest",
    "tqdm",
)


def main() -> None:
    print(f"python: {platform.python_version()}")
    print(f"torch: {torch.__version__}")
    print(f"cuda_available: {torch.cuda.is_available()}")
    print(f"cuda_version: {torch.version.cuda}")

    for name in PACKAGES:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", "unknown")
        print(f"{name}: {version}")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available")

    print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"compute_capability: {torch.cuda.get_device_capability(0)}")
    properties = torch.cuda.get_device_properties(0)
    print(f"gpu_memory_gib: {properties.total_memory / 2**30:.1f}")

    x = torch.randn(1024, 1024, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print(f"gpu_matmul_ok: {tuple(y.shape)} ({y.dtype})")


if __name__ == "__main__":
    main()
