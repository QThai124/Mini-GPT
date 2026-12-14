"""Explicit backend policy and runtime provenance for reproducible training."""

import os
import platform

import numpy as np
import torch


def prepare_cuda_environment():
    """Set workspace policy before CUDA use; never resize live BLAS workspaces."""
    workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if workspace is None:
        if torch.cuda.is_initialized():
            raise RuntimeError(
                "CUDA is already initialized without CUBLAS_WORKSPACE_CONFIG. "
                "Restart this process with CUBLAS_WORKSPACE_CONFIG=:4096:8 set "
                "before any CUDA work; changing it now can invalidate BLAS workspaces."
            )
        workspace = ":4096:8"
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = workspace
    return workspace


def configure_runtime(config, model, device):
    if device.type == "cuda":
        if config.cudnn_enabled and any(isinstance(layer, torch.nn.LSTM) for layer in model.modules()):
            raise ValueError("cuDNN LSTM dropout cannot guarantee exact resume; set cudnn_enabled=false")
        workspace = prepare_cuda_environment()
        if config.deterministic and workspace not in (":4096:8", ":16:8"):
            raise ValueError("Deterministic CUDA requires CUBLAS_WORKSPACE_CONFIG=:4096:8 or :16:8")
    torch.use_deterministic_algorithms(config.deterministic)
    torch.backends.cuda.matmul.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.allow_tf32 = config.allow_tf32
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = config.deterministic
    torch.backends.cudnn.enabled = config.cudnn_enabled


def runtime_provenance(device, precision):
    cuda = device.type == "cuda"
    return {
        "schema": 2,
        "device": str(device),
        "precision": precision,
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "threads": torch.get_num_threads(),
        "interop_threads": torch.get_num_interop_threads(),
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "matmul_precision": torch.get_float32_matmul_precision(),
        "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        "cudnn_tf32": torch.backends.cudnn.allow_tf32,
        "cudnn_enabled": torch.backends.cudnn.enabled,
        "cudnn_deterministic": torch.backends.cudnn.deterministic,
        "cudnn_benchmark": torch.backends.cudnn.benchmark,
        "cuda": torch.version.cuda if cuda else None,
        "cudnn_version": torch.backends.cudnn.version() if cuda else None,
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG") if cuda else None,
        "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "gpu_capability": list(torch.cuda.get_device_capability(device)) if cuda else None,
        "visible_gpus": torch.cuda.device_count() if cuda else 0,
    }
