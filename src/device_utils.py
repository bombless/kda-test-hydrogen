"""Device selection and execution helpers with priority: TPU (v5e-1) > CUDA GPU > CPU."""

from __future__ import annotations

import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _load_xla_modules():
    """Import torch_xla modules lazily; return (torch_xla, xm, xr) or None."""
    try:
        import torch_xla
        import torch_xla.core.xla_model as xm
    except ImportError:
        return None

    try:
        import torch_xla.runtime as xr
    except ImportError:
        xr = None
    return torch_xla, xm, xr


def is_xla_device(device: torch.device) -> bool:
    """Return True when the given device is a PyTorch/XLA device."""
    return device.type == "xla"


def _try_get_native_tpu_device() -> torch.device | None:
    """Return a native TorchTPU device (type='tpu') if available, otherwise None."""
    try:
        import torch_tpu  # noqa: F401
    except ImportError:
        pass

    tpu_mod = getattr(torch, "tpu", None)
    if tpu_mod is None or not hasattr(tpu_mod, "is_available"):
        return None
    try:
        if tpu_mod.is_available():
            return torch.device("tpu")
    except Exception:
        return None
    return None


def _try_get_xla_tpu_device() -> torch.device | None:
    """Return an XLA TPU device (type='xla') if TPU hardware is available, otherwise None."""
    mods = _load_xla_modules()
    if mods is None:
        return None
    torch_xla, xm, xr = mods

    try:
        tpu_devices = xm.get_xla_supported_devices("TPU")
        if not tpu_devices:
            return None

        if xr is not None:
            runtime_type = xr.device_type()
            if runtime_type and runtime_type != "TPU":
                return None

        return torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
    except Exception:
        return None


def get_device() -> torch.device:
    """Select compute device in priority order: TPU (v5e-1) > CUDA GPU > CPU."""
    native_tpu = _try_get_native_tpu_device()
    if native_tpu is not None:
        return native_tpu
    xla_tpu = _try_get_xla_tpu_device()
    if xla_tpu is not None:
        return xla_tpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def describe_device(device: torch.device) -> str:
    """Return a human-readable description of the active compute device."""
    if device.type == "tpu":
        details: list[str] = ["TorchTPU"]
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "get_device_name"):
            try:
                name = tpu_mod.get_device_name(device)
                if name:
                    details.append(str(name))
            except Exception:
                pass
        accel_env = os.environ.get("TPU_ACCELERATOR_TYPE") or os.environ.get("ACCELERATOR_TYPE")
        if accel_env:
            details.append(accel_env)
        return f"{device} ({', '.join(details)})"

    if device.type == "xla":
        mods = _load_xla_modules()
        details = ["TPU/XLA"]
        if mods is not None:
            _, xm, _ = mods
            try:
                real = xm.xla_real_devices([str(device)])
                if real:
                    details.append(str(real[0]))
            except Exception:
                pass
        accel_env = os.environ.get("TPU_ACCELERATOR_TYPE") or os.environ.get("ACCELERATOR_TYPE")
        if accel_env:
            details.append(accel_env)
        return f"{device} ({', '.join(details)})"

    if device.type == "cuda":
        try:
            name = torch.cuda.get_device_name(device)
            return f"{device} ({name})"
        except Exception:
            return str(device)

    return str(device)


def mark_step(device: torch.device) -> None:
    """Flush pending lazy-tensor graph execution on XLA/TPU devices."""
    if device.type != "xla":
        return
    mods = _load_xla_modules()
    if mods is None:
        return
    torch_xla, xm, _ = mods
    if hasattr(torch_xla, "sync"):
        torch_xla.sync()
    else:
        xm.mark_step()


def optimizer_step(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    """Perform an optimizer step, handling XLA/TPU barrier semantics."""
    if device.type == "xla":
        mods = _load_xla_modules()
        if mods is not None:
            _, xm, _ = mods
            xm.optimizer_step(optimizer, barrier=True)
            return
    optimizer.step()


def synchronize(device: torch.device) -> None:
    """Wait for all queued device operations to complete (for accurate timing)."""
    if device.type == "tpu":
        tpu_mod = getattr(torch, "tpu", None)
        if tpu_mod is not None and hasattr(tpu_mod, "synchronize"):
            tpu_mod.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xla":
        mods = _load_xla_modules()
        if mods is not None:
            torch_xla, xm, _ = mods
            if hasattr(torch_xla, "sync"):
                torch_xla.sync(wait=True)
            else:
                xm.mark_step()
                xm.wait_device_ops()
