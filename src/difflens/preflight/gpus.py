"""Local CUDA and Apple Silicon MPS GPU detection for preflight."""

from __future__ import annotations

import importlib.util
import os
import platform
import re
import shutil
import subprocess
import sys

from difflens.schemas import GpuInfo, compute_usable_vram_gb


def _detect_cuda_via_torch() -> list[GpuInfo] | None:
    if sys.platform == "darwin":
        return []
    try:
        import torch  # type: ignore[import-not-found]
    except Exception:
        return None

    try:
        if not torch.cuda.is_available():
            return []
        gpus: list[GpuInfo] = []
        for idx in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(idx)
            try:
                free_b, total_b = torch.cuda.mem_get_info(idx)
            except Exception:
                total_b = int(getattr(props, "total_memory", 0))
                free_b = total_b
            total_gb = round(total_b / (1024**3), 2)
            free_gb = round(free_b / (1024**3), 2)
            used_gb = round(max(0.0, total_gb - free_gb), 2)
            gpus.append(
                GpuInfo(
                    index=idx,
                    name=str(getattr(props, "name", f"CUDA GPU {idx}")),
                    total_vram_gb=total_gb,
                    free_vram_gb=free_gb,
                    used_vram_gb=used_gb,
                    usable_vram_gb=compute_usable_vram_gb(free_gb),
                    backend="cuda",
                )
            )
        return gpus
    except Exception:
        return None


def _detect_cuda_via_nvidia_smi() -> list[GpuInfo]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        proc = subprocess.run(
            [
                exe,
                "--query-gpu=index,name,memory.total,memory.free,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: list[GpuInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 5:
                continue
            idx = int(parts[0])
            name = parts[1]
            total_gb = round(float(parts[2]) / 1024.0, 2)
            free_gb = round(float(parts[3]) / 1024.0, 2)
            used_gb = round(float(parts[4]) / 1024.0, 2)
            gpus.append(
                GpuInfo(
                    index=idx,
                    name=name,
                    total_vram_gb=total_gb,
                    free_vram_gb=free_gb,
                    used_vram_gb=used_gb,
                    usable_vram_gb=compute_usable_vram_gb(free_gb),
                    backend="cuda",
                )
            )
        return gpus
    except Exception:
        return []


def _estimate_macos_unified_memory_gb() -> tuple[float, float]:
    """Estimate (total_budget_gb, free_budget_gb) for Apple Silicon MPS."""
    total_ram_bytes = 0
    try:
        proc = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip().isdigit():
            total_ram_bytes = int(proc.stdout.strip())
    except Exception:
        pass

    if total_ram_bytes <= 0:
        try:
            total_ram_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            total_ram_bytes = 16 * (1024**3)

    total_ram_gb = total_ram_bytes / (1024**3)
    # macOS Metal/MPS recommended working set is typically ~75% of unified memory.
    mps_total_gb = round(total_ram_gb * 0.75, 2)

    free_ram_gb: float | None = None
    try:
        proc = subprocess.run(
            ["vm_stat"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            page_size = 16384
            first_line = proc.stdout.splitlines()[0]
            m_ps = re.search(r"page size of (\d+) bytes", first_line)
            if m_ps:
                page_size = int(m_ps.group(1))
            counts: dict[str, int] = {}
            for ln in proc.stdout.splitlines()[1:]:
                if ":" in ln:
                    k, v = ln.split(":", 1)
                    digits = v.strip().rstrip(".")
                    if digits.isdigit():
                        counts[k.strip()] = int(digits)
            avail_pages = (
                counts.get("Pages free", 0)
                + counts.get("Pages inactive", 0)
                + counts.get("Pages speculative", 0)
                + counts.get("Pages purgeable", 0)
            )
            free_ram_gb = (avail_pages * page_size) / (1024**3)
    except Exception:
        pass

    if free_ram_gb is None:
        mps_free_gb = round(mps_total_gb * 0.75, 2)
    else:
        mps_free_gb = round(min(mps_total_gb, max(0.0, free_ram_gb)), 2)

    return mps_total_gb, mps_free_gb


def _detect_mps_via_torch() -> list[GpuInfo]:
    if sys.platform != "darwin":
        return []

    torch = sys.modules.get("torch")
    if torch is None:
        # Avoid importing 500MB of PyTorch (1.3s+) just to report Apple Silicon MPS on startup or preflight.
        if platform.machine().lower() != "arm64" or importlib.util.find_spec("torch") is None:
            return []
        total_gb, vm_free_gb = _estimate_macos_unified_memory_gb()
        avail_gb = vm_free_gb
        try:
            import psutil

            ps_avail = float(psutil.virtual_memory().available) / (1024**3)
            avail_gb = max(vm_free_gb, ps_avail)
        except Exception:
            pass
        free_gb = round(min(total_gb, max(avail_gb, min(total_gb * 0.25, avail_gb + 1.5))), 2)
        used_gb = round(max(0.0, total_gb - free_gb), 2)
        return [
            GpuInfo(
                index=0,
                name="Apple Silicon (MPS)",
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                used_vram_gb=used_gb,
                usable_vram_gb=compute_usable_vram_gb(free_gb),
                backend="mps",
            )
        ]

    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            return []
        total_gb, vm_free_gb = _estimate_macos_unified_memory_gb()
        # Use Metal's recommended working set for total_gb, while keeping free_gb grounded
        # in actual OS available/reclaimable memory (capped at rec_gb - current_allocated).
        rec_fn = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
        alloc_fn = getattr(getattr(torch, "mps", None), "current_allocated_memory", None)
        avail_gb = vm_free_gb
        try:
            import psutil

            ps_avail = float(psutil.virtual_memory().available) / (1024**3)
            avail_gb = max(vm_free_gb, ps_avail)
        except Exception:
            pass
        if callable(rec_fn):
            try:
                rec_gb = round(float(rec_fn()) / (1024**3), 2)
                alloc_gb = round(float(alloc_fn()) / (1024**3), 2) if callable(alloc_fn) else 0.0
                if rec_gb > 0:
                    total_gb = rec_gb
                    headroom = max(0.0, rec_gb - alloc_gb)
                    # On macOS unified memory, allow modest reclaimable file-cache headroom
                    # without fabricating memory when OS availability is genuinely tight.
                    free_gb = round(min(headroom, max(avail_gb, min(headroom * 0.25, avail_gb + 1.5))), 2)
                else:
                    free_gb = round(min(total_gb, avail_gb), 2)
            except Exception:
                free_gb = round(min(total_gb, avail_gb), 2)
        else:
            free_gb = round(min(total_gb, avail_gb), 2)
        used_gb = round(max(0.0, total_gb - free_gb), 2)
        return [
            GpuInfo(
                index=0,
                name="Apple Silicon (MPS)",
                total_vram_gb=total_gb,
                free_vram_gb=free_gb,
                used_vram_gb=used_gb,
                usable_vram_gb=compute_usable_vram_gb(free_gb),
                backend="mps",
            )
        ]
    except Exception:
        return []


def detect_local_gpus() -> list[GpuInfo]:
    """Detect local CUDA GPUs (torch.cuda or nvidia-smi), Apple Silicon MPS, or CPU ([])."""
    pkg = sys.modules.get("difflens.preflight")
    cuda_torch_fn = getattr(pkg, "_detect_cuda_via_torch", _detect_cuda_via_torch)
    cuda_torch = cuda_torch_fn()
    if cuda_torch:
        return cuda_torch

    cuda_smi = _detect_cuda_via_nvidia_smi()
    if cuda_smi:
        return cuda_smi

    mps_gpus = _detect_mps_via_torch()
    if mps_gpus:
        return mps_gpus

    return []


def _usable_vram_gb(gpu: GpuInfo) -> float:
    """Leave max(10% of free VRAM, 1.5 GB) safety margin so we never OOM a busy GPU.

    On Apple Silicon MPS, `gpu.free_vram_gb` is estimated available/reclaimable unified RAM
    capped at Metal's recommended working set (~75% of unified RAM minus current MPS allocations),
    so subtracting this margin yields the safe usable slice of unified memory for DiffLens.
    """
    return compute_usable_vram_gb(gpu.free_vram_gb)
