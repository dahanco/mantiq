"""Manual memory-tier allocation (the Models page's Memory Tiering mode, GET /metrics' echo): a user's
VRAM and RAM targets in GB, safety-clamped against the machine, translated into the flags/env each
engine lane already accepts - so --calibrate's auto split and a manual split never fight.

The translation is deliberately through the engines' own sizing knobs, not a new engine flag:
- GLM / Qwen (mntq): the expert pool is sized from free VRAM less `--vram-reserve-mib`, so a VRAM
  ceiling becomes a reserve (total - target, never below the 300 MiB manual floor), `--expert-cache
  auto` sizes the pool to it, and STRATA_SERVE_FREE_FLOOR_MIB raises the autosizer's reserve cap to
  the same value (its native-pack path otherwise clamps the reserve to [300, 350] MiB).  The RAM tier
  is capped by MNTQ_EXPERT_RAM_GB, which expert_source honours on both lanes.
- DeepSeek (mntq-ds4): `--reserve-mib` the same way, and `--ssd-cache <GB>` is its RAM expert store.
- MiniMax (mntq-mm3): `--reserve-gb`; it sizes its pinned RAM pool from free RAM itself (no GB knob),
  so a RAM target is stored and shown but not translated there.

Clamping: a target never exceeds 96% of the physical tier, and VRAM never goes below a known
static-weights + KV floor (or 0.5 GB when that floor is not known).  Whatever of the model then does
not fit in VRAM or RAM stays on the SSD in place - the remainder preview() reports.
"""
from __future__ import annotations

import os

MIN_RESERVE_MIB = 300            # the manual mode's Windows VRAM floor (server.py's auto floor is 500)
MAX_SHARE = 0.96                 # never target more than this share of a physical tier
GIB = 2**30

FAMILIES = ("glm", "qwen", "deepseek", "minimax")


def _f(v):
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def ram_total_gb():
    """This machine's total RAM in GB (psutil, else the telemetry fallback's total), or None."""
    try:
        import psutil
        return psutil.virtual_memory().total / GIB
    except Exception:  # noqa: BLE001 - psutil is optional; the OS fallback below may still answer
        pass
    try:
        from serve.telemetry import _CpuRamFallback
        _used, total = _CpuRamFallback.ram()
        return total / GIB if total else None
    except Exception:  # noqa: BLE001 - unknown RAM: targets then clamp only at their own sanity bounds
        return None


def clamp_targets(vram_gb, ram_gb, vram_total_gb=None, ram_total_gb_v=None,
                  static_gb=None, kv_gb=None):
    """The requested targets made safe: floats (GB), each clamped to [floor, 96% of its tier] where
    the tier's total is known.  `vram_total_gb` is the selected GPUs' VRAM summed.  Returns a dict
    with the clamped targets, the reserve they imply, and what was clamped (for the page's preview).
    A target of None (not given) stays None."""
    out = {"vram_gb": _f(vram_gb), "ram_gb": _f(ram_gb), "clamped": []}
    lo_vram = 0.5
    if static_gb is not None:
        lo_vram = max(lo_vram, float(static_gb) + float(kv_gb or 0.0))
    if out["vram_gb"] is not None:
        hi = MAX_SHARE * vram_total_gb if vram_total_gb else None
        v = out["vram_gb"]
        v = max(lo_vram, v)
        if hi is not None:
            v = min(hi, v)
        if v != out["vram_gb"]:
            out["clamped"].append("vram")
        out["vram_gb"] = round(v, 3)
    if out["ram_gb"] is not None:
        hi = MAX_SHARE * ram_total_gb_v if ram_total_gb_v else None
        v = max(0.0, out["ram_gb"])
        if hi is not None:
            v = min(hi, v)
        if v != out["ram_gb"]:
            out["clamped"].append("ram")
        out["ram_gb"] = round(v, 3)
    if out["vram_gb"] is not None and vram_total_gb:
        out["reserve_mib"] = max(MIN_RESERVE_MIB, round((vram_total_gb - out["vram_gb"]) * 1024))
    else:
        out["reserve_mib"] = None
    out["reserve_gb"] = round(out["reserve_mib"] / 1024, 3) if out["reserve_mib"] else None
    return out


def preview(model_gb, vram_gb, ram_gb, static_gb=None, kv_gb=None, ram_resident_gb=None):
    """The SSD remainder a manual split leaves: model - VRAM weights - RAM weights.  The VRAM target
    is a ceiling for everything on the card, so its weights are the target less the KV cache and a
    300 MiB reserve for the driver - but never less than the static weights themselves.  The RAM
    weights are the target capped by `ram_resident_gb` (the experts there actually are - a 12 GB
    target over a 6.9 GB arena holds 6.9 GB of them).  None where the model size is not known."""
    if model_gb is None or vram_gb is None:
        return None
    weights = max(float(static_gb or 0.0), vram_gb - float(kv_gb or 0.0) - MIN_RESERVE_MIB / 1024)
    weights = min(weights, vram_gb)
    ram_w = float(ram_gb or 0.0) if ram_resident_gb is None else min(float(ram_gb or 0.0), float(ram_resident_gb))
    ssd = max(0.0, model_gb - weights - ram_w)
    return {"ssd_gb": round(ssd, 2), "ssd_pct": round(100.0 * ssd / model_gb, 1) if model_gb else None,
            "vram_weights_gb": round(weights, 2)}


def manual_flags(family, clamped):
    """(args to set {flag: value}, env to set {name: value}, flags to drop) for one family from
    clamp_targets' output.  An unset target (None) writes nothing for its tier."""
    args, env, drop = {}, {}, []
    reserve_mib, reserve_gb, ram = clamped.get("reserve_mib"), clamped.get("reserve_gb"), clamped.get("ram_gb")
    if family in ("glm", "qwen"):
        if reserve_mib is not None:
            args["--vram-reserve-mib"] = str(reserve_mib)
            args["--expert-cache"] = "auto"        # (the reserve sizes the pool; an exact N would override it)
            env["STRATA_SERVE_FREE_FLOOR_MIB"] = str(reserve_mib)
        if ram is not None:
            env["MNTQ_EXPERT_RAM_GB"] = f"{ram:g}"
    elif family == "deepseek":
        if reserve_mib is not None:
            args["--reserve-mib"] = str(reserve_mib)
        if ram is not None:
            args["--ssd-cache"] = f"{ram:g}" if ram > 0 else "off"
    elif family == "minimax":
        if reserve_gb is not None:
            args["--reserve-gb"] = f"{reserve_gb:g}"
        # (its pinned RAM pool has no GB knob: the target is stored and shown, not translated)
    return args, env, drop


def is_manual(cfg) -> bool:
    return str((cfg or {}).get("tier_mode") or "") == "manual"


def clamped_for_cfg(cfg, vram_total_gb=None, ram_total_gb_v=None, static_gb=None, kv_gb=None):
    """clamp_targets for a config's stored manual targets (None values outside manual mode)."""
    if not is_manual(cfg):
        return {"vram_gb": None, "ram_gb": None, "reserve_mib": None, "reserve_gb": None, "clamped": []}
    return clamp_targets(cfg.get("manual_vram_target_gb"), cfg.get("manual_ram_target_gb"),
                         vram_total_gb, ram_total_gb_v, static_gb, kv_gb)
