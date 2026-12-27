"""The Monitor's "Model Tiering & Memory Fill" figures (serve/server.py's GET /metrics: memory_tiers).

Everything here is joined up from readings the server already holds - the engine's INFO facts (expert
slots and the expert tiers' GB at load), its live STAT lines (slots in use, the tiers' GB, experts a
token read from RAM / the SSD), the GPU map (what each part of VRAM holds), and the hardware sampler
(system RAM, VRAM totals, the disk read rate) - so the C++ decode loop is untouched and this costs one
small dict per /metrics poll.  Anything unreadable stays None: the widget then shows a dash (or, with
no model loaded, its idle state) instead of a made-up number.  GB the engines report are decimal on
some lanes and binary on others; they are treated as GiB here, as the dashboard's gb() does everywhere.
"""
from __future__ import annotations

GIB = 2**30
FRESH_S = 30.0            # a STAT reading older than this is the last answer's, not live (as the Monitor reads it)


def _num(d, *keys):
    """The first of `keys` in `d` that is a real number, else None (bools excluded: they are not readings)."""
    for k in keys:
        v = (d or {}).get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return v
    return None


def _bytes(gb):
    return int(round(gb * GIB)) if gb is not None else None


def _pct(part, whole):
    return round(100.0 * part / whole, 1) if part is not None and whole else None


def build(engine_info, stat, gpu_map, hardware, model_bytes, loaded, now):
    """The memory_tiers block: each tier's fill against its own capacity, the model's weight split
    across VRAM / RAM / SSD, and the expert cache's slot occupancy.  `gpu_map`: serve/gpu_map.py's
    view ([] or None without VRAM lines); `hardware`: the sampler's current readings; `model_bytes`:
    the model file's size (all shards), or None."""
    eng, hw = engine_info or {}, hardware or {}
    fresh = bool(stat) and stat.get("time") is not None and now - stat["time"] <= FRESH_S

    # VRAM: the GPU map's parts when the engine reports them (static weights, KV cache, the expert
    # pool are its own words), else the sampler's whole-card memory.
    vram = {"used_bytes": None, "total_bytes": None, "pct": None,
            "static_bytes": None, "kv_bytes": None, "expert_cache_bytes": None, "other_bytes": None}
    parts_total = {}
    if gpu_map:
        for g in gpu_map:
            for k, v in (g.get("parts") or {}).items():
                parts_total[k] = parts_total.get(k, 0) + (v or 0)
        vram["total_bytes"] = sum(g.get("total") or 0 for g in gpu_map) or None
        vram["used_bytes"] = (sum((g.get("total") or 0) - (g.get("free") or 0) for g in gpu_map)
                              if vram["total_bytes"] else None)
        vram["static_bytes"] = parts_total.get("weights") or 0
        vram["kv_bytes"] = parts_total.get("kv") or 0
        vram["expert_cache_bytes"] = (parts_total.get("pool") or 0) + (parts_total.get("helper") or 0)
        if vram["used_bytes"] is not None:
            known = vram["static_bytes"] + vram["kv_bytes"] + vram["expert_cache_bytes"]
            vram["other_bytes"] = max(0, vram["used_bytes"] - known)
    if vram["total_bytes"] is None:
        vram["used_bytes"] = _num(hw, "gpu_mem_used")
        vram["total_bytes"] = _num(hw, "gpu_mem_total")
    if vram["expert_cache_bytes"] is None:
        vram["expert_cache_bytes"] = _bytes(_num(stat, "vram_gb"))
        if vram["expert_cache_bytes"] is None:
            vram["expert_cache_bytes"] = _bytes(_num(eng, "vram_gb"))
    if vram["static_bytes"] is None:        # (a lane with no GPU map: its static weights from the start log)
        vram["static_bytes"] = _bytes(_num(eng, "static_gb"))
    vram["pct"] = _pct(vram["used_bytes"], vram["total_bytes"])

    # Expert cache slots: in use from the live STAT lines, capacity from STAT or the INFO facts.
    slots = {"used": _num(stat, "vram_used"), "total": _num(eng, "vram_slots", "expert_slots")}
    if slots["total"] is None and stat:
        slots["total"] = _num(stat, "vram_slots")
    if slots["total"] is None and gpu_map:
        slots["total"] = sum(g.get("slots") or 0 for g in gpu_map) or None
    if slots["used"] is not None:
        slots["used"] = int(slots["used"])
    if slots["total"] is not None:
        slots["total"] = int(slots["total"])
    slots["pct"] = _pct(slots["used"], slots["total"])

    # System RAM: the model tier's own allocation (the experts' RAM tier plus a streamed KV cache's
    # pinned RAM) against the machine's RAM; the experts resident there are the RAM tier's slots.
    ram_expert_bytes = _bytes(_num(stat, "ram_gb"))
    if ram_expert_bytes is None:
        ram_expert_bytes = _bytes(_num(eng, "ram_gb"))
    kv_ram_bytes = sum(g.get("kv_ram") or 0 for g in gpu_map or []) or None
    tier_parts = [b for b in (ram_expert_bytes, kv_ram_bytes) if b is not None]
    ram = {"tier_bytes": sum(tier_parts) if tier_parts else None,
           "expert_bytes": ram_expert_bytes, "kv_bytes": kv_ram_bytes,
           "system_used_bytes": _num(hw, "ram_used"), "system_total_bytes": _num(hw, "ram_total"),
           "tier_pct_of_system": None, "system_pct": None,
           "experts_resident": int(_num(stat, "ram_used")) if _num(stat, "ram_used") is not None else None,
           "slots_total": int(_num(stat, "ram_slots")) if _num(stat, "ram_slots") is not None
                          else (int(_num(eng, "ram_slots")) if _num(eng, "ram_slots") is not None else None),
           "serve_share": None}
    ram["tier_pct_of_system"] = _pct(ram["tier_bytes"], ram["system_total_bytes"])
    ram["system_pct"] = _pct(ram["system_used_bytes"], ram["system_total_bytes"])
    fetch, disk_tok = _num(stat, "ram_fetch"), _num(stat, "disk")
    if fetch is not None and disk_tok is not None and fetch + disk_tok > 0:
        ram["serve_share"] = round(fetch / (fetch + disk_tok), 4)   # (the non-VRAM experts RAM served)

    # The model's weight split.  The engines report the trio themselves (their disk figure already
    # the remainder: total - VRAM experts - RAM experts); without it, the model file's size minus
    # the known resident parts (the static weights included when the GPU map names them).
    vram_gb, ram_gb, disk_gb = _num(stat, "vram_gb"), _num(stat, "ram_gb"), _num(stat, "disk_gb")
    if vram_gb is None:
        vram_gb = _num(eng, "vram_gb")
    if ram_gb is None:
        ram_gb = _num(eng, "ram_gb")
    distribution = None
    if vram_gb is not None and ram_gb is not None and disk_gb is not None:
        vb, rb, db = _bytes(vram_gb), _bytes(ram_gb), _bytes(disk_gb)
        distribution = {"basis": "engine", "total_bytes": vb + rb + db,
                        "vram_bytes": vb, "ram_bytes": rb, "ssd_bytes": db}
    elif model_bytes and vram_gb is not None and ram_gb is not None:
        vb, rb = _bytes(vram_gb), _bytes(ram_gb)
        static = vram["static_bytes"] or 0
        # (the arena lane's ram_gb is every expert, VRAM-cache copies included: the RAM-resident share is
        # the arena less the cache; the PLE table warmed into the file cache is resident in RAM too -
        # neither belongs in the SSD remainder)
        if eng.get("ram_includes_vram"):
            rb = max(0, rb - vb)
        rb += (_bytes(_num(eng, "ple_ram_gb")) or 0) + (_bytes(_num(eng, "emb_ram_gb")) or 0)
        db = max(0, model_bytes - vb - rb - static)
        distribution = {"basis": "file", "total_bytes": model_bytes,
                        "vram_bytes": vb + static, "ram_bytes": rb, "ssd_bytes": db}
    if distribution:
        for k in ("vram", "ram", "ssd"):
            distribution[f"{k}_pct"] = _pct(distribution[f"{k}_bytes"], distribution["total_bytes"])
        if distribution["basis"] == "file":
            # (the widget's RAM tier is what of the model is resident in RAM: the distribution's RAM
            # share, plus a streamed KV cache's pinned RAM when there is one)
            ram["tier_bytes"] = distribution["ram_bytes"] + (kv_ram_bytes or 0)
            ram["tier_pct_of_system"] = _pct(ram["tier_bytes"], ram["system_total_bytes"])
    ram["ple_bytes"] = _bytes(_num(eng, "ple_ram_gb"))
    ram["emb_bytes"] = _bytes(_num(eng, "emb_ram_gb"))

    ssd_bytes = _bytes(disk_gb) if disk_gb is not None else (distribution or {}).get("ssd_bytes")
    disk_mb_tok, tok_s = _num(stat, "disk_mb"), _num(stat, "tok_s")
    return {
        "loaded": bool(loaded),
        "live": fresh,
        "vram": vram,
        "expert_slots": slots,
        "ram": ram,
        "ssd": {"remaining_bytes": ssd_bytes,
                "pct_of_model": (distribution or {}).get("ssd_pct"),
                "disk_read_mb_s": _num(hw, "disk_read_mb"),
                "experts_per_tok": disk_tok,
                "mb_per_tok": disk_mb_tok,
                "mb_s": round(disk_mb_tok * tok_s, 1) if disk_mb_tok is not None and tok_s else None},
        "distribution": distribution,
        "total_experts": int(_num(eng, "experts")) if _num(eng, "experts") is not None else None,
        "vram_hit": _num(stat, "vram_hit"),
    }
