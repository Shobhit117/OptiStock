r"""
Memory-Safe Multi-Product Newsvendor Cost Simulation Benchmark on M5 Synthetic Economics.

Safety & Reuse Architecture
---------------------------
1. **OS Kernel Memory Guard (`JOB_OBJECT_LIMIT_PROCESS_MEMORY`)**:
   Each ``(store_id, section)`` fold runs in an isolated child Python process bound to a Windows
   Job Object with a hard commit limit (default ``--max-worker-ram-gb 6.0``, <20% of 32 GB RAM)
   and ``NUMBA_NUM_THREADS=4``. When a section finishes, the OS reclaims 100% of Python heap,
   Numba arenas, and CUDA context memory before starting the next section.
2. **Train-Once / Convolve-Once Reuse (`(v)`)**:
   Within each ``(store_id, section)`` fold:
   - Forecasters (``GLMForecaster(hurdle=True)``, ``XGBoostQuantileForecaster``, ``XGBoostMeanForecaster``)
     are trained **once**, strictly one model in RAM/VRAM at a time (training panels and CUDA
     boosters are freed immediately after generating the evaluation-window predictions).
   - For each ``lead_time_profile``, DDLT distributions are convolved **once** into a compact CSR
     :class:`PackedDDLTBundle` (~25-45 MB) and reused across all **5 synthetic economic scenarios x
     4 working-capital budget regimes (20 newsvendor models)** before freeing the bundle.
"""
from __future__ import annotations

import os

# Bound Numba / OpenMP thread pools BEFORE importing numpy, numba, or xgboost so parallel
# convolution kernels never multiply temporary buffers across 32 hardware threads:
os.environ.setdefault("NUMBA_NUM_THREADS", "4")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import argparse
import ctypes
from ctypes import wintypes
import gc
from pathlib import Path
import subprocess
import sys
import time
import warnings
from typing import Any

import numpy as np
import pandas as pd

try:  # allow running from repository root without `pip install -e .`
    import opti_stock  # noqa: F401
except ImportError:  # pragma: no cover
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from opti_stock import (
    DDLTCalculator,
    DEFAULT_BUDGET_TIGHTNESS_GRID,
    DEFAULT_QUANTILES,
    ECONOMIC_SCENARIOS,
    GLMForecaster,
    InventorySimulator,
    PackedDDLTBundle,
    RegimeRouterForecaster,
    XGBoostCountForecaster,
    XGBoostHurdleForecaster,
    XGBoostMeanForecaster,
    XGBoostQuantileForecaster,
    build_m5_sections,
    compute_kings_target_inventory,
    generate_economic_scenario,
    setup_logging,
    solve_kings_newsvendor_matrix,
    solve_packed_newsvendor_matrix,
)
from opti_stock.inventory.economics import _prepare_causal_inputs
from opti_stock.inventory.simulation import (
    _lead_time_mean_var_vectors,
    _simulate_inventory_trajectory_numba,
    _sum_forecast_over_exposure,
)
from opti_stock.models.forecasters import _apply_ddlt_across_groups
from opti_stock.models.xgboost_quantile import resolve_xgboost_device
from scripts.run_m5_experiments import (
    ALL_M5_STORES,
    DEFAULT_LEAD_TIME_PROFILES,
    build_lead_time_map_for_profile,
    build_section_time_series,
    load_enriched_calendar,
)

# Standard validated 13-quantile grid (0.05 .. 0.99) matching run_kings_vs_ddlt_experiment.py:
DEFAULT_NV_QUANTILES: tuple[float, ...] = tuple(sorted(set(DEFAULT_QUANTILES) | {0.85}))

DEFAULT_NV_MODELS: tuple[str, ...] = (
    "pure_kings",
    "glm_hurdle",
    "xgboost_mean",
    "xgboost_quantile",
)

ALL_NV_MODELS: tuple[str, ...] = (
    *DEFAULT_NV_MODELS,
    "xgb_count_hurdle",
)


# =============================================================================
# Windows Process Memory Telemetry & OS Kernel Job-Object Hard Memory Cap
# =============================================================================


class _PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD),
        ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _IO_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("ReadOperationCount", ctypes.c_uint64),
        ("WriteOperationCount", ctypes.c_uint64),
        ("OtherOperationCount", ctypes.c_uint64),
        ("ReadTransferCount", ctypes.c_uint64),
        ("WriteTransferCount", ctypes.c_uint64),
        ("OtherTransferCount", ctypes.c_uint64),
    ]


class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", ctypes.c_int64),
        ("PerJobUserTimeLimit", ctypes.c_int64),
        ("LimitFlags", wintypes.DWORD),
        ("MinimumWorkingSetSize", ctypes.c_size_t),
        ("MaximumWorkingSetSize", ctypes.c_size_t),
        ("ActiveProcessLimit", wintypes.DWORD),
        ("Affinity", ctypes.c_size_t),
        ("PriorityClass", wintypes.DWORD),
        ("SchedulingClass", wintypes.DWORD),
    ]


class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
    _fields_ = [
        ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
        ("IoInfo", _IO_COUNTERS),
        ("ProcessMemoryLimit", ctypes.c_size_t),
        ("JobMemoryLimit", ctypes.c_size_t),
        ("PeakProcessMemoryUsed", ctypes.c_size_t),
        ("PeakJobMemoryUsed", ctypes.c_size_t),
    ]


def get_memory_snapshot_mb() -> dict[str, float]:
    """Return current process RSS, Private Commit, Peak Commit, and System Available Physical RAM in MB."""
    if sys.platform != "win32":
        return {"rss_mb": 0.0, "commit_mb": 0.0, "peak_commit_mb": 0.0, "sys_avail_mb": 99999.0, "sys_avail_commit_mb": 99999.0}
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.argtypes = []
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

    pmc = _PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS_EX)
    h_proc = kernel32.GetCurrentProcess()
    psapi.GetProcessMemoryInfo(h_proc, ctypes.byref(pmc), pmc.cb)

    ms = _MEMORYSTATUSEX()
    ms.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
    kernel32.GlobalMemoryStatusEx.argtypes = [ctypes.c_void_p]
    kernel32.GlobalMemoryStatusEx.restype = wintypes.BOOL
    kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    mb = 1024.0 * 1024.0
    return {
        "rss_mb": pmc.WorkingSetSize / mb,
        "commit_mb": pmc.PrivateUsage / mb,
        "peak_commit_mb": pmc.PeakPagefileUsage / mb,
        "sys_avail_mb": ms.ullAvailPhys / mb,
        "sys_avail_commit_mb": ms.ullAvailPageFile / mb,
    }


def check_memory_guardrail(
    stage: str,
    max_ram_gb: float,
    logger: Any,
    min_free_sys_ram_gb: float = 0.5,
) -> dict[str, float]:
    """Log current memory usage and abort cleanly if process commit exceeds ``max_ram_gb`` or system available commit < ``min_free_sys_ram_gb``."""
    snap = get_memory_snapshot_mb()
    limit_mb = float(max_ram_gb) * 1024.0
    min_free_mb = float(min_free_sys_ram_gb) * 1024.0
    eff_free_mb = max(snap["sys_avail_mb"], snap.get("sys_avail_commit_mb", snap["sys_avail_mb"]))
    logger.info(
        "[MEM | %-28s] RSS=%6.0f MB | Commit=%6.0f MB | PeakCommit=%6.0f MB | PhysFree=%6.0f MB | CommitFree=%6.0f MB",
        stage,
        snap["rss_mb"],
        snap["commit_mb"],
        snap["peak_commit_mb"],
        snap["sys_avail_mb"],
        snap.get("sys_avail_commit_mb", snap["sys_avail_mb"]),
    )
    if snap["commit_mb"] > limit_mb or snap["rss_mb"] > limit_mb:
        raise MemoryError(
            f"Safety guardrail triggered at '{stage}': process memory ({max(snap['commit_mb'], snap['rss_mb']):.0f} MB) "
            f"exceeded --max-worker-ram-gb ({limit_mb:.0f} MB)."
        )
    if min_free_mb > 0.0 and eff_free_mb < min_free_mb:
        raise MemoryError(
            f"Safety guardrail triggered at '{stage}': system free memory/commit dropped to {eff_free_mb:.0f} MB (< {min_free_sys_ram_gb:.1f} GB)."
        )
    return snap


def apply_self_job_memory_limit_win32(max_ram_gb: float) -> bool:
    """
    Bind the current worker process to a Windows Kernel Job Object with
    ``JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_JOB_MEMORY`` set to ``max_ram_gb``.
    Even native C / Numba / CUDA host allocations cannot exceed this kernel-enforced cap.
    """
    if sys.platform != "win32" or max_ram_gb <= 0:
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        kernel32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        kernel32.CreateJobObjectW.restype = wintypes.HANDLE
        kernel32.GetCurrentProcess.argtypes = []
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            ctypes.c_void_p,
            wintypes.DWORD,
        ]
        kernel32.SetInformationJobObject.restype = wintypes.BOOL
        kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        kernel32.AssignProcessToJobObject.restype = wintypes.BOOL

        h_job = kernel32.CreateJobObjectW(None, None)
        if not h_job:
            return False

        JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
        JOB_OBJECT_LIMIT_JOB_MEMORY = 0x00000200
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
        JobObjectExtendedLimitInformation = 9

        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        cap_bytes = int(float(max_ram_gb) * (1024 ** 3))
        info.BasicLimitInformation.LimitFlags = (
            JOB_OBJECT_LIMIT_PROCESS_MEMORY
            | JOB_OBJECT_LIMIT_JOB_MEMORY
            | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        )
        info.ProcessMemoryLimit = cap_bytes
        info.JobMemoryLimit = cap_bytes

        ok_set = kernel32.SetInformationJobObject(
            h_job,
            JobObjectExtendedLimitInformation,
            ctypes.byref(info),
            ctypes.sizeof(info),
        )
        if not ok_set:
            return False
        ok_assign = kernel32.AssignProcessToJobObject(h_job, kernel32.GetCurrentProcess())
        # Keep handle alive for lifetime of worker process so KILL_ON_JOB_CLOSE cleans up on exit:
        if ok_assign:
            globals()["_ACTIVE_WIN32_JOB_HANDLE"] = h_job
            return True
    except Exception:
        return False
    return False


# =============================================================================
# Core Simulation & Aggregation Functions
# =============================================================================


def _budget_regime_label(beta: float) -> str:
    if np.isinf(beta):
        return "unconstrained"
    return f"tightness_{int(round(float(beta) * 100)):02d}pct"


def evaluate_simulated_matrices(
    demand_mat: np.ndarray,
    target_mat: np.ndarray,
    lead_times_mat: np.ndarray,
    init_oh: np.ndarray,
    sell_price_mat: np.ndarray,
    purchase_cost_vec: np.ndarray,
    unit_hold_vec: np.ndarray,
    shortage_pen_vec: np.ndarray,
    shadow_prices: np.ndarray,
    store_budget_cap: float,
    cycle_time: int,
    warmup_days: int = 14,
    group_codes_dict: dict[str, tuple[list[str], np.ndarray]] | None = None,
    *,
    warmup_periods: int | None = None,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    (
        _opening_inv,
        arrivals_out,
        on_hand_before_demand,
        _in_transit_before_order,
        inv_pos_out,
        order_placed,
        sold,
        lost_sales,
        closing_inv,
        in_transit_end,
    ) = _simulate_inventory_trajectory_numba(
        demand_mat,
        target_mat,
        lead_times_mat,
        init_oh,
        cycle_time=cycle_time,
        allow_backlog=False,
    )

    w = int(warmup_periods if warmup_periods is not None else warmup_days)
    d_ev = demand_mat[:, w:]
    t_ev = target_mat[:, w:]
    o_ev = order_placed[:, w:]
    a_ev = arrivals_out[:, w:]
    s_ev = sold[:, w:]
    l_ev = lost_sales[:, w:]
    c_ev = closing_inv[:, w:]
    oh_ev = on_hand_before_demand[:, w:]
    it_ev = in_transit_end[:, w:]
    ip_day0 = inv_pos_out[:, w]
    sp_ev = sell_price_mat[:, w:]
    k_ev = shadow_prices[w:]

    n_items, n_eval_days = d_ev.shape

    pc_col = purchase_cost_vec[:, None]
    uh_col = np.round(unit_hold_vec, 6)[:, None]
    sh_col = shortage_pen_vec[:, None]

    s_f = s_ev.astype(np.float64)
    l_f = l_ev.astype(np.float64)
    o_f = o_ev.astype(np.float64)
    c_f = c_ev.astype(np.float64)

    rev_mat = np.round(s_f * sp_ev, 4)
    pur_mat = np.round(o_f * pc_col, 4)
    cogs_mat = np.round(s_f * pc_col, 4)
    hold_mat = np.round(c_f * uh_col, 4)
    short_mat = np.round(l_f * sh_col, 4)
    lost_margin_mat = np.round(l_f * np.maximum(0.0, sp_ev - pc_col), 4)
    under_mat = np.round(lost_margin_mat + short_mat, 4)
    op_cost_mat = np.round(hold_mat + under_mat, 4)
    net_prof_mat = np.round(rev_mat - pur_mat - hold_mat - short_mat, 4)
    acc_prof_mat = np.round(rev_mat - cogs_mat - hold_mat - short_mat, 4)

    item_dem = d_ev.sum(axis=1)
    item_sold = s_ev.sum(axis=1)
    item_lost = l_ev.sum(axis=1)
    item_ord = o_ev.sum(axis=1)
    item_arr = a_ev.sum(axis=1)
    item_so_days = (l_ev > 0).sum(axis=1)
    item_t_sum = t_ev.sum(axis=1, dtype=np.float64)
    item_oh_sum = oh_ev.sum(axis=1, dtype=np.float64)
    item_c_sum = c_ev.sum(axis=1, dtype=np.float64)
    item_it_sum = it_ev.sum(axis=1, dtype=np.float64)
    item_t_spend_sum = (t_ev.astype(np.float64) * pc_col).sum(axis=1)

    item_rev = rev_mat.sum(axis=1)
    item_pur = pur_mat.sum(axis=1)
    item_cogs = cogs_mat.sum(axis=1)
    item_hold = hold_mat.sum(axis=1)
    item_short = short_mat.sum(axis=1)
    item_lm = lost_margin_mat.sum(axis=1)
    item_under = under_mat.sum(axis=1)
    item_op_cost = op_cost_mat.sum(axis=1)
    item_net_prof = net_prof_mat.sum(axis=1)
    item_acc_prof = acc_prof_mat.sum(axis=1)

    is_finite_b = bool(np.isfinite(store_budget_cap) and store_budget_cap < 1e11)
    mean_k = float(np.mean(k_ev)) if len(k_ev) > 0 else 0.0
    max_k = float(np.max(k_ev)) if len(k_ev) > 0 else 0.0
    bind_frac = float(np.mean(k_ev > 0.0)) if len(k_ev) > 0 else 0.0

    def _summarize_mask(mask: np.ndarray | slice) -> dict[str, Any]:
        m_items = n_items if isinstance(mask, slice) else int(np.sum(mask))
        m_item_days = m_items * n_eval_days
        tot_d = int(item_dem[mask].sum())
        tot_s = int(item_sold[mask].sum())
        tot_l = int(item_lost[mask].sum())
        tot_o = int(item_ord[mask].sum())
        tot_a = int(item_arr[mask].sum())
        init_tot = int(ip_day0[mask].sum())
        so_cnt = int(item_so_days[mask].sum())

        fr = float(tot_s / tot_d) if tot_d > 0 else 1.0
        so_freq = float(so_cnt / m_item_days) if m_item_days > 0 else 0.0
        csl = 1.0 - so_freq
        avg_t = float(item_t_sum[mask].sum() / m_item_days) if m_item_days > 0 else 0.0
        avg_oh = float(item_oh_sum[mask].sum() / m_item_days) if m_item_days > 0 else 0.0
        avg_c = float(item_c_sum[mask].sum() / m_item_days) if m_item_days > 0 else 0.0
        avg_it = float(item_it_sum[mask].sum() / m_item_days) if m_item_days > 0 else 0.0
        turn = float(tot_s / avg_c) if avg_c > 0.0 else np.nan
        avg_daily_t_spend = float(item_t_spend_sum[mask].sum() / max(1, n_eval_days))

        rev = float(item_rev[mask].sum())
        pur = float(item_pur[mask].sum())
        cogs = float(item_cogs[mask].sum())
        hld = float(item_hold[mask].sum())
        sht = float(item_short[mask].sum())
        lmc = float(item_lm[mask].sum())
        und = float(item_under[mask].sum())
        opc = float(item_op_cost[mask].sum())
        prf = float(item_net_prof[mask].sum())
        aprf = float(item_acc_prof[mask].sum())

        return {
            "n_items": m_items,
            "n_days": n_eval_days,
            "n_item_days": m_item_days,
            "total_demand": tot_d,
            "total_sold": tot_s,
            "total_lost_sales": tot_l,
            "total_ordered": tot_o,
            "initial_inventory_total": init_tot,
            "total_stock_deployed": init_tot + tot_o,
            "total_arrivals": tot_a,
            "fill_rate": round(fr, 4),
            "cycle_service_level": round(csl, 4),
            "stockout_frequency": round(so_freq, 4),
            "avg_target_inventory": round(avg_t, 2),
            "avg_on_hand": round(avg_oh, 2),
            "avg_closing_inv": round(avg_c, 2),
            "avg_in_transit": round(avg_it, 2),
            "inventory_turnover": round(turn, 4) if np.isfinite(turn) else np.nan,
            "avg_daily_target_spend": round(avg_daily_t_spend, 2),
            "total_revenue": round(rev, 2),
            "total_purchase_cost": round(pur, 2),
            "total_cogs_sold": round(cogs, 2),
            "total_holding_cost": round(hld, 2),
            "total_lost_margin_cost": round(lmc, 2),
            "total_shortage_cost": round(sht, 2),
            "total_underage_cost": round(und, 2),
            "total_operational_cost": round(opc, 2),
            "total_profit": round(prf, 2),
            "total_accrual_profit": round(aprf, 2),
            "operational_cost_pct_rev": round(100.0 * opc / rev, 2) if rev > 0.0 else np.nan,
            "accrual_margin_pct_rev": round(100.0 * aprf / rev, 2) if rev > 0.0 else np.nan,
        }

    overall = _summarize_mask(slice(None))
    overall["store_budget_cap"] = round(float(store_budget_cap), 2) if is_finite_b else float("inf")
    overall["budget_utilization_pct"] = (
        round(100.0 * overall["avg_daily_target_spend"] / float(store_budget_cap), 2)
        if is_finite_b and store_budget_cap > 0.0
        else np.nan
    )
    overall["binding_days_frac"] = round(bind_frac, 4)
    overall["mean_shadow_price_k"] = round(mean_k, 5)
    overall["max_shadow_price_k"] = round(max_k, 5)

    grouped_out: dict[str, list[dict[str, Any]]] = {}
    if group_codes_dict:
        for col_name, (labels, codes) in group_codes_dict.items():
            g_rows = []
            for code_i, label in enumerate(labels):
                mask = codes == code_i
                if not np.any(mask):
                    continue
                r = _summarize_mask(mask)
                r[col_name] = label
                g_rows.append(r)
            grouped_out[col_name] = g_rows

    return overall, grouped_out


def aggregate_cost_across_sections(
    sec_df: pd.DataFrame,
    extra_group_cols: list[str] | None = None,
) -> pd.DataFrame:
    if sec_df.empty:
        return pd.DataFrame()

    key_cols = [
        *(["lead_time_profile"] if "lead_time_profile" in sec_df.columns else []),
        "economic_scenario",
        "budget_regime",
        "budget_tightness",
        *(extra_group_cols or []),
        "policy",
        "policy_family",
    ]
    key_cols = [c for c in key_cols if c in sec_df.columns]

    rows: list[dict[str, Any]] = []
    for keys, g in sec_df.groupby(key_cols, dropna=False, observed=True):
        keys_tuple = keys if isinstance(keys, tuple) else (keys,)
        kd = dict(zip(key_cols, keys_tuple))
        w = g["n_item_days"].to_numpy(dtype=np.float64)
        w_sum = float(w.sum())
        if w_sum <= 0:
            continue

        tot_demand = int(g["total_demand"].sum())
        tot_sold = int(g["total_sold"].sum())
        tot_lost = int(g["total_lost_sales"].sum())
        tot_ordered = int(g["total_ordered"].sum())
        tot_arrivals = int(g["total_arrivals"].sum())
        init_inv_total = int(g["initial_inventory_total"].sum())
        tot_deployed = init_inv_total + tot_ordered

        rev = float(g["total_revenue"].sum())
        pur = float(g["total_purchase_cost"].sum())
        cogs = float(g["total_cogs_sold"].sum())
        hld = float(g["total_holding_cost"].sum())
        lmc = float(g["total_lost_margin_cost"].sum())
        sht = float(g["total_shortage_cost"].sum())
        und = float(g["total_underage_cost"].sum())
        opc = float(g["total_operational_cost"].sum())
        prf = float(g["total_profit"].sum())
        aprf = float(g["total_accrual_profit"].sum())

        fill_rate = float(tot_sold / tot_demand) if tot_demand > 0 else 1.0
        stockout_freq = float(np.average(g["stockout_frequency"], weights=w))
        cycle_sl = 1.0 - stockout_freq
        avg_target = float(np.average(g["avg_target_inventory"], weights=w))
        avg_on_hand = float(np.average(g["avg_on_hand"], weights=w))
        avg_closing = float(np.average(g["avg_closing_inv"], weights=w))
        avg_in_transit = float(np.average(g["avg_in_transit"], weights=w))
        turnover = float(tot_sold / avg_closing) if avg_closing > 0.0 else np.nan
        sum_daily_t_spend = float(g["avg_daily_target_spend"].sum())

        row: dict[str, Any] = {
            **kd,
            "n_sections": int(len(g)),
            "n_item_days": int(w_sum),
            "total_demand": tot_demand,
            "total_sold": tot_sold,
            "total_lost_sales": tot_lost,
            "total_ordered": tot_ordered,
            "initial_inventory_total": init_inv_total,
            "total_stock_deployed": tot_deployed,
            "total_arrivals": tot_arrivals,
            "fill_rate": round(fill_rate, 4),
            "cycle_service_level": round(cycle_sl, 4),
            "stockout_frequency": round(stockout_freq, 4),
            "avg_target_inventory": round(avg_target, 2),
            "avg_on_hand": round(avg_on_hand, 2),
            "avg_closing_inv": round(avg_closing, 2),
            "avg_in_transit": round(avg_in_transit, 2),
            "inventory_turnover": round(turnover, 4) if np.isfinite(turnover) else np.nan,
            "sum_daily_target_spend": round(sum_daily_t_spend, 2),
            "total_revenue": round(rev, 2),
            "total_purchase_cost": round(pur, 2),
            "total_cogs_sold": round(cogs, 2),
            "total_holding_cost": round(hld, 2),
            "total_lost_margin_cost": round(lmc, 2),
            "total_shortage_cost": round(sht, 2),
            "total_underage_cost": round(und, 2),
            "total_operational_cost": round(opc, 2),
            "holding_share_of_cost_pct": round(100.0 * hld / opc, 2) if opc > 0.0 else 0.0,
            "underage_share_of_cost_pct": round(100.0 * und / opc, 2) if opc > 0.0 else 0.0,
            "total_profit": round(prf, 2),
            "total_accrual_profit": round(aprf, 2),
            "operational_cost_pct_rev": round(100.0 * opc / rev, 2) if rev > 0.0 else np.nan,
            "accrual_margin_pct_rev": round(100.0 * aprf / rev, 2) if rev > 0.0 else np.nan,
            "cost_per_demand_unit": round(opc / tot_demand, 4) if tot_demand > 0 else np.nan,
        }
        if "binding_days_frac" in g.columns:
            fin_b = g["store_budget_cap"].to_numpy(dtype=np.float64)
            is_fin = np.all(np.isfinite(fin_b) & (fin_b < 1e11))
            tot_b_cap = float(np.sum(fin_b)) if is_fin else float("inf")
            row["sum_store_budget_cap"] = round(tot_b_cap, 2) if is_fin else float("inf")
            row["budget_utilization_pct"] = (
                round(100.0 * sum_daily_t_spend / tot_b_cap, 2) if is_fin and tot_b_cap > 0 else np.nan
            )
            row["binding_days_frac"] = round(float(np.average(g["binding_days_frac"], weights=w)), 4)
            row["mean_shadow_price_k"] = round(float(np.average(g["mean_shadow_price_k"], weights=w)), 5)
            row["max_shadow_price_k"] = round(float(g["max_shadow_price_k"].max()), 5)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    if out_df.empty:
        return out_df

    grp_cols = [c for c in key_cols if c not in ("policy", "policy_family")]
    for base_pol, col_suffix in (("nv_kings_ceil", "vs_kings_ceil"), ("nv_kings_round", "vs_kings_round")):
        base_sub = out_df[out_df["policy"] == base_pol][[*grp_cols, "total_operational_cost", "total_accrual_profit"]]
        if base_sub.empty:
            continue
        base_sub = base_sub.rename(
            columns={
                "total_operational_cost": f"_base_cost_{col_suffix}",
                "total_accrual_profit": f"_base_aprf_{col_suffix}",
            }
        )
        out_df = out_df.merge(base_sub, on=grp_cols, how="left")
        bc = out_df[f"_base_cost_{col_suffix}"].to_numpy(dtype=np.float64)
        bp = out_df[f"_base_aprf_{col_suffix}"].to_numpy(dtype=np.float64)
        oc = out_df["total_operational_cost"].to_numpy(dtype=np.float64)
        ap = out_df["total_accrual_profit"].to_numpy(dtype=np.float64)
        out_df[f"cost_saving_dollars_{col_suffix}"] = np.round(bc - oc, 2)
        out_df[f"cost_saving_pct_{col_suffix}"] = np.round(
            np.where(bc > 0.0, 100.0 * (bc - oc) / bc, 0.0), 2
        )
        out_df[f"accrual_profit_gain_dollars_{col_suffix}"] = np.round(ap - bp, 2)
        out_df = out_df.drop(columns=[f"_base_cost_{col_suffix}", f"_base_aprf_{col_suffix}"])

    return out_df


def _compute_forecast_point_diagnostics(
    df: pd.DataFrame,
    model_name: str,
    store_id: str,
    sec_name: str,
    horizon: int,
    eval_start_day: int,
) -> dict[str, Any]:
    sub = df[df["day"] >= eval_start_day]
    act_cols = [f"target_t_plus_{h}" for h in range(horizon) if f"target_t_plus_{h}" in sub.columns]
    mu_cols = [f"{c}_mu" for c in act_cols]
    act = sub[act_cols].to_numpy(dtype=np.float64)
    pred = sub[mu_cols].to_numpy(dtype=np.float64)
    valid = np.isfinite(act) & np.isfinite(pred)
    tot_act = float(np.sum(act[valid]))
    tot_pred = float(np.sum(pred[valid]))
    abs_err = float(np.sum(np.abs(pred[valid] - act[valid])))
    act_sum14 = np.sum(np.where(valid, act, 0.0), axis=1)
    pred_sum14 = np.sum(np.where(valid, pred, 0.0), axis=1)
    abs_err_sum14 = float(np.sum(np.abs(pred_sum14 - act_sum14)))
    return {
        "store_id": store_id,
        "section": sec_name,
        "model": model_name,
        "n_eval_rows": int(len(sub)),
        "total_actual_horizon_units": round(tot_act, 1),
        "total_pred_horizon_units": round(tot_pred, 1),
        "bias_pct": round(100.0 * (tot_pred - tot_act) / tot_act, 2) if tot_act > 0 else 0.0,
        "daily_mean_wmape_pct": round(100.0 * abs_err / tot_act, 2) if tot_act > 0 else 0.0,
        "horizon14_sum_wmape_pct": round(100.0 * abs_err_sum14 / tot_act, 2) if tot_act > 0 else 0.0,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Memory-safe Multi-Product Newsvendor Cost Simulations across M5 Synthetic Economic Scenarios."
    )
    parser.add_argument("--stores", type=str, nargs="+", default=["CA_1", "TX_1", "WI_1"])
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(DEFAULT_NV_MODELS),
        choices=[*ALL_NV_MODELS, "all"],
        help="Model families to run in each section worker (use --merge-from-dir to append a single new model).",
    )
    parser.add_argument(
        "--scenarios",
        type=str,
        nargs="+",
        default=list(ECONOMIC_SCENARIOS),
        choices=[*ECONOMIC_SCENARIOS, "all"],
    )
    parser.add_argument("--econ-seed", type=int, default=42)
    parser.add_argument(
        "--budget-tightness",
        type=float,
        nargs="+",
        default=list(DEFAULT_BUDGET_TIGHTNESS_GRID),
    )
    parser.add_argument(
        "--lead-time-profiles",
        type=str,
        nargs="+",
        default=["all"],
        choices=[*DEFAULT_LEAD_TIME_PROFILES.keys(), "all"],
    )
    parser.add_argument("--train-days", type=int, default=365)
    parser.add_argument(
        "--warmup-periods",
        "--warmup-days",
        dest="warmup_days",
        type=int,
        default=14,
        help="Simulation warm-up (transient) periods before scored --test-days (default: 14).",
    )
    parser.add_argument("--test-days", type=int, default=28)
    parser.add_argument("--step-days", type=int, default=365)
    parser.add_argument("--max-sections", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=14)
    parser.add_argument("--cycle-time", type=int, default=1)
    parser.add_argument(
        "--holding-horizon",
        type=str,
        default="exposure",
        choices=["exposure", "review"],
        help=(
            "Newsvendor overage holding horizon: 'exposure' uses h * (E[L] + R) for lost-sales "
            "alignment (Huh et al., 2009; default); 'review' uses legacy h * R."
        ),
    )
    parser.add_argument("--kings-window", type=int, default=56)
    parser.add_argument("--sample-skus", type=int, default=None)
    parser.add_argument("--sample-seed", type=int, default=42)
    parser.add_argument("--downsample-zeros-frac", type=float, default=0.2)
    parser.add_argument("--xgboost-iterations", type=int, default=500)
    parser.add_argument("--xgboost-mean-iterations", type=int, default=500)
    parser.add_argument(
        "--xgboost-mean-objective",
        type=str,
        default="count:poisson",
        choices=["count:poisson", "reg:tweedie", "reg:squarederror"],
    )
    parser.add_argument("--xgboost-device", type=str, default="cuda", choices=["auto", "cuda", "gpu", "cpu"])
    parser.add_argument("--n-jobs", type=int, default=4, help="Worker thread cap for GLM/XGBoost (default: 4).")
    parser.add_argument(
        "--max-worker-ram-gb",
        type=float,
        default=6.0,
        help="Hard OS Job Object memory cap in GB per section worker process (default: 6.0).",
    )
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data/m5-forecasting-accuracy/partitioned_data"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/output/experiments_newsvendor_cost"))
    parser.add_argument(
        "--merge-from-dir",
        type=Path,
        default=None,
        help="Optional existing newsvendor output directory whose per-section checkpoints are merged with new runs.",
    )
    parser.add_argument("--include-ddlt-round", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-report", action="store_true", help="Skip automatic SvgFlow HTML report & slide generation.")
    parser.add_argument("--no-slides", action="store_true", help="Skip automatic SvgFlow HTML slide deck generation.")
    parser.add_argument("--log-level", type=str, default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    # Internal single-section subprocess worker flags:
    parser.add_argument("--_worker-store", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--_worker-section-idx", type=int, default=None, help=argparse.SUPPRESS)
    return parser.parse_args()


# =============================================================================
# Isolated Single-(Store, Section) Subprocess Worker
# =============================================================================


def run_single_section_worker(args: argparse.Namespace) -> None:
    store_id = str(args._worker_store)
    sec_idx = int(args._worker_section_idx)
    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    job_capped = apply_self_job_memory_limit_win32(args.max_worker_ram_gb)
    logger = setup_logging(level=args.log_level, log_file=out_dir / "newsvendor_cost_simulation.log")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    scenarios = list(ECONOMIC_SCENARIOS) if "all" in args.scenarios else list(dict.fromkeys(args.scenarios))
    lt_profiles = (
        list(DEFAULT_LEAD_TIME_PROFILES.keys())
        if "all" in args.lead_time_profiles
        else list(dict.fromkeys(args.lead_time_profiles))
    )
    budget_grid = [float(b) for b in args.budget_tightness]
    warmup_days = int(args.warmup_days)
    sim_total_days = warmup_days + int(args.test_days)
    xgb_device = resolve_xgboost_device(args.xgboost_device)
    data_dir = Path(args.data_dir)

    # Load ONLY the requested store's sales and price slices:
    sales_df = pd.read_parquet(data_dir / f"sales_data_{store_id}.parquet")
    if args.sample_skus is not None and args.sample_skus > 0:
        uniq_items = sorted(sales_df["item_id"].unique())
        n_take = min(int(args.sample_skus), len(uniq_items))
        rng_s = np.random.default_rng(int(args.sample_seed))
        keep_items = sorted(rng_s.choice(uniq_items, size=n_take, replace=False).tolist())
        sales_df = sales_df[sales_df["item_id"].isin(keep_items)].reset_index(drop=True)

    min_day = int(sales_df["day"].min())
    max_day = int(sales_df["day"].max())
    sections = build_m5_sections(
        min_day=min_day,
        max_day=max_day,
        train_days=args.train_days,
        test_days=sim_total_days,
        step_days=args.step_days,
        max_sections=args.max_sections,
    )
    sec = sections[sec_idx]
    sec_t0 = time.perf_counter()
    eval_start_day = sec.test_start_day + warmup_days
    ckpt_prefix = ckpt_dir / f"{store_id}_{sec.name}"

    logger.info(
        "=== WORKER [%s | %s] (Win32 Job Cap=%.1f GB active=%s, NUMBA_THREADS=%s) ===",
        store_id,
        sec.name,
        args.max_worker_ram_gb,
        job_capped,
        os.environ.get("NUMBA_NUM_THREADS"),
    )
    check_memory_guardrail("worker_start", args.max_worker_ram_gb, logger)

    slice_end_day = min(max_day, sec.test_end_day + args.horizon - 1)
    sales_slice = sales_df[
        (sales_df["day"] >= sec.train_start_day) & (sales_df["day"] <= slice_end_day)
    ].reset_index(drop=True)
    del sales_df
    gc.collect()

    calendar_df = load_enriched_calendar(data_dir)
    cal_slice = calendar_df[
        (calendar_df["day"] >= sec.train_start_day) & (calendar_df["day"] <= slice_end_day)
    ].reset_index(drop=True)
    del calendar_df

    raw_price_slice = pd.read_parquet(
        data_dir / "price.parquet",
        filters=[
            ("store_id", "==", store_id),
            ("day", ">=", int(sec.train_start_day)),
            ("day", "<=", int(slice_end_day)),
        ],
    ).reset_index(drop=True)
    log_price_slice = raw_price_slice.copy()
    log_price_slice["sell_price"] = np.log1p(log_price_slice["sell_price"].to_numpy(dtype=np.float64))

    eval_period = list(range(sec.test_start_day, sec.test_end_day + 1))
    n_days = len(eval_period)
    lead_time_maps = {prof: build_lead_time_map_for_profile(prof) for prof in lt_profiles}

    # Build canonical (item x day) evaluation grid and precompute causal economic bundles (< 10 MB total):
    base_grid_df = sales_slice[
        (sales_slice["day"] >= sec.test_start_day) & (sales_slice["day"] <= sec.test_end_day)
    ][["store_id", "item_id", "cat_id", "dept_id", "state_id", "day", "demand"]].copy()
    for c_id in ("store_id", "item_id", "cat_id", "dept_id", "state_id"):
        if c_id in base_grid_df.columns and isinstance(base_grid_df[c_id].dtype, pd.CategoricalDtype):
            base_grid_df[c_id] = base_grid_df[c_id].astype(str)
    base_grid_df = base_grid_df.rename(columns={"demand": "target_t_plus_0"}).sort_values(
        ["store_id", "item_id", "day"], ignore_index=True
    )
    n_items = int(base_grid_df["item_id"].nunique())
    demand_mat = np.ascontiguousarray(
        base_grid_df["target_t_plus_0"].fillna(0).to_numpy(dtype=np.int64).reshape(n_items, n_days)
    )

    precomputed_econ = _prepare_causal_inputs(
        sales_df=sales_slice,
        prices_df=raw_price_slice,
        train_end_period=sec.train_end_day,
        budget_window=args.kings_window,
        price_is_log1p=False,
        period_col="day",
        var_col="demand",
    )
    econ_base_meta = precomputed_econ[0].sort_values(["store_id", "item_id"], ignore_index=True)
    cat_codes_raw, cat_uniques = pd.factorize(econ_base_meta["cat_id"].astype(str), sort=True)
    reg_codes_raw, reg_uniques = pd.factorize(
        econ_base_meta["demand_regime_name"].fillna("intermittent").astype(str), sort=True
    )
    group_codes_dict = {
        "cat_id": ([str(x) for x in cat_uniques], np.asarray(cat_codes_raw, dtype=np.int64)),
        "demand_regime_name": ([str(x) for x in reg_uniques], np.asarray(reg_codes_raw, dtype=np.int64)),
    }

    price_lookup = base_grid_df[["store_id", "item_id", "day"]].merge(
        raw_price_slice[["store_id", "item_id", "day", "sell_price"]],
        on=["store_id", "item_id", "day"],
        how="left",
    )
    dyn_price_raw_mat = price_lookup["sell_price"].to_numpy(dtype=np.float64).reshape(n_items, n_days)
    del price_lookup

    # Precompute shared lead-time draws, day-0 cycle stock, and economic arrays per (profile, scenario):
    day0_grid = base_grid_df[base_grid_df["day"] == sec.test_start_day].sort_values(
        ["store_id", "item_id"], ignore_index=True
    )
    shared_lt_by_prof: dict[str, np.ndarray] = {}
    init_oh_by_prof: dict[str, np.ndarray] = {}
    econ_arrays_by_prof_scen: dict[tuple[str, str], dict[str, Any]] = {}

    for lt_prof_name, lt_map in lead_time_maps.items():
        lt_sampler = InventorySimulator(
            lead_time=lt_map,
            lead_time_keys=["store_id", "cat_id"],
            cycle_time=args.cycle_time,
            lead_time_mode="sample",
            random_seed=args.random_seed,
        )
        shared_lt_by_prof[lt_prof_name] = lt_sampler.sample_lead_times(
            base_grid_df, n_days=n_days, item_id_cols=["store_id", "item_id"]
        )
        k_day0 = compute_kings_target_inventory(
            day0_grid,
            lead_time=lt_map,
            lead_time_keys=["store_id", "cat_id"],
            cycle_time=args.cycle_time,
            service_level=0.50,
            history=sales_slice,
            ts_id_cols=["store_id", "item_id"],
            period_col="day",
            var_col="demand",
            window=args.kings_window,
            method="trailing",
            rounding="round",
        )
        init_oh_by_prof[lt_prof_name] = k_day0["target_inventory"].to_numpy(dtype=np.int64)

        for scen_name in scenarios:
            eb = generate_economic_scenario(
                sales_df=sales_slice,
                prices_df=raw_price_slice,
                scenario=scen_name,
                seed=args.econ_seed,
                train_end_day=sec.train_end_day,
                cycle_time=args.cycle_time,
                lead_time=lt_map,
                lead_time_keys=["store_id", "cat_id"],
                budget_window=args.kings_window,
                budget_tightness_grid=budget_grid,
                holding_horizon=args.holding_horizon,
                _precomputed_inputs=precomputed_econ,
            )
            sku_econ = eb.sku_economics_df.sort_values(["store_id", "item_id"], ignore_index=True)
            p_ref_vec = sku_econ["sell_price_ref"].to_numpy(dtype=np.float64)
            sp_mat = np.where(
                np.isfinite(dyn_price_raw_mat) & (dyn_price_raw_mat > 0.0),
                dyn_price_raw_mat,
                p_ref_vec[:, None],
            )
            budgets_map = {
                beta: (float("inf") if np.isinf(beta) else eb.get_store_budget(store_id, budget_tightness=beta))
                for beta in budget_grid
            }
            econ_arrays_by_prof_scen[(lt_prof_name, scen_name)] = {
                "sp_mat": np.ascontiguousarray(sp_mat, dtype=np.float64),
                "pc_vec": sku_econ["purchase_cost"].to_numpy(dtype=np.float64),
                "uh_vec": sku_econ["unit_holding_cost"].to_numpy(dtype=np.float64),
                "sv_vec": sku_econ["salvage_value"].to_numpy(dtype=np.float64),
                "sh_vec": sku_econ["shortage_penalty"].to_numpy(dtype=np.float64),
                "budgets": budgets_map,
            }
    del precomputed_econ, raw_price_slice
    gc.collect()

    sec_overall_rows: list[dict[str, Any]] = []
    sec_cat_rows: list[dict[str, Any]] = []
    sec_reg_rows: list[dict[str, Any]] = []
    fcst_diags: list[dict[str, Any]] = []
    sim_sweep_sec = 0.0

    def _record_policy_run(
        lt_prof_name: str,
        scen_name: str,
        beta: float,
        pol_name: str,
        pol_fam: str,
        t_mat: np.ndarray,
        k_vec: np.ndarray,
        ec: dict[str, Any],
    ) -> None:
        b_regime = _budget_regime_label(beta)
        b_cap = ec["budgets"][beta]
        ov_dict, grp_dict = evaluate_simulated_matrices(
            demand_mat=demand_mat,
            target_mat=t_mat,
            lead_times_mat=shared_lt_by_prof[lt_prof_name],
            init_oh=init_oh_by_prof[lt_prof_name],
            sell_price_mat=ec["sp_mat"],
            purchase_cost_vec=ec["pc_vec"],
            unit_hold_vec=ec["uh_vec"],
            shortage_pen_vec=ec["sh_vec"],
            shadow_prices=k_vec,
            store_budget_cap=b_cap,
            cycle_time=args.cycle_time,
            warmup_days=warmup_days,
            group_codes_dict=group_codes_dict,
        )
        meta_prefix = {
            "store_id": store_id,
            "section_id": sec.section_id,
            "section": sec.name,
            "lead_time_profile": lt_prof_name,
            "economic_scenario": scen_name,
            "econ_seed": int(args.econ_seed),
            "budget_regime": b_regime,
            "budget_tightness": float(beta),
        }
        sec_overall_rows.append({**meta_prefix, "policy": pol_name, "policy_family": pol_fam, **ov_dict})
        for c_row in grp_dict.get("cat_id", []):
            sec_cat_rows.append(
                {**meta_prefix, "cat_id": c_row.pop("cat_id"), "policy": pol_name, "policy_family": pol_fam, **c_row}
            )
        for r_row in grp_dict.get("demand_regime_name", []):
            sec_reg_rows.append(
                {
                    **meta_prefix,
                    "demand_regime_name": r_row.pop("demand_regime_name"),
                    "policy": pol_name,
                    "policy_family": pol_fam,
                    **r_row,
                }
            )

    models_set = set(ALL_NV_MODELS) if "all" in args.models else set(args.models)

    # ------------------------------------------------------------------
    # MODEL 1: Pure King's Formula (Trailing 56d Moments -> Newsvendor)
    # ------------------------------------------------------------------
    mu_d_vec = np.empty(0, dtype=np.float64)
    std_d_vec = np.empty(0, dtype=np.float64)
    if models_set & {"pure_kings", "xgboost_mean"}:
        from opti_stock._panel import DenseHistory

        dense_hist = DenseHistory.from_frame(sales_slice, ["store_id", "item_id"], "day", "demand")
        r_idx, c_idx = dense_hist.locate(base_grid_df)
        hist_mat = dense_hist.matrix
        offs = np.arange(-max(2, int(args.kings_window)), 0)
        idx_m = c_idx[:, None] + offs[None, :]
        val_mask = (idx_m >= 0) & (idx_m < hist_mat.shape[1]) & (r_idx[:, None] >= 0) & (c_idx[:, None] >= 0)
        vals_m = np.where(
            val_mask,
            hist_mat[np.clip(r_idx, 0, None)[:, None], np.clip(idx_m, 0, hist_mat.shape[1] - 1)],
            np.nan,
        )
        n_v = np.sum(np.isfinite(vals_m), axis=1)
        mu_d_vec = np.nan_to_num(np.where(n_v > 0, np.nanmean(vals_m, axis=1), 0.0), nan=0.0, posinf=0.0, neginf=0.0)
        std_d_vec = np.nan_to_num(
            np.where(n_v > 1, np.nanstd(vals_m, axis=1, ddof=1), 0.0), nan=0.0, posinf=0.0, neginf=0.0
        )
        del dense_hist, vals_m
        gc.collect()

    if "pure_kings" in models_set:
        t_sw = time.perf_counter()
        for lt_prof_name, lt_map in lead_time_maps.items():
            mu_lt_vec, var_lt_vec = _lead_time_mean_var_vectors(
                base_grid_df, lt_map, lead_time_keys=["store_id", "cat_id"]
            )
            exp_mean_vec = mu_lt_vec + float(args.cycle_time)
            pure_kings_mu = np.ascontiguousarray((exp_mean_vec * mu_d_vec).reshape(n_items, n_days), dtype=np.float64)
            kings_sigma = np.ascontiguousarray(
                np.sqrt(np.maximum(0.0, exp_mean_vec * (std_d_vec ** 2) + var_lt_vec * (mu_d_vec ** 2))).reshape(
                    n_items, n_days
                ),
                dtype=np.float64,
            )
            for scen_name in scenarios:
                ec = econ_arrays_by_prof_scen[(lt_prof_name, scen_name)]
                for beta in budget_grid:
                    b_cap = ec["budgets"][beta]
                    t_c, k_c = solve_kings_newsvendor_matrix(
                        pure_kings_mu, kings_sigma, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "ceil"
                    )
                    _record_policy_run(lt_prof_name, scen_name, beta, "nv_kings_ceil", "pure_kings", t_c, k_c, ec)
                    t_r, k_r = solve_kings_newsvendor_matrix(
                        pure_kings_mu, kings_sigma, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "round"
                    )
                    _record_policy_run(lt_prof_name, scen_name, beta, "nv_kings_round", "pure_kings", t_r, k_r, ec)
        sim_sweep_sec += time.perf_counter() - t_sw
        check_memory_guardrail("after_pure_kings", args.max_worker_ram_gb, logger)

    # ------------------------------------------------------------------
    # MODEL 2: GLM Hurdle + DDLT Convolution -> Multi-Product Newsvendor
    # ------------------------------------------------------------------
    glm_fit_pred_sec = 0.0
    glm_ddlt_sec = 0.0
    if "glm_hurdle" in models_set:
        t_glm0 = time.perf_counter()
        ts_glm = build_section_time_series(
            sales_slice=sales_slice,
            calendar_slice=cal_slice,
            prices_slice=log_price_slice,
            section=sec,
            horizon=args.horizon,
            for_catboost=False,
            downsample_zeros_frac=args.downsample_zeros_frac,
        )
        glm_forecaster = GLMForecaster(
            train_groups=["store_id", "cat_id"],
            hurdle=True,
            velocity_tiers="demand_regime",
            n_jobs=args.n_jobs,
        )
        glm_forecaster.fit(ts_glm)
        pred_glm = glm_forecaster.predict(ts_glm, period=eval_period)
        glm_fit_pred_sec = time.perf_counter() - t_glm0
        fcst_diags.append(
            _compute_forecast_point_diagnostics(pred_glm, "glm_hurdle", store_id, sec.name, args.horizon, eval_start_day)
        )
        for c_id in ("store_id", "item_id"):
            if isinstance(pred_glm[c_id].dtype, pd.CategoricalDtype):
                pred_glm[c_id] = pred_glm[c_id].astype(str)
        pred_glm = pred_glm.sort_values(["store_id", "item_id", "day"], ignore_index=True)
        glm_keep = [
            c
            for c in pred_glm.columns
            if c in ("store_id", "item_id", "cat_id", "day", "target_t_plus_0", "overdispersion", "positive_overdispersion")
            or any(
                c.startswith(f"target_t_plus_{h}_") and c.endswith(("_mu", "_alpha", "_pi", "_lambda"))
                for h in range(args.horizon)
            )
        ]
        pred_glm = pred_glm[list(dict.fromkeys(glm_keep))].copy()
        del ts_glm
        gc.collect()
        check_memory_guardrail("after_glm_fit_and_panel_free", args.max_worker_ram_gb, logger)

        for lt_prof_name, lt_map in lead_time_maps.items():
            t_dg = time.perf_counter()
            ddlt_glm_df = glm_forecaster.compute_ddlt(
                df=pred_glm,
                lead_time=lt_map,
                lead_time_keys=["store_id", "cat_id"],
                cycle_time=args.cycle_time,
                return_distribution=True,
                pred_first_day=False,
            )
            ddlt_glm_df = ddlt_glm_df.sort_values(["store_id", "item_id", "day"], ignore_index=True)
            packed_glm = PackedDDLTBundle.from_distributions(
                ddlt_glm_df["demand_distribution"], n_items=n_items, n_days=n_days
            )
            del ddlt_glm_df
            gc.collect()
            glm_ddlt_sec += time.perf_counter() - t_dg

            t_sw = time.perf_counter()
            for scen_name in scenarios:
                ec = econ_arrays_by_prof_scen[(lt_prof_name, scen_name)]
                for beta in budget_grid:
                    b_cap = ec["budgets"][beta]
                    t_c, k_c = solve_packed_newsvendor_matrix(
                        packed_glm, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "ceil"
                    )
                    _record_policy_run(
                        lt_prof_name, scen_name, beta, "nv_ddlt_glm_hurdle", "glm_hurdle_ddlt", t_c, k_c, ec
                    )
                    if args.include_ddlt_round:
                        t_r, k_r = solve_packed_newsvendor_matrix(
                            packed_glm, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "round"
                        )
                        _record_policy_run(
                            lt_prof_name, scen_name, beta, "nv_ddlt_glm_hurdle_round", "glm_hurdle_ddlt", t_r, k_r, ec
                        )
            sim_sweep_sec += time.perf_counter() - t_sw
            del packed_glm
            gc.collect()

        del pred_glm, glm_forecaster
        gc.collect()
        check_memory_guardrail("after_glm_ddlt_complete", args.max_worker_ram_gb, logger)

    # ------------------------------------------------------------------
    # MODEL 3, 4 & 5: Build Tree Panel Once -> Fit Requested XGBoost Models on GPU
    # ------------------------------------------------------------------
    cb_panel_sec = 0.0
    xgb_m_fit_pred_sec = 0.0
    xgb_q_fit_pred_sec = 0.0
    xgb_ddlt_sec = 0.0
    xch_fit_pred_sec = 0.0
    xch_ddlt_sec = 0.0
    tree_models_needed = models_set & {"xgboost_mean", "xgboost_quantile", "xgb_count_hurdle"}

    if tree_models_needed:
        t_pcb = time.perf_counter()
        ts_cb = build_section_time_series(
            sales_slice=sales_slice,
            calendar_slice=cal_slice,
            prices_slice=log_price_slice,
            section=sec,
            horizon=args.horizon,
            for_catboost=True,
            downsample_zeros_frac=args.downsample_zeros_frac,
        )
        cb_panel_sec = time.perf_counter() - t_pcb
        del cal_slice, log_price_slice
        if "xgb_count_hurdle" not in models_set:
            del sales_slice
        gc.collect()
        check_memory_guardrail("after_tree_panel_build", args.max_worker_ram_gb, logger)

        # 3A. Fit GPU XGBoostMeanForecaster (`count:poisson`):
        if "xgboost_mean" in models_set:
            t_xm0 = time.perf_counter()
            xgb_m_forecaster = XGBoostMeanForecaster(
                objective=args.xgboost_mean_objective,
                xgboost_params={
                    "n_estimators": args.xgboost_mean_iterations,
                    "learning_rate": 0.08,
                    "max_depth": 6,
                    "reg_lambda": 3.0,
                    "device": xgb_device,
                    "nthread": args.n_jobs,
                    "verbose_eval": 100,
                },
            )
            xgb_m_forecaster.fit(ts_cb)
            pred_xgb_m = xgb_m_forecaster.predict(ts_cb, period=eval_period)
            xgb_m_fit_pred_sec = time.perf_counter() - t_xm0
            fcst_diags.append(
                _compute_forecast_point_diagnostics(
                    pred_xgb_m, "xgboost_mean", store_id, sec.name, args.horizon, eval_start_day
                )
            )
            for c_id in ("store_id", "item_id"):
                if isinstance(pred_xgb_m[c_id].dtype, pd.CategoricalDtype):
                    pred_xgb_m[c_id] = pred_xgb_m[c_id].astype(str)
            pred_xgb_m = pred_xgb_m.sort_values(["store_id", "item_id", "day"], ignore_index=True)
            mu_cols = [f"target_t_plus_{h}_mu" for h in range(args.horizon)]
            xgb_mean_panel = pred_xgb_m[["store_id", "item_id", "cat_id", "day", *mu_cols]].copy()
            del pred_xgb_m, xgb_m_forecaster
            gc.collect()

            t_sw = time.perf_counter()
            for lt_prof_name, lt_map in lead_time_maps.items():
                mu_lt_vec, var_lt_vec = _lead_time_mean_var_vectors(
                    base_grid_df, lt_map, lead_time_keys=["store_id", "cat_id"]
                )
                exp_mean_vec = mu_lt_vec + float(args.cycle_time)
                xgb_cs_mu = np.ascontiguousarray(
                    _sum_forecast_over_exposure(xgb_mean_panel, exposure_mean=exp_mean_vec).reshape(n_items, n_days),
                    dtype=np.float64,
                )
                kings_sigma = np.ascontiguousarray(
                    np.sqrt(np.maximum(0.0, exp_mean_vec * (std_d_vec ** 2) + var_lt_vec * (mu_d_vec ** 2))).reshape(
                        n_items, n_days
                    ),
                    dtype=np.float64,
                )
                for scen_name in scenarios:
                    ec = econ_arrays_by_prof_scen[(lt_prof_name, scen_name)]
                    for beta in budget_grid:
                        b_cap = ec["budgets"][beta]
                        t_c, k_c = solve_kings_newsvendor_matrix(
                            xgb_cs_mu, kings_sigma, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "ceil"
                        )
                        _record_policy_run(
                            lt_prof_name, scen_name, beta, "nv_xgb_mean_kings_ceil", "xgboost_mean_kings", t_c, k_c, ec
                        )
                        t_r, k_r = solve_kings_newsvendor_matrix(
                            xgb_cs_mu, kings_sigma, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "round"
                        )
                        _record_policy_run(
                            lt_prof_name, scen_name, beta, "nv_xgb_mean_kings_round", "xgboost_mean_kings", t_r, k_r, ec
                        )
            sim_sweep_sec += time.perf_counter() - t_sw
            del xgb_mean_panel
            gc.collect()
            check_memory_guardrail("after_xgb_mean_complete", args.max_worker_ram_gb, logger)
        del mu_d_vec, std_d_vec

        # 3B. Fit GPU Regime-Routed XGBoost Count + Hurdle (`xgb_count_hurdle`):
        pred_xch = None
        xch_forecaster = None
        if "xgb_count_hurdle" in models_set:
            t_xch0 = time.perf_counter()
            xch_params = {
                "n_estimators": args.xgboost_iterations,
                "learning_rate": 0.08,
                "max_depth": 6,
                "reg_lambda": 3.0,
                "device": xgb_device,
                "nthread": args.n_jobs,
                "verbose_eval": 100,
            }
            xch_forecaster = RegimeRouterForecaster(
                primary_forecaster=XGBoostCountForecaster(
                    distribution="nbinom",
                    hurdle=False,
                    xgboost_params=xch_params,
                ),
                intermittent_forecaster=XGBoostHurdleForecaster(
                    distribution="nbinom",
                    xgboost_params=xch_params,
                ),
                intermittent_regimes=("intermittent", "lumpy"),
                populate_quantiles=False,
            )
            xch_forecaster.fit(ts_cb, history=sales_slice)
            del sales_slice
            pred_xch = xch_forecaster.predict(ts_cb, period=eval_period)
            xch_fit_pred_sec = time.perf_counter() - t_xch0
            fcst_diags.append(
                _compute_forecast_point_diagnostics(
                    pred_xch, "xgb_count_hurdle", store_id, sec.name, args.horizon, eval_start_day
                )
            )
            for c_id in ("store_id", "item_id"):
                if isinstance(pred_xch[c_id].dtype, pd.CategoricalDtype):
                    pred_xch[c_id] = pred_xch[c_id].astype(str)
            pred_xch = pred_xch.sort_values(["store_id", "item_id", "day"], ignore_index=True)
            xch_keep = [
                c
                for c in pred_xch.columns
                if c
                in (
                    *xch_forecaster.ts_id_cols_,
                    "store_id",
                    "item_id",
                    "cat_id",
                    "dept_id",
                    "state_id",
                    "day",
                    "target_t_plus_0",
                    "demand_regime",
                    "demand_regime_name",
                    "zero_freq",
                    "model_route",
                    "best_fit",
                    "distr_param_0",
                    "distr_param_1",
                    "distr_param_2",
                )
                or any(
                    c.startswith(f"target_t_plus_{h}_") and c.endswith(("_mu", "_alpha", "_pi", "_lambda"))
                    for h in range(args.horizon)
                )
            ]
            pred_xch = pred_xch[list(dict.fromkeys(xch_keep))].copy()
            # Free CUDA boosters inside router children before DDLT:
            xch_forecaster.primary_forecaster.model.models.clear()
            xch_forecaster.intermittent_forecaster.model.models.clear()
            gc.collect()
            check_memory_guardrail("after_xgb_count_hurdle_fit", args.max_worker_ram_gb, logger)

        # 3C. Fit GPU XGBoostQuantileForecaster (`multi_output_tree`):
        pred_xgb_q = None
        if "xgboost_quantile" in models_set:
            t_xq0 = time.perf_counter()
            xgb_q_forecaster = XGBoostQuantileForecaster(
                quantiles=DEFAULT_NV_QUANTILES,
                xgboost_params={
                    "n_estimators": args.xgboost_iterations,
                    "learning_rate": 0.08,
                    "max_depth": 6,
                    "reg_lambda": 3.0,
                    "device": xgb_device,
                    "multi_strategy": "multi_output_tree",
                    "nthread": args.n_jobs,
                    "verbose_eval": 100,
                },
            )
            xgb_q_forecaster.fit(ts_cb)
            pred_xgb_q = xgb_q_forecaster.predict(ts_cb, period=eval_period)
            xgb_q_fit_pred_sec = time.perf_counter() - t_xq0
            fcst_diags.append(
                _compute_forecast_point_diagnostics(
                    pred_xgb_q, "xgboost_quantile", store_id, sec.name, args.horizon, eval_start_day
                )
            )
            xgb_target_cols = list(xgb_q_forecaster.model.target_cols)
            xgb_quantiles = tuple(xgb_q_forecaster.model.quantiles)
            xgb_q_cols = [col for target in xgb_target_cols for col in xgb_q_forecaster.model.quantile_cols(target)]
            xgb_tol = float(xgb_q_forecaster.tol)

            for c_id in ("store_id", "item_id"):
                if isinstance(pred_xgb_q[c_id].dtype, pd.CategoricalDtype):
                    pred_xgb_q[c_id] = pred_xgb_q[c_id].astype(str)
            pred_xgb_q = pred_xgb_q.sort_values(["store_id", "item_id", "day"], ignore_index=True)
            pred_xgb_q = pred_xgb_q[list(dict.fromkeys(["store_id", "item_id", "cat_id", "day", *xgb_q_cols]))].copy()
            del xgb_q_forecaster

        # Release ALL tree training data before starting Numba DDLT convolutions:
        del ts_cb
        gc.collect()
        check_memory_guardrail("after_tree_fit_and_panel_free", args.max_worker_ram_gb, logger)

        if pred_xch is not None and xch_forecaster is not None:
            for lt_prof_name, lt_map in lead_time_maps.items():
                t_dch = time.perf_counter()
                ddlt_xch_df = xch_forecaster.compute_ddlt(
                    df=pred_xch,
                    lead_time=lt_map,
                    lead_time_keys=["store_id", "cat_id"],
                    cycle_time=args.cycle_time,
                    return_distribution=True,
                    pred_first_day=False,
                )
                ddlt_xch_df = ddlt_xch_df.sort_values(["store_id", "item_id", "day"], ignore_index=True)
                packed_xch = PackedDDLTBundle.from_distributions(
                    ddlt_xch_df["demand_distribution"], n_items=n_items, n_days=n_days
                )
                del ddlt_xch_df
                gc.collect()
                xch_ddlt_sec += time.perf_counter() - t_dch

                t_sw = time.perf_counter()
                for scen_name in scenarios:
                    ec = econ_arrays_by_prof_scen[(lt_prof_name, scen_name)]
                    for beta in budget_grid:
                        b_cap = ec["budgets"][beta]
                        t_c, k_c = solve_packed_newsvendor_matrix(
                            packed_xch, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "ceil"
                        )
                        _record_policy_run(
                            lt_prof_name,
                            scen_name,
                            beta,
                            "nv_ddlt_xgb_count_hurdle",
                            "xgb_count_hurdle_ddlt",
                            t_c,
                            k_c,
                            ec,
                        )
                        if args.include_ddlt_round:
                            t_r, k_r = solve_packed_newsvendor_matrix(
                                packed_xch, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "round"
                            )
                            _record_policy_run(
                                lt_prof_name,
                                scen_name,
                                beta,
                                "nv_ddlt_xgb_count_hurdle_round",
                                "xgb_count_hurdle_ddlt",
                                t_r,
                                k_r,
                                ec,
                            )
                sim_sweep_sec += time.perf_counter() - t_sw
                del packed_xch
                gc.collect()
            del pred_xch, xch_forecaster
            gc.collect()

        if pred_xgb_q is not None:
            for lt_prof_name, lt_map in lead_time_maps.items():
                t_dx = time.perf_counter()
                ddlt_xgb_df = _apply_ddlt_across_groups(
                    predictions=pred_xgb_q,
                    lead_time=lt_map,
                    lead_time_keys=["store_id", "cat_id"],
                    service_levels=None,
                    return_distribution=True,
                    group_fn=lambda gdf, lt_distr: DDLTCalculator(
                        lt_distr, args.cycle_time, tol=xgb_tol
                    ).from_quantiles_group(
                        gdf,
                        lt_distr,
                        xgb_target_cols,
                        xgb_quantiles,
                        return_distribution=True,
                        pred_first_day=False,
                        period_col="day",
                    ),
                )
                ddlt_xgb_df = ddlt_xgb_df.sort_values(["store_id", "item_id", "day"], ignore_index=True)
                packed_xgb = PackedDDLTBundle.from_distributions(
                    ddlt_xgb_df["demand_distribution"], n_items=n_items, n_days=n_days
                )
                del ddlt_xgb_df
                gc.collect()
                xgb_ddlt_sec += time.perf_counter() - t_dx

                t_sw = time.perf_counter()
                for scen_name in scenarios:
                    ec = econ_arrays_by_prof_scen[(lt_prof_name, scen_name)]
                    for beta in budget_grid:
                        b_cap = ec["budgets"][beta]
                        t_c, k_c = solve_packed_newsvendor_matrix(
                            packed_xgb, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "ceil"
                        )
                        _record_policy_run(
                            lt_prof_name, scen_name, beta, "nv_ddlt_xgboost", "xgboost_quantile_ddlt", t_c, k_c, ec
                        )
                        if args.include_ddlt_round:
                            t_r, k_r = solve_packed_newsvendor_matrix(
                                packed_xgb, ec["sp_mat"], ec["pc_vec"], ec["sh_vec"], b_cap, ec["sv_vec"], "round"
                            )
                            _record_policy_run(
                                lt_prof_name,
                                scen_name,
                                beta,
                                "nv_ddlt_xgboost_round",
                                "xgboost_quantile_ddlt",
                                t_r,
                                k_r,
                                ec,
                            )
                sim_sweep_sec += time.perf_counter() - t_sw
                del packed_xgb
                gc.collect()
            del pred_xgb_q
            gc.collect()
    else:
        del sales_slice, cal_slice, log_price_slice, mu_d_vec, std_d_vec
        gc.collect()

    snap_end = check_memory_guardrail("worker_complete", args.max_worker_ram_gb, logger)
    sec_total_sec = time.perf_counter() - sec_t0

    sec_ov_df = pd.DataFrame(sec_overall_rows)
    sec_cat_df = pd.DataFrame(sec_cat_rows)
    sec_reg_df = pd.DataFrame(sec_reg_rows)
    sec_diag_df = pd.DataFrame(fcst_diags)
    timing_row: dict[str, Any] = {
        "store_id": store_id,
        "section": sec.name,
        "n_skus": n_items,
        "glm_hurdle_fit_pred_s": round(glm_fit_pred_sec, 2),
        "glm_hurdle_ddlt_s": round(glm_ddlt_sec, 2),
        "tree_panel_build_s": round(cb_panel_sec, 2),
        "xgboost_quantile_fit_pred_s": round(xgb_q_fit_pred_sec, 2),
        "xgboost_quantile_ddlt_s": round(xgb_ddlt_sec, 2),
        "xgboost_mean_fit_pred_s": round(xgb_m_fit_pred_sec, 2),
        "xgb_count_hurdle_fit_pred_s": round(xch_fit_pred_sec, 2),
        "xgb_count_hurdle_ddlt_s": round(xch_ddlt_sec, 2),
        "newsvendor_and_sim_sweep_s": round(sim_sweep_sec, 2),
        "n_newsvendor_sim_runs": len(sec_ov_df),
        "peak_commit_mb": round(snap_end["peak_commit_mb"], 1),
        "section_total_s": round(sec_total_sec, 2),
    }

    if args.merge_from_dir is not None:
        m_ckpt = Path(args.merge_from_dir) / "checkpoints" / f"{store_id}_{sec.name}"
        m_ov = m_ckpt.with_name(f"{m_ckpt.name}_overall.csv")
        if m_ov.exists():
            prev_ov = pd.read_csv(m_ov)
            sec_ov_df = (
                pd.concat([prev_ov, sec_ov_df], ignore_index=True)
                .drop_duplicates(
                    subset=[
                        "store_id",
                        "section_id",
                        "section",
                        "lead_time_profile",
                        "economic_scenario",
                        "budget_regime",
                        "policy",
                    ],
                    keep="last",
                )
                .reset_index(drop=True)
            )
        m_cat = m_ckpt.with_name(f"{m_ckpt.name}_cat.csv")
        if m_cat.exists():
            prev_cat = pd.read_csv(m_cat)
            sec_cat_df = (
                pd.concat([prev_cat, sec_cat_df], ignore_index=True)
                .drop_duplicates(
                    subset=[
                        "store_id",
                        "section_id",
                        "section",
                        "lead_time_profile",
                        "economic_scenario",
                        "budget_regime",
                        "cat_id",
                        "policy",
                    ],
                    keep="last",
                )
                .reset_index(drop=True)
            )
        m_reg = m_ckpt.with_name(f"{m_ckpt.name}_regime.csv")
        if m_reg.exists():
            prev_reg = pd.read_csv(m_reg)
            sec_reg_df = (
                pd.concat([prev_reg, sec_reg_df], ignore_index=True)
                .drop_duplicates(
                    subset=[
                        "store_id",
                        "section_id",
                        "section",
                        "lead_time_profile",
                        "economic_scenario",
                        "budget_regime",
                        "demand_regime_name",
                        "policy",
                    ],
                    keep="last",
                )
                .reset_index(drop=True)
            )
        m_diag = m_ckpt.with_name(f"{m_ckpt.name}_fcst_diag.csv")
        if m_diag.exists():
            prev_diag = pd.read_csv(m_diag)
            sec_diag_df = (
                pd.concat([prev_diag, sec_diag_df], ignore_index=True)
                .drop_duplicates(subset=["store_id", "section", "model"], keep="last")
                .reset_index(drop=True)
            )
        m_tim = m_ckpt.with_name(f"{m_ckpt.name}_timing.csv")
        if m_tim.exists():
            prev_t = pd.read_csv(m_tim).to_dict(orient="records")[0]
            for k_col, v_val in prev_t.items():
                if k_col not in ("n_newsvendor_sim_runs", "peak_commit_mb", "section_total_s") and (
                    timing_row.get(k_col, 0.0) in (0, 0.0)
                ):
                    timing_row[k_col] = v_val
            timing_row["n_newsvendor_sim_runs"] = len(sec_ov_df)

    sec_ov_df.to_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_overall.csv"), index=False)
    sec_cat_df.to_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_cat.csv"), index=False)
    sec_reg_df.to_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_regime.csv"), index=False)
    sec_diag_df.to_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_fcst_diag.csv"), index=False)
    pd.DataFrame([timing_row]).to_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_timing.csv"), index=False)
    ckpt_prefix.with_name(f"{ckpt_prefix.name}_done.flag").write_text("ok", encoding="utf-8")

    logger.info(
        "Completed [%s | %s] in %.2fs (PeakCommit=%.0f MB) | GLM=%.1fs+%.1fs, XGB-Mean=%.1fs, XGB-CH=%.1fs+%.1fs, XGB-Q=%.1fs+%.1fs, %d Rows=%.2fs",
        store_id,
        sec.name,
        sec_total_sec,
        snap_end["peak_commit_mb"],
        glm_fit_pred_sec,
        glm_ddlt_sec,
        xgb_m_fit_pred_sec,
        xch_fit_pred_sec,
        xch_ddlt_sec,
        xgb_q_fit_pred_sec,
        xgb_ddlt_sec,
        len(sec_ov_df),
        sim_sweep_sec,
    )


# =============================================================================
# Lightweight Parent Coordinator (Spawns Isolated Memory-Capped Section Workers)
# =============================================================================


def main() -> None:
    args = parse_args()
    if args._worker_store is not None and args._worker_section_idx is not None:
        run_single_section_worker(args)
        return

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(level=args.log_level, log_file=out_dir / "newsvendor_cost_simulation.log")

    stores = list(ALL_M5_STORES) if "all" in [s.lower() for s in args.stores] else list(dict.fromkeys(args.stores))
    sim_total_days = int(args.warmup_days) + int(args.test_days)
    data_dir = Path(args.data_dir)
    bench_t0 = time.perf_counter()

    logger.info("==========================================================================")
    logger.info("Coordinator: Multi-Product Newsvendor Cost Benchmark (Subprocess-Isolated)")
    logger.info("  Stores              : %s", stores)
    logger.info("  Holding Horizon     : %s", args.holding_horizon)
    logger.info("  Worker RAM Cap      : %.1f GB (Win32 Job Object Kernel Limit)", args.max_worker_ram_gb)
    logger.info("  Output Directory    : %s (resume=%s)", out_dir, args.resume)
    logger.info("==========================================================================")

    sec_overall_frames: list[pd.DataFrame] = []
    sec_cat_frames: list[pd.DataFrame] = []
    sec_regime_frames: list[pd.DataFrame] = []
    sec_fcst_diag_frames: list[pd.DataFrame] = []
    sec_timing_rows: list[dict[str, Any]] = []

    base_argv = [a for a in sys.argv[1:]]

    for store_id in stores:
        day_col_df = pd.read_parquet(data_dir / f"sales_data_{store_id}.parquet", columns=["day"])
        min_day = int(day_col_df["day"].min())
        max_day = int(day_col_df["day"].max())
        del day_col_df

        sections = build_m5_sections(
            min_day=min_day,
            max_day=max_day,
            train_days=args.train_days,
            test_days=sim_total_days,
            step_days=args.step_days,
            max_sections=args.max_sections,
        )

        for sec_idx, sec in enumerate(sections):
            ckpt_prefix = ckpt_dir / f"{store_id}_{sec.name}"
            done_flag = ckpt_prefix.with_name(f"{ckpt_prefix.name}_done.flag")
            if args.resume and done_flag.exists():
                logger.info("Skipping completed section [%s | %s]", store_id, sec.name)
            else:
                if done_flag.exists():
                    done_flag.unlink()
                cmd = [
                    sys.executable,
                    "-u",
                    str(Path(__file__).resolve()),
                    *base_argv,
                    "--_worker-store",
                    store_id,
                    "--_worker-section-idx",
                    str(sec_idx),
                ]
                logger.info("Spawning isolated worker for [%s | %s]...", store_id, sec.name)
                proc = subprocess.run(cmd, check=False)
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Worker for [{store_id} | {sec.name}] exited with code {proc.returncode}. "
                        f"Check {out_dir / 'newsvendor_cost_simulation.log'} for details."
                    )

            sec_overall_frames.append(pd.read_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_overall.csv")))
            sec_cat_frames.append(pd.read_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_cat.csv")))
            sec_regime_frames.append(pd.read_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_regime.csv")))
            sec_fcst_diag_frames.append(pd.read_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_fcst_diag.csv")))
            sec_timing_rows.extend(
                pd.read_csv(ckpt_prefix.with_name(f"{ckpt_prefix.name}_timing.csv")).to_dict(orient="records")
            )

    by_sec_df = pd.concat(sec_overall_frames, ignore_index=True)
    by_sec_df.to_csv(out_dir / "newsvendor_cost_by_section.csv", index=False)

    summary_df = aggregate_cost_across_sections(by_sec_df)
    summary_df.to_csv(out_dir / "newsvendor_cost_summary.csv", index=False)

    by_cat_df = aggregate_cost_across_sections(
        pd.concat(sec_cat_frames, ignore_index=True), extra_group_cols=["cat_id"]
    )
    by_cat_df.to_csv(out_dir / "newsvendor_cost_by_cat.csv", index=False)

    by_reg_df = aggregate_cost_across_sections(
        pd.concat(sec_regime_frames, ignore_index=True), extra_group_cols=["demand_regime_name"]
    )
    by_reg_df.to_csv(out_dir / "newsvendor_cost_by_regime.csv", index=False)

    pd.concat(sec_fcst_diag_frames, ignore_index=True).to_csv(out_dir / "forecast_point_diagnostics.csv", index=False)
    pd.DataFrame(sec_timing_rows).to_csv(out_dir / "section_runtimes.csv", index=False)

    focus = summary_df[
        (summary_df["economic_scenario"] == "retail_realistic")
        & (
            summary_df["lead_time_profile"] == "short_concentrated"
            if "lead_time_profile" in summary_df.columns
            else True
        )
    ]
    if not focus.empty:
        cols_show = [
            "budget_regime",
            "policy",
            "total_operational_cost",
            "total_holding_cost",
            "total_underage_cost",
            "cost_saving_pct_vs_kings_ceil",
            "total_accrual_profit",
            "fill_rate",
            "avg_on_hand",
            "mean_shadow_price_k",
        ]
        logger.info(
            "\n=== Headline Summary: retail_realistic | short_concentrated ===\n%s",
            focus[[c for c in cols_show if c in focus.columns]]
            .sort_values(["budget_regime", "total_operational_cost"])
            .to_string(index=False),
        )

    logger.info(
        "All multi-product newsvendor cost tables saved to %s in %.2fs.",
        out_dir,
        time.perf_counter() - bench_t0,
    )
    if not args.no_report:
        try:
            from opti_stock.reporting import build_newsvendor_report

            rep_p, sld_p = build_newsvendor_report(out_dir, generate_slides=not args.no_slides)
            logger.info("Auto-generated SvgFlow HTML report: %s%s", rep_p, f" and slides: {sld_p}" if sld_p else "")
        except Exception as exc:  # pragma: no cover
            logger.warning("Skipped automatic SvgFlow report generation: %s", exc)


if __name__ == "__main__":
    main()
