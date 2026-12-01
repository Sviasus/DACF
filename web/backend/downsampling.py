"""
Diezmado Min-Max preservador de picos R fetales y maternos para CardioFetal Web.

Reduce ventanas clínicas de 60 s a 1000 Hz (180,000 escalares en 3 series) a ~6,000
puntos (~30 KB comprimido con GZip) garantizando coincidencia geométrica exacta
entre los marcadores `fqrs_peaks_t` / `fqrs_peaks_val` y los vértices presentes en
los arreglos `t` y `fecg_isolated`.
"""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def _sanitizar_serie_1d(arr: Any, n_limit: Optional[int] = None) -> np.ndarray:
    """Convierte una entrada en vector 1D float64 finito (NaN/Inf -> 0.0)."""
    if arr is None:
        return np.empty(0, dtype=np.float64)
    vec = np.asarray(arr, dtype=np.float64)
    if vec.ndim == 2:
        vec = vec[:, 0] if vec.shape[1] > 0 else np.empty(0, dtype=np.float64)
    elif vec.ndim > 2:
        vec = vec.ravel()
    if n_limit is not None and len(vec) > n_limit:
        vec = vec[:n_limit]
    if vec.size == 0:
        return np.empty(0, dtype=np.float64)
    return np.nan_to_num(vec, nan=0.0, posinf=0.0, neginf=0.0)


def _filtrar_indices_picos(peaks: Any, n_pts: int) -> np.ndarray:
    """Extrae índices enteros únicos ordenados dentro de `[0, n_pts)`."""
    if peaks is None or n_pts <= 0:
        return np.empty(0, dtype=np.int64)
    arr = np.asarray(peaks)
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    arr_int = np.asarray(np.rint(arr.ravel()), dtype=np.int64)
    valid = arr_int[(arr_int >= 0) & (arr_int < n_pts)]
    if valid.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(valid)


def _extraer_indices_minmax_bloques(
    fecg: np.ndarray,
    abd_ch1: np.ndarray,
    n_blocks: int,
    abd_top_fraction: float = 0.12,
) -> np.ndarray:
    """
    Extrae `argmin` y `argmax` por bloques sobre `fecg` y añade los extremos locales
    más relevantes de `abd_ch1` (complejos mQRS y transitorios de alta excursión).
    """
    n_pts = len(fecg)
    if n_pts <= 2 or n_blocks <= 0:
        return np.arange(n_pts, dtype=np.int64)

    n_blocks = min(n_blocks, n_pts // 2)
    edges = np.linspace(0, n_pts, n_blocks + 1, dtype=np.int64)

    # Vía rápida vectorizada cuando todos los bloques tienen tamaño uniforme o casi uniforme
    collected: list[np.ndarray] = []

    # Pre-reservar 2 índices por bloque para fecg (min y max en orden temporal)
    fecg_extrema = np.empty(2 * n_blocks, dtype=np.int64)
    abd_ptp = np.zeros(n_blocks, dtype=np.float64)
    abd_mins = np.zeros(n_blocks, dtype=np.int64)
    abd_maxs = np.zeros(n_blocks, dtype=np.int64)
    has_abd = len(abd_ch1) == n_pts

    write_pos = 0
    for b in range(n_blocks):
        s = int(edges[b])
        e = int(edges[b + 1])
        if e <= s:
            continue
        seg_f = fecg[s:e]
        i_min = s + int(np.argmin(seg_f))
        i_max = s + int(np.argmax(seg_f))
        if i_min <= i_max:
            fecg_extrema[write_pos] = i_min
            fecg_extrema[write_pos + 1] = i_max
        else:
            fecg_extrema[write_pos] = i_max
            fecg_extrema[write_pos + 1] = i_min
        write_pos += 2

        if has_abd:
            seg_a = abd_ch1[s:e]
            a_min_rel = int(np.argmin(seg_a))
            a_max_rel = int(np.argmax(seg_a))
            abd_mins[b] = s + a_min_rel
            abd_maxs[b] = s + a_max_rel
            abd_ptp[b] = float(seg_a[a_max_rel] - seg_a[a_min_rel])

    collected.append(fecg_extrema[:write_pos])

    if has_abd and abd_top_fraction > 0.0 and n_blocks > 0:
        k_top = max(1, int(round(n_blocks * abd_top_fraction)))
        if k_top < n_blocks:
            top_blocks = np.argpartition(abd_ptp, -k_top)[-k_top:]
        else:
            top_blocks = np.arange(n_blocks, dtype=np.int64)
        collected.append(abd_mins[top_blocks])
        collected.append(abd_maxs[top_blocks])

    return np.unique(np.concatenate(collected))


def downsample_clinical_waveforms(
    fecg_ica: Any,
    sig_filtrada: Any,
    picos_fqrs: Any,
    picos_maternos: Any,
    fs: float = 1000.0,
    t_offset_s: float = 0.0,
    target_points: int = 6000,
    time_decimals: int = 4,
    amp_decimals: int = 4,
) -> dict[str, Any]:
    """
    Construye el objeto `waveforms` del contrato API mediante diezmado Min-Max por bloques
    unido explícitamente (`np.union1d`) con todos los índices exactos de `picos_fqrs` y
    `picos_maternos` en `[0, n_pts)`.

    Garantías matemáticas:
    1. Todo índice `p` en `picos_fqrs` pertenece a los índices muestreados:
       `(fqrs_peaks_t[k], fqrs_peaks_val[k])` coincide exactamente con un vértice real
       `(t[idx], fecg_isolated[idx])`.
    2. Todo índice `m` en `picos_maternos` pertenece a los índices muestreados.
    3. Todos los valores exportados son números finitos redondeados (sin NaN ni Inf).
    """
    fs_safe = float(fs) if (fs is not None and np.isfinite(fs) and fs > 0.0) else 1000.0
    offset_safe = float(t_offset_s) if (t_offset_s is not None and np.isfinite(t_offset_s)) else 0.0

    fecg_clean = _sanitizar_serie_1d(fecg_ica)
    abd_raw = _sanitizar_serie_1d(sig_filtrada)

    if fecg_clean.size == 0 and abd_raw.size == 0:
        return {
            "t_offset_s": round(offset_safe, time_decimals),
            "duration_s": 0.0,
            "original_fs": round(fs_safe, 2),
            "effective_points": 0,
            "t": [],
            "abdominal_ch1": [],
            "fecg_isolated": [],
            "fqrs_peaks_t": [],
            "fqrs_peaks_val": [],
            "mqrs_peaks_t": [],
        }

    if fecg_clean.size == 0:
        fecg_clean = np.zeros_like(abd_raw)
    elif abd_raw.size == 0:
        abd_raw = np.zeros_like(fecg_clean)

    n_pts = int(min(len(fecg_clean), len(abd_raw)))
    fecg_clean = fecg_clean[:n_pts]
    abd_clean = abd_raw[:n_pts]

    fqrs_idx = _filtrar_indices_picos(picos_fqrs, n_pts)
    mqrs_idx = _filtrar_indices_picos(picos_maternos, n_pts)

    if n_pts <= target_points:
        selected_idx = np.arange(n_pts, dtype=np.int64)
    else:
        # Reservar margen para extremos de abdominal_ch1 + unión exacta de picos fQRS/mQRS
        reserved_budget = len(fqrs_idx) + len(mqrs_idx) + 2
        n_blocks = max(250, (max(1000, target_points - reserved_budget)) // 2)
        # Ajustar ligeramente para que unión con top extremos abdominales ronde ~6,000 puntos
        n_blocks = int(round(n_blocks * 0.92))

        block_idx = _extraer_indices_minmax_bloques(
            fecg=fecg_clean,
            abd_ch1=abd_clean,
            n_blocks=n_blocks,
            abd_top_fraction=0.12,
        )
        endpoints = np.array([0, n_pts - 1], dtype=np.int64)
        peaks_union = np.union1d(fqrs_idx, mqrs_idx)
        selected_idx = np.union1d(np.union1d(block_idx, endpoints), peaks_union)

    t_sel = np.round(offset_safe + (selected_idx.astype(np.float64) / fs_safe), time_decimals)
    abd_sel = np.round(abd_clean[selected_idx], amp_decimals)
    fecg_sel = np.round(fecg_clean[selected_idx], amp_decimals)

    fqrs_t = np.round(offset_safe + (fqrs_idx.astype(np.float64) / fs_safe), time_decimals)
    fqrs_val = np.round(fecg_clean[fqrs_idx], amp_decimals)
    mqrs_t = np.round(offset_safe + (mqrs_idx.astype(np.float64) / fs_safe), time_decimals)

    duration_s = round(float(n_pts) / fs_safe, 3)

    return {
        "t_offset_s": round(offset_safe, time_decimals),
        "duration_s": duration_s,
        "original_fs": round(fs_safe, 2),
        "effective_points": int(len(selected_idx)),
        "t": t_sel.tolist(),
        "abdominal_ch1": abd_sel.tolist(),
        "fecg_isolated": fecg_sel.tolist(),
        "fqrs_peaks_t": fqrs_t.tolist(),
        "fqrs_peaks_val": fqrs_val.tolist(),
        "mqrs_peaks_t": mqrs_t.tolist(),
    }
