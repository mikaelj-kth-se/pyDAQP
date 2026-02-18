from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


INF = 1e20


@dataclass(frozen=True)
class BenchmarkCase:
    name: str
    data: Dict[str, Any]
    source: str


def iter_maros_mat_cases(
    *,
    root: Path,
    max_cases: Optional[int] = None,
    max_n: Optional[int] = 60,
    max_m: Optional[int] = 240,
    names: Optional[Sequence[str]] = None,
) -> List[BenchmarkCase]:
    try:
        from scipy.io import loadmat  # type: ignore
        from scipy import sparse as sp  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency guard
        raise RuntimeError("scipy is required for Maros .mat import") from exc

    wanted = None if names is None else {str(n).upper() for n in names}
    mats = sorted(root.glob("*.mat"))
    out: List[BenchmarkCase] = []
    for p in mats:
        stem = p.stem.upper()
        if wanted is not None and stem not in wanted:
            continue
        d = loadmat(p)
        if "P" not in d or "q" not in d or "A" not in d or "l" not in d or "u" not in d:
            continue

        P_raw = d["P"]
        A_raw = d["A"]
        P = P_raw.astype(float).toarray() if sp.issparse(P_raw) else np.array(P_raw, dtype=float)
        A = A_raw.astype(float).toarray() if sp.issparse(A_raw) else np.array(A_raw, dtype=float)
        q = np.array(d["q"], dtype=float).reshape(-1)
        l = np.array(d["l"], dtype=float).reshape(-1)
        u = np.array(d["u"], dtype=float).reshape(-1)

        n = int(P.shape[0])
        m = int(A.shape[0])
        if max_n is not None and n > max_n:
            continue
        if max_m is not None and m > max_m:
            continue

        case = {
            "H": _symmetrize_psd(P).tolist(),
            "f": q.tolist(),
            "A": A.tolist(),
            "blower": _finite_bounds(l).tolist(),
            "bupper": _finite_bounds(u).tolist(),
            "x0": np.zeros(n, dtype=float).tolist(),
        }
        out.append(BenchmarkCase(name=f"maros_{p.stem.lower()}", data=case, source="maros"))
        if max_cases is not None and len(out) >= max_cases:
            break
    return out


def generate_random_convex_cases(
    *,
    count: int,
    n: int,
    m: int,
    seed: int = 1,
) -> List[BenchmarkCase]:
    rng = np.random.default_rng(seed)
    out: List[BenchmarkCase] = []
    for k in range(count):
        M = rng.standard_normal((n, n))
        H = (M.T @ M) + 1e-2 * np.eye(n)
        f = rng.standard_normal(n)
        A = rng.standard_normal((m, n))
        center = rng.standard_normal(n)
        Ax = A @ center
        slack = 0.2 + np.abs(rng.standard_normal(m))
        bupper = Ax + slack
        blower = Ax - slack
        out.append(
            BenchmarkCase(
                name=f"rand_n{n}_m{m}_{k:04d}",
                data={
                    "H": H.tolist(),
                    "f": f.tolist(),
                    "A": A.tolist(),
                    "blower": blower.tolist(),
                    "bupper": bupper.tolist(),
                    "x0": np.zeros(n, dtype=float).tolist(),
                },
                source="random",
            )
        )
    return out


def generate_osqp_lasso_cases(
    *,
    count: int,
    n_features: int = 8,
    m_factor: int = 6,
    seed: int = 1,
) -> List[BenchmarkCase]:
    rng = np.random.default_rng(seed)
    out: List[BenchmarkCase] = []
    m = int(m_factor * n_features)
    for k in range(count):
        Adata = rng.standard_normal((m, n_features))
        x_true = (rng.random(n_features) > 0.5).astype(float) * rng.standard_normal(n_features)
        x_true /= np.sqrt(max(n_features, 1))
        b = Adata @ x_true + 0.05 * rng.standard_normal(m)
        lam = 0.1 * np.linalg.norm(Adata.T @ b, ord=np.inf)

        # Variables z = [x, y, t] with y = A x - b and -t <= x <= t.
        n = n_features + m + n_features
        P = np.zeros((n, n), dtype=float)
        P[n_features : n_features + m, n_features : n_features + m] = 2.0 * np.eye(m)
        q = np.concatenate(
            [
                np.zeros(n_features + m, dtype=float),
                lam * np.ones(n_features, dtype=float),
            ]
        )

        I = np.eye(n_features)
        O_nm = np.zeros((n_features, m), dtype=float)
        Aeq = np.hstack([Adata, -np.eye(m), np.zeros((m, n_features))])
        A1 = np.hstack([I, O_nm, -I])
        A2 = np.hstack([I, O_nm, I])
        A = np.vstack([Aeq, A1, A2])
        lower = np.concatenate([b, -INF * np.ones(n_features), np.zeros(n_features)])
        upper = np.concatenate([b, np.zeros(n_features), INF * np.ones(n_features)])

        out.append(
            BenchmarkCase(
                name=f"osqp_lasso_n{n_features}_{k:04d}",
                data={
                    "H": P.tolist(),
                    "f": q.tolist(),
                    "A": A.tolist(),
                    "blower": lower.tolist(),
                    "bupper": upper.tolist(),
                    "x0": np.zeros(n, dtype=float).tolist(),
                },
                source="osqp_lasso",
            )
        )
    return out


def generate_hpipm_mpc_cases(
    *,
    count: int,
    nx: int = 4,
    nu: int = 2,
    horizon: int = 4,
    seed: int = 1,
) -> List[BenchmarkCase]:
    rng = np.random.default_rng(seed)
    out: List[BenchmarkCase] = []
    n_state = (horizon + 1) * nx
    n_input = horizon * nu
    n = n_state + n_input

    for k in range(count):
        A_dyn = np.eye(nx) + 0.05 * rng.standard_normal((nx, nx))
        eig = np.linalg.eigvals(A_dyn)
        max_abs = max(np.max(np.abs(eig)), 1e-9)
        A_dyn /= (1.05 * max_abs)
        B_dyn = 0.2 * rng.standard_normal((nx, nu))

        Q = np.diag(0.1 + rng.random(nx))
        R = np.diag(0.1 + rng.random(nu))
        QN = 2.0 * Q

        P = np.zeros((n, n), dtype=float)
        for t in range(horizon):
            i0 = t * nx
            P[i0 : i0 + nx, i0 : i0 + nx] = 2.0 * Q
        P[horizon * nx : (horizon + 1) * nx, horizon * nx : (horizon + 1) * nx] = 2.0 * QN
        off = n_state
        for t in range(horizon):
            j0 = off + t * nu
            P[j0 : j0 + nu, j0 : j0 + nu] = 2.0 * R

        q = np.zeros(n, dtype=float)

        # Equality dynamics rows: x_{t+1} - A x_t - B u_t = 0, and x_0 = x_init.
        x_init = 0.2 * rng.standard_normal(nx)
        rows: List[np.ndarray] = []
        lower: List[float] = []
        upper: List[float] = []

        for i in range(nx):
            row = np.zeros(n, dtype=float)
            row[i] = 1.0
            rows.append(row)
            lower.append(float(x_init[i]))
            upper.append(float(x_init[i]))

        for t in range(horizon):
            for i in range(nx):
                row = np.zeros(n, dtype=float)
                row[(t + 1) * nx + i] = 1.0
                row[t * nx : (t + 1) * nx] -= A_dyn[i, :]
                row[n_state + t * nu : n_state + (t + 1) * nu] -= B_dyn[i, :]
                rows.append(row)
                lower.append(0.0)
                upper.append(0.0)

        x_lb = -1.0 - 0.2 * rng.random(n_state)
        x_ub = 1.0 + 0.2 * rng.random(n_state)
        u_lb = -0.5 - 0.2 * rng.random(n_input)
        u_ub = 0.5 + 0.2 * rng.random(n_input)

        out.append(
            BenchmarkCase(
                name=f"hpipm_mpc_nx{nx}_nu{nu}_T{horizon}_{k:04d}",
                data={
                    "H": _symmetrize_psd(P).tolist(),
                    "f": q.tolist(),
                    "A": np.vstack(rows).tolist(),
                    "blower": np.array(lower, dtype=float).tolist(),
                    "bupper": np.array(upper, dtype=float).tolist(),
                    "xlower": np.concatenate([x_lb, u_lb]).tolist(),
                    "xupper": np.concatenate([x_ub, u_ub]).tolist(),
                    "x0": np.zeros(n, dtype=float).tolist(),
                },
                source="hpipm_mpc",
            )
        )

    return out


def write_cases(cases: Iterable[BenchmarkCase], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for case in cases:
        p = out_dir / f"{case.name}.json"
        p.write_text(json.dumps(case.data, indent=2), encoding="utf-8")
        written.append(p)
    return written


def _finite_bounds(v: np.ndarray) -> np.ndarray:
    a = np.array(v, dtype=float).reshape(-1)
    a = np.where(np.isposinf(a), INF, a)
    a = np.where(np.isneginf(a), -INF, a)
    return a


def _symmetrize_psd(H: np.ndarray) -> np.ndarray:
    S = 0.5 * (H + H.T)
    d = np.diag(S).copy()
    d = np.maximum(d, 1e-12)
    np.fill_diagonal(S, d)
    return S
