"""Equivalence class detection via column collinearity — Stage 7.

Two parameters are "not distinguishable with current sensors" if their
sensitivity columns in S are nearly parallel:
  |<S_i, S_j>| / (||S_i|| ||S_j||) ≥ threshold (default 0.99)

Equivalence classes are connected components in the collinearity graph.
Their combined explained share is reported; splitting it among members
is statistically unwarranted and misleading.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from equation_graph_rca.config.settings import IdentifiabilityConfig

logger = logging.getLogger(__name__)


@dataclass
class EquivalenceClass:
    """A group of parameters indistinguishable from each other."""

    members: list[str]
    max_collinearity: float   # maximum pairwise |cosine| within the group
    note: str = ""


def build_collinearity_matrix(
    S_flat: np.ndarray,
    param_names: list[str],
) -> np.ndarray:
    """Compute pairwise normalised inner products between S columns.

    Args:
        S_flat: Shape (n_rows, P) — flattened sensitivity matrix.
        param_names: Length-P parameter names.

    Returns:
        Symmetric matrix C of shape (P, P) where C[i,j] = |<S_i,S_j>|/(||S_i||·||S_j||).
    """
    P = S_flat.shape[1]
    norms = np.linalg.norm(S_flat, axis=0)   # (P,)
    norms = np.where(norms > 1e-12, norms, 1.0)

    S_normed = S_flat / norms[np.newaxis, :]   # (n_rows, P), unit columns
    C = np.abs(S_normed.T @ S_normed)          # (P, P), symmetric
    np.fill_diagonal(C, 1.0)                   # self-similarity = 1
    return C


def detect_equivalence_classes(
    S_flat: np.ndarray,
    param_names: list[str],
    cfg: IdentifiabilityConfig,
) -> tuple[list[EquivalenceClass], np.ndarray]:
    """Group collinear parameters into equivalence classes.

    Uses connected-component grouping on the collinearity graph
    (edge iff C[i,j] ≥ threshold).

    Args:
        S_flat: Shape (n_rows, P) — flattened sensitivity matrix.
        param_names: Length-P parameter names.
        cfg: Identifiability config (collinearity_threshold).

    Returns:
        Tuple of:
          classes — list of EquivalenceClass (singletons + non-trivial groups)
          C_matrix — (P, P) pairwise collinearity matrix
    """
    C = build_collinearity_matrix(S_flat, param_names)
    P = len(param_names)
    threshold = cfg.collinearity_threshold

    # Build adjacency: edge iff C[i,j] >= threshold and i != j
    adjacency = (C >= threshold) & ~np.eye(P, dtype=bool)

    # Connected components via BFS
    visited = [False] * P
    classes: list[EquivalenceClass] = []

    for start in range(P):
        if visited[start]:
            continue
        component = [start]
        visited[start] = True
        queue = [start]
        while queue:
            node = queue.pop(0)
            for neighbor in range(P):
                if not visited[neighbor] and adjacency[node, neighbor]:
                    visited[neighbor] = True
                    component.append(neighbor)
                    queue.append(neighbor)

        members = [param_names[i] for i in component]
        max_col = float(max(
            C[i, j]
            for i in component for j in component if i != j
        ) if len(component) > 1 else 0.0)

        note = ""
        if len(component) > 1:
            note = f"Collinear group (max |cos|={max_col:.3f}): cannot distinguish with current sensors"
            logger.info("Equivalence class: %s (max_col=%.3f)", members, max_col)

        classes.append(EquivalenceClass(members=members, max_collinearity=max_col, note=note))

    non_trivial = sum(1 for c in classes if len(c.members) > 1)
    logger.info(
        "Collinearity analysis: %d total classes (%d non-trivial), threshold=%.3f",
        len(classes), non_trivial, threshold,
    )

    return classes, C
