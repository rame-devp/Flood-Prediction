"""FloodGuard core package.

Read-only access to the project's synthetic CSVs, the LightGBM model and
the team-heuristic risk index. Nothing in this package edits the original
step scripts, CSVs or result PNGs.
"""

__all__ = ["data", "model", "risk_index"]
