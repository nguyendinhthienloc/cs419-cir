"""Parameter budget: every neural model in the pipeline counts towards the 4B cap."""
from __future__ import annotations

CAP = 4_000_000_000


def _params_of(m, seen: set[int]) -> int:
    """Count unique parameters of a torch module, or of a wrapper exposing .model / num_params()."""
    params = getattr(m, "parameters", None)
    if callable(params):
        n = 0
        for p in params():
            if id(p) not in seen:
                seen.add(id(p))
                n += p.numel()
        return n
    inner = getattr(m, "model", None)
    if inner is not None and callable(getattr(inner, "parameters", None)):
        return _params_of(inner, seen)
    num = getattr(m, "num_params", None)
    if callable(num):
        return int(num())
    if isinstance(m, int):
        return m
    raise TypeError(f"cannot count parameters of {type(m).__name__}")


def count_params(*models) -> int:
    """Sum of p.numel() over each model's .parameters(). The same object (or a shared tensor)
    passed twice is counted once, e.g. the VLM shared by querygen and rerank."""
    seen_params: set[int] = set()
    seen_objs: set[int] = set()
    total = 0
    for m in models:
        if m is None or (not isinstance(m, int) and id(m) in seen_objs):
            continue
        seen_objs.add(id(m))
        total += _params_of(m, seen_params)
    return total


def assert_budget(total: int, cap: int = CAP) -> int:
    if total > cap:
        raise AssertionError(f"pipeline has {total / 1e9:.3f}B params, over the {cap / 1e9:.1f}B cap")
    return total
