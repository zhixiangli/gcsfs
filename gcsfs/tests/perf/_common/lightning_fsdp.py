"""Shared fail-closed ``weights_only`` guard for Lightning FSDP checkpoints.

Kept free of top-level ``torch`` and ``lightning`` imports so helm-chart
packaging checks and lightweight tooling can import this module directly.
"""

from __future__ import annotations

import os

import fsspec


def resolve_safe_fsdp_weights_only(
    checkpoint_path, weights_only: bool | None = None
) -> bool:
    """Resolve ``weights_only`` and reject local full FSDP checkpoint files.

    On pinned post-``#21775`` Lightning (``422bfa2b``),
    ``FSDPStrategy.load_checkpoint`` routes non-``file`` full checkpoints and
    sharded metadata through
    ``_load(..., weights_only=False if weights_only is None else weights_only)``
    (so mapping ``None -> True`` also protects ``gs://`` checkpoints and sharded
    metadata), whereas local full checkpoint files take ``_lazy_load``
    (unrestricted ``pickle.Unpickler``, ignoring ``weights_only=True``). On
    ``lightning==2.6.6``, ``FSDPStrategy.load_checkpoint`` wraps the broadcast
    path in ``Path(...)`` without ``_load``.

    Reject local full checkpoint files (``file`` and ``local`` protocols) when
    ``weights_only`` resolves to ``True`` (including ``None -> True``) so
    restores fail closed.
    """
    resolved_weights_only = True if weights_only is None else weights_only
    path_str = str(checkpoint_path)
    if (
        resolved_weights_only
        and fsspec.utils.get_protocol(path_str) in ("file", "local")
        and os.path.isfile(fsspec.core.strip_protocol(path_str))
    ):
        raise ValueError(
            "Refusing to load local full FSDP checkpoint with "
            "weights_only=True because Lightning's _lazy_load uses "
            f"unrestricted pickle on file:// paths: {path_str!r}. Use a "
            "gs:// checkpoint URI or a sharded checkpoint directory."
        )
    return resolved_weights_only
