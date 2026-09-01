"""
Abstract base class for Trellis text-to-3D clients.

Provides the shared ``generate_batch`` and ``_slug`` methods so that
concrete clients (TrellisClient, Trellis2Client) only implement
``generate``.
"""

from __future__ import annotations

import hashlib
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


class BaseTrellisClient(ABC):
    """Common interface for all Trellis-family clients."""

    output_dir: Path
    device: str
    seed: Optional[int]

    # ------------------------------------------------------------------
    # Abstract – each backend implements its own generation
    # ------------------------------------------------------------------

    @abstractmethod
    def generate(
        self,
        prompt: str,
        *,
        tag: str = "",
        seed: Optional[int] = None,
        save_video: bool = False,
    ) -> Dict[str, Any]:
        """Run text-to-3D generation and persist the result."""
        ...

    # ------------------------------------------------------------------
    # Shared helpers
    # ------------------------------------------------------------------

    def generate_batch(
        self,
        prompts: List[Dict[str, Any]],
        *,
        save_video: bool = False,
    ) -> List[Dict[str, Any]]:
        """Generate multiple assets sequentially.

        Parameters
        ----------
        prompts : list of dict
            Each dict must contain ``"prompt"`` and optionally ``"tag"`` and
            ``"seed"``.
        save_video : bool
            Forwarded to :meth:`generate`.

        Returns
        -------
        list of dict
            One result dict per prompt (same schema as :meth:`generate`).
        """
        results: List[Dict[str, Any]] = []
        for i, item in enumerate(prompts):
            logger.info("Batch %d/%d …", i + 1, len(prompts))
            result = self.generate(
                prompt=item["prompt"],
                tag=item.get("tag", ""),
                seed=item.get("seed"),
                save_video=save_video,
            )
            results.append(result)
        return results

    @staticmethod
    def _slug(text: str) -> str:
        """Create a short filesystem-safe slug from *text*."""
        h = hashlib.md5(text.encode()).hexdigest()[:8]
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in text[:40])
        return f"{safe}_{h}".strip("_")
