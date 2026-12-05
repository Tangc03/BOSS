"""Model backends (generator + self-verifier)."""

from boss.models.janus import JanusBackend

__all__ = ["JanusBackend", "UniARScorer", "generate_visual_ckpt"]


def __getattr__(name):  # lazy: UniAR pulls in flash-attn / the UniAR code base
    if name in ("UniARScorer", "generate_visual_ckpt"):
        from boss.models import uniar
        return getattr(uniar, name)
    raise AttributeError(name)
