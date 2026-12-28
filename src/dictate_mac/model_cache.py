"""Keep the active pinned model snapshots in the Hugging Face cache."""

import logging
import os
from pathlib import Path
import threading

logger = logging.getLogger(__name__)

# Name of the Hub-cache ref this app writes for every snapshot it needs.
# ``snapshot_download`` records a ref only for branch/tag revisions; the
# pinned commits used below would otherwise have none, so ``hf cache
# prune`` would classify them as "detached" and delete the whole
# repository. One stable ref per repository is rewritten on every
# download: it protects the current revision without keeping revisions
# that a bumped pin no longer uses alive forever.
CACHE_REF = "dictate-mac"


def record_cache_ref(snapshot_path: str | Path) -> None:
    """Write ``refs/<CACHE_REF>`` for a snapshot in the HF Hub cache.

    ``huggingface_hub`` stores a ref only when the requested revision is
    a branch or a tag. A download by commit hash — the app pins revisions
    so upstream re-uploads cannot silently change behaviour — leaves the
    snapshot without any ref, and ``hf cache prune`` treats such
    revisions as detached and deletes them (the model the user is
    running included). Record our own ref after every download.

    The ref is per repository and rewritten to the current commit, so a
    bumped pin releases the old revision for pruning instead of
    accumulating every revision ever downloaded. Failure is a warning:
    a read-only cache must not prevent dictation.
    """
    snapshot = Path(snapshot_path)
    if snapshot.parent.name != "snapshots" or not snapshot.is_dir():
        return
    ref = snapshot.parent.parent / "refs" / CACHE_REF
    commit = snapshot.name
    try:
        if ref.is_file() and ref.read_text().strip() == commit:
            return
        ref.parent.mkdir(parents=True, exist_ok=True)
        pending = ref.with_name(
            f".{CACHE_REF}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        try:
            pending.write_text(commit)
            os.replace(pending, ref)
        finally:
            pending.unlink(missing_ok=True)
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning(
            "could not record Hub cache ref %s for %s: %s", CACHE_REF, commit, exc
        )
