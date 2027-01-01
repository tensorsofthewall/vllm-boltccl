"""Classify the error a pipeline stage sees when its peer process is gone.

A stage whose peer exits abruptly must fail fast with a transport-level peer-loss error, never hang and never succeed. Which wording the kernel and the core
produce depends on the direction and on timing: a receive sees the core's "peer closed connection", a send into a closed socket sees ``send failed: Broken pipe``
(or ``Connection reset by peer``), and a rejected or failed collective reports a communicator failure. All of them are the same failure semantics, so qualification
checks the class, not one string. Anything else (a row-order violation, a shape mismatch, a timeout, an unrelated exception) is not a peer loss.
"""
from __future__ import annotations

import re

from vllm_boltccl import roworder

# (lower-case needle, class name); the first match wins.
_PEER_LOSS = (
    ("communicator failure", "communicator-failure"),
    ("peer closed", "peer-closed"),
    ("broken pipe", "broken-pipe"),
    ("connection reset", "connection-reset"),
)


# The core's watcher aborts the communicator when its control connection to the peer dies and says so: "lost the control connection to rank N (<the
# connection's own reason>)". Over the native transport the operation that was blocked reports it behind the adapter's "aborted:" prefix and the link's
# "local_abort" wording. Only that specific text counts, with one of the connection's own failure reasons; any other abort (a deliberate local or peer abort,
# a rank-local refusal, "communicator aborted (...)") is not peer loss. "rank N aborted the communicator: <reason>" is a deliberate abort by the peer and is
# excluded even if its reason mentions a lost connection.
_LOST_CONTROL = re.compile(
    r"^vllm-boltccl: aborted: (?!.*aborted the communicator).*?lost the control connection to rank \d+ "
    r"\((?:peer closed connection|recv failed: [^()]*|send failed: [^()]*)\)$"
)


def peer_loss_class(err: BaseException | None) -> str | None:
    """The peer-loss class of ``err`` or None when it is not a peer-loss error.

    Only a RuntimeError raised by the transport counts (the backend reports transport failures as ``RuntimeError("vllm-boltccl: transport error: ...")``);
    a RowOrderError is a RuntimeError too and is explicitly not a peer loss.
    """
    if err is None or isinstance(err, roworder.RowOrderError) or not isinstance(err, RuntimeError):
        return None
    text = str(err).lower()
    if _LOST_CONTROL.match(text):
        return "lost-control-connection"
    if "transport error" not in text and "communicator failure" not in text:
        return None
    for needle, name in _PEER_LOSS:
        if needle in text:
            return name
    return None
