"""peer_loss_class: the failure semantics V4 qualifies (a transport peer-loss error), not one error string."""
import pytest

from vllm_tbccl import roworder
from vllm_tbccl.peerloss import peer_loss_class


@pytest.mark.parametrize("text,klass", [
    ("vllm-tbccl: transport error: recv: peer closed connection", "peer-closed"),
    ("vllm-tbccl: transport error: send: send failed: Broken pipe", "broken-pipe"),
    ("vllm-tbccl: transport error: send: send failed: Connection reset by peer", "connection-reset"),
    ("vllm-tbccl: communicator failure: the peer aborted", "communicator-failure"),
    # observed on the native transport with the hub (2026-12-19, V4 peer_exit_recv), verbatim
    ("vllm-tbccl: aborted: recv: aborted: recv: local_abort: aborted: lost the control connection to rank 0 (peer closed connection)", "lost-control-connection"),
    ("vllm-tbccl: aborted: send: aborted: send: local_abort: aborted: lost the control connection to rank 1 (send failed: Broken pipe)", "lost-control-connection"),
    ("vllm-tbccl: aborted: recv: local_abort: aborted: lost the control connection to rank 1 (recv failed: Connection reset by peer)", "lost-control-connection"),
])
def test_peer_loss_errors_are_classified(text, klass):
    assert peer_loss_class(RuntimeError(text)) == klass


@pytest.mark.parametrize("err", [
    None,
    RuntimeError("vllm-tbccl: transport error: recv: timed out"),
    RuntimeError("Broken pipe"),                                    # not from the transport
    RuntimeError("vllm-tbccl: boundary mismatch for hidden_states: peer sent (1, 2)"),
    ValueError("vllm-tbccl: transport error: send failed: Broken pipe"),   # wrong exception type
    roworder.RowOrderError("vllm-tbccl: transport error: peer closed connection"),
    KeyboardInterrupt(),
    # aborts that are not a lost peer
    RuntimeError("vllm-tbccl: aborted: communicator aborted"),
    RuntimeError("vllm-tbccl: aborted: communicator aborted (probe isolate)"),
    RuntimeError("vllm-tbccl: aborted: recv: local_abort: aborted: rank-local refusal"),
    RuntimeError("vllm-tbccl: aborted: rank 1 aborted the communicator: probe isolate"),
    RuntimeError("vllm-tbccl: aborted: rank 1 aborted the communicator: lost the control connection to rank 2 (peer closed connection)"),
    RuntimeError("vllm-tbccl: aborted: recv: local_abort: aborted: lost the control connection to rank 0 (timed out)"),
    RuntimeError("vllm-tbccl: aborted: lost the control connection to rank 0"),                                   # no reason
    RuntimeError("vllm-tbccl: aborted: recv: lost the control connection to rank 0 (peer closed connection) and then some"),
    RuntimeError("aborted: lost the control connection to rank 0 (peer closed connection)"),                       # not the adapter's wording
    ValueError("vllm-tbccl: aborted: lost the control connection to rank 0 (peer closed connection)"),            # wrong exception type
    roworder.RowOrderError("vllm-tbccl: aborted: lost the control connection to rank 0 (peer closed connection)"),
])
def test_other_errors_are_not_peer_loss(err):
    assert peer_loss_class(err) is None
