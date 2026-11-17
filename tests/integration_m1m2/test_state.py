import pytest
import torch
from mini_llm.engine.gdn_state_manager import GDNStateManager


def test_request_isolation_reuse_and_pointers(tiny_config):
    m = GDNStateManager(tiny_config, 2, device="cpu", dtype=torch.bfloat16)
    pa, pb = m.conv.data_ptr(), m.recurrent.data_ptr()
    m.acquire(10); m.acquire(20)
    a, b = m.get(10, 0), m.get(20, 0)
    a.conv.fill_(3); a.recurrent.fill_(7)
    assert b.conv.count_nonzero() == b.recurrent.count_nonzero() == 0
    m.commit(10, 0, 16)
    assert m.acquire(10, 16) == 0
    with pytest.raises(RuntimeError, match="histories|history"):
        m.acquire(10, 15)
    m.release(10)
    m.acquire(30)
    assert m.get(30, 0).conv.count_nonzero() == 0
    assert m.get(30, 0).recurrent.dtype == torch.float32
    assert (m.conv.data_ptr(), m.recurrent.data_ptr()) == (pa, pb)


def test_prefix_skip_and_slot_exhaustion(tiny_config):
    m = GDNStateManager(tiny_config, 1, device="cpu", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="skipped prefix"):
        m.acquire(9, 4)
    m.acquire(9)
    with pytest.raises(RuntimeError, match="No free"):
        m.acquire(10)
    m.release(9)
    with pytest.raises(KeyError):
        m.release(9)
