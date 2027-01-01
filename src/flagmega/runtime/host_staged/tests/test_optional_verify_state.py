# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import pytest

from flagmega.errors import RuntimeContractError
from flagmega.runtime.host_staged.verify import HostBucketVerify
from flagmega.runtime.host_staged.verify_state import VerifyTraceArena


def test_small_token_verify_supports_sixteen_rows():
    runtime = HostBucketVerify()
    runtime._unified_small_t = True
    runtime._verify_max = 16
    runtime._decode = SimpleNamespace(_config={"vocab_size": 32})
    for width in range(1, 17):
        assert runtime._verify_input_ids(list(range(width))) == tuple(range(width))
    with pytest.raises(RuntimeContractError, match="width"):
        runtime._verify_input_ids(list(range(17)))


def test_verify_trace_without_index_or_ple():
    trace = VerifyTraceArena(device="cpu", tokens=16, has_index=False, has_ple=False)
    assert trace.gdn_conv_qkv.shape[1] == 16
    assert trace.index_raw is None
    assert trace.ple_trace is None


@pytest.mark.gpu
@pytest.mark.parametrize("lazy_gdn", [False, True])
def test_sm120_commit_without_index_or_ple(lazy_gdn):
    import torch

    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("CUDA SM120 is required")
    device = torch.device("cuda:0")
    trace = VerifyTraceArena(device=device, tokens=16, has_index=False, has_ple=False)
    trace.gdn_conv_qkv.copy_(torch.arange(16, dtype=torch.float32, device=device)[None, :, None])
    trace.gdn_trace_k.zero_()
    trace.gdn_trace_delta.zero_()
    trace.gdn_trace_decay.zero_()
    state = SimpleNamespace(
        gdn=SimpleNamespace(
            recurrent=torch.zeros((30, 32, 128, 128), device=device),
            convolution=torch.zeros((30, 3, 8192), device=device),
        ),
        history=(),
        index=None,
        paged=SimpleNamespace(seq_lens=torch.tensor([9], dtype=torch.int32, device=device)),
        verify_trace=trace,
    )
    HostBucketVerify._commit_verify_prefix(state, 16, lazy_gdn=lazy_gdn)
    expected_history = torch.arange(13, 16, dtype=torch.float32, device=device)[None, :, None]
    assert torch.equal(state.gdn.convolution, expected_history.expand_as(state.gdn.convolution))
    assert state.paged.seq_lens.item() == 25
    assert torch.aminmax(state.gdn.recurrent) == (0, 0)
    if lazy_gdn:
        assert torch.all(trace.gdn_pending_keep == -16)


def test_embedding_only_decode_state_has_no_index_or_history():
    import weakref

    from flagmega.ir import RefType, tensor_type
    from flagmega.ir.schemas.states.paged_attention import PagedAttentionStateConfig
    from flagmega.runtime.host_staged.decode_entry import HostStagedDecodeEntry

    runtime = object.__new__(HostStagedDecodeEntry)
    runtime._require_loaded = lambda: None
    runtime._synchronize_device = lambda torch: None
    runtime.ir_module = SimpleNamespace(metadata={"has_qsa_index": False})
    runtime._device = "cpu"
    runtime._state_count = 2
    runtime._has_index = runtime._staging_cuda = runtime._staging_device = False
    runtime._paged_config = PagedAttentionStateConfig(1, 1, 8, block_size=16, num_blocks=2)
    runtime._index_config = None
    runtime._capacity = 32
    runtime._config = {"eos_token_id": 0, "vocab_size": 16}
    runtime._tables = ()
    runtime._staged_rows = ((None, {"host_dtype": "bfloat16", "host_shape": (1, 8)}),)
    runtime._tokens, runtime._slots, runtime._kept_rows = 1, 0, 0
    runtime._states = weakref.WeakValueDictionary()
    ids_type = tensor_type("int32", (1,))
    gdn_type = RefType("gated_delta_net_state", (
        ("convolution", tensor_type("float32", (1,))),
        ("recurrent", tensor_type("float32", (1,))),
    ))
    runtime._parameter_types = (ids_type, gdn_type, runtime._paged_config.ref_type)
    runtime._output_types = (tensor_type("float32", (1, 16)), ids_type, *runtime._parameter_types[1:])
    state = runtime.create_state()
    assert state.index is state.vmm_index is None
    assert state.history == state.next_history == ()
    assert state.context == []
    assert len(runtime._state_reference_values(state)) == 2
    assert len(runtime._reference_tensors(state)) == 8
    state.length = 4
    prefix = runtime.snapshot_prefix(state)
    state.length = 6
    runtime.restore_prefix(state, prefix)
    assert state.paged.seq_lens.item() == 4
    runtime.reset_state(state, preserve_graphs=True)
    assert state.context == [] and state.paged.seq_lens.item() == state.length == 0
