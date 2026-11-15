"""2026-11-07 (ledger 436): CPU offload must not use the caching pinned host allocator."""

import torch


def test_offload_helpers_are_routed_to_blocking_copies():
    import quarl.worker.fsdp_worker as qw
    import verl.utils.fsdp_utils as fsdp_utils
    import verl.workers.fsdp_workers as fsdp_workers

    for module in (fsdp_utils, fsdp_workers):
        assert module.offload_fsdp_model_to_cpu is qw._offload_fsdp_model_to_cpu_sync
        assert module.offload_fsdp_optimizer is qw._offload_fsdp_optimizer_sync


def test_optimizer_offload_keeps_values_and_uses_pageable_memory():
    import quarl.worker.fsdp_worker as qw

    p = torch.nn.Parameter(torch.randn(8))
    opt = torch.optim.Adam([p])
    p.grad = torch.randn(8)
    opt.step()
    before = {k: v.clone() for k, v in opt.state[p].items() if isinstance(v, torch.Tensor)}
    qw._offload_fsdp_optimizer_sync(opt)
    for k, v in before.items():
        out = opt.state[p][k]
        assert out.device.type == "cpu" and torch.equal(out, v) and not out.is_pinned()
