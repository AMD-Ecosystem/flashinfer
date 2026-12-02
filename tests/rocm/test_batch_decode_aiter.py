# SPDX-FileCopyrightText: 2026 Advanced Micro Devices, Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Parity tests for the AITER paged_attention_v1 decode backend vs the FA2 reference.

import logging

import pytest
import torch

import flashinfer
from tests.test_helpers.test_helpers import requires_aiter
from flashinfer.jit.core import logger

logger.setLevel(logging.ERROR)


def _build_paged_kv(
    batch_size, kv_lens, page_size, num_kv_heads, head_dim, dtype, device
):
    """Build a NHD paged KV cache + indptr/indices/last_page_len for the given per-seq lengths.

    KV cache shape: [num_pages_total, page_size, num_kv_heads, head_dim].
    """
    total_pages = sum((L + page_size - 1) // page_size for L in kv_lens) + 4
    k = (
        torch.randn(
            total_pages, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        * 0.1
    ).contiguous()
    v = (
        torch.randn(
            total_pages, page_size, num_kv_heads, head_dim, dtype=dtype, device=device
        )
        * 0.1
    ).contiguous()

    indptr = [0]
    indices = []
    last_page_len = []
    pg = 0
    for L in kv_lens:
        rem = L % page_size
        n = (L // page_size) + (1 if rem > 0 else 0)
        indices.extend(range(pg, pg + n))
        pg += n
        indptr.append(len(indices))
        last_page_len.append(rem if rem > 0 else page_size)

    return (
        k,
        v,
        torch.tensor(indptr, dtype=torch.int32, device=device),
        torch.tensor(indices, dtype=torch.int32, device=device),
        torch.tensor(last_page_len, dtype=torch.int32, device=device),
    )


@requires_aiter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 4, 17])
@pytest.mark.parametrize("page_size", [16, 32])
# (64, 8) is GQA ratio 8, which nothing else here covers -- (16,4) and (32,8)
# are both ratio 4. It is also where AITER's decode advantage is largest, so an
# unverified ratio-8 kernel would let a fast-but-wrong result read as a win.
@pytest.mark.parametrize(
    "num_qo_heads,num_kv_heads", [(8, 8), (16, 4), (32, 8), (64, 8)]
)
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("max_kv_len", [64, 1024, 2048])
def test_batch_decode_aiter_vs_fa2(
    dtype,
    batch_size,
    page_size,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    max_kv_len,
):
    torch.manual_seed(0xA17E2)
    device = torch.device("cuda:0")

    # Mix of short/long sequences within the batch.
    kv_lens = [max(1, max_kv_len - 23 * (i % 7)) for i in range(batch_size)]

    k_cache, v_cache, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len = (
        _build_paged_kv(
            batch_size, kv_lens, page_size, num_kv_heads, head_dim, dtype, device
        )
    )
    q = (
        torch.randn(batch_size, num_qo_heads, head_dim, dtype=dtype, device=device)
        * 0.1
    ).contiguous()
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ref.plan(
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o_ref = ref.run(q, (k_cache, v_cache))

    cand = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", backend="aiter"
    )
    cand.plan(
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o_cand = cand.run(q, (k_cache, v_cache))

    rtol, atol = (5e-3, 5e-3) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(o_cand.float(), o_ref.float(), rtol=rtol, atol=atol)


@requires_aiter
@pytest.mark.parametrize(
    "page_size,head_dim,num_qo_heads,max_kv_len,soft_cap",
    [
        (1, 128, 32, 1000, 0.0),
        (32, 64, 32, 1000, 0.0),
        (16, 256, 32, 1000, 0.0),
        (16, 128, 96, 2000, 0.0),  # GQA 12
        (16, 128, 128, 2000, 0.0),  # GQA 16
        (16, 128, 32, 16385, 0.0),  # > 64 partitions: npar_loops 2
        (16, 128, 64, 65536, 0.0),
        (16, 128, 32, 3000, 50.0),
    ],
)
def test_batch_decode_aiter_shapes_vs_tensor_core_fa2(
    page_size, head_dim, num_qo_heads, max_kv_len, soft_cap
):
    """Pages, head dims, GQA groups, multi-partition lengths and soft cap that
    auto now routes to AITER, against the fa2 kernel they used to run on."""
    torch.manual_seed(0xA17E5)
    device, dtype, num_kv_heads = torch.device("cuda:0"), torch.bfloat16, 8
    kv_lens = [max_kv_len, max_kv_len // 3 + 1]
    k, v, indptr, indices, last = _build_paged_kv(
        len(kv_lens), kv_lens, page_size, num_kv_heads, head_dim, dtype, device
    )
    # Scaled so the logits (std ~30 against K at 0.1) reach the cap; unscaled
    # they stay near +-1 and a kernel ignoring a cap of 50 would still pass.
    q_scale = 300.0 if soft_cap else 1.0
    q = q_scale * torch.randn(
        len(kv_lens), num_qo_heads, head_dim, dtype=dtype, device=device
    )
    out = []
    arms = [
        ({"backend": "fa2", "use_tensor_cores": True}, soft_cap),
        ({"backend": "aiter"}, soft_cap),
        ({"backend": "fa2", "use_tensor_cores": True}, 0.0),
    ]
    for kw, cap in arms if soft_cap else arms[:2]:
        ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", **kw)
        w.plan(
            indptr,
            indices,
            last,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            logits_soft_cap=cap,
            q_data_type=dtype,
        )
        out.append(w.run(q, (k, v)).float())
    torch.testing.assert_close(out[1], out[0], rtol=1e-2, atol=1e-2)
    if soft_cap:
        assert (out[2] - out[0]).abs().max() > 0.1, "the cap changed nothing"


@requires_aiter
@pytest.mark.parametrize("seq_lens", [[512, 300], [1, 1], [4096, 300]])
def test_batch_decode_aiter_sizes_from_the_page_table_not_seq_lens(seq_lens):
    """The kernel reads lengths from the page table, so a seq_lens that disagrees
    with it (here understated, then overstated) must not change the output."""
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    kv_lens, page, heads, dim, dtype = [2048, 300], 16, 8, 128, torch.float16
    k, v, indptr, indices, last = _build_paged_kv(
        2, kv_lens, page, heads, dim, dtype, device
    )
    q = torch.randn(2, heads, dim, dtype=dtype, device=device) * 0.1
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    out = {}
    for backend, lens in (("fa2", None), ("aiter", seq_lens)):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", backend=backend
        )
        kw = {} if lens is None else {"seq_lens": torch.tensor(lens, dtype=torch.int32)}
        w.plan(indptr, indices, last, heads, heads, dim, page,
               q_data_type=dtype, kv_data_type=dtype, **kw)  # fmt: skip
        out[backend] = w.run(q, (k, v)).float()
    torch.testing.assert_close(out["aiter"], out["fa2"], rtol=1e-3, atol=1e-3)


@requires_aiter
@pytest.mark.parametrize("kv_lens", [[0, 0], [0, 55], [55, 0]])
@pytest.mark.parametrize("heads,dim", [(8, 128), (4, 256)])
def test_batch_decode_aiter_requests_with_no_pages(kv_lens, heads, dim):
    """A pageless request gets fa2's zero row, alone or in a mixed batch. PA v1
    reduces that row from unwritten workspace, so the wrapper zeroes it."""
    torch.manual_seed(0)
    device = torch.device("cuda:0")
    page, dtype = 16, torch.float16
    k, v, indptr, indices, last = _build_paged_kv(
        2, kv_lens, page, heads, dim, dtype, device
    )
    last[torch.tensor(kv_lens, device=device) == 0] = 0  # a length of 0, not one page
    q = torch.randn(2, heads, dim, dtype=dtype, device=device) * 0.1
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    out = {}
    for backend in ("fa2", "aiter"):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            workspace, "NHD", backend=backend
        )
        w.plan(indptr, indices, last, heads, heads, dim, page,
               q_data_type=dtype, kv_data_type=dtype)  # fmt: skip
        o = torch.full_like(q, float("nan"))  # a row left unwritten stays NaN
        out[backend] = w.run(q, (k, v), out=o).float()
    torch.testing.assert_close(out["aiter"], out["fa2"], rtol=1e-3, atol=1e-3)


@requires_aiter
@pytest.mark.parametrize("return_lse", [False, True])
def test_batch_decode_aiter_serves_an_empty_batch(return_lse):
    device = torch.device("cuda:0")
    workspace = torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", backend="aiter")
    empty = torch.zeros(0, dtype=torch.int32, device=device)
    w.plan(torch.zeros(1, dtype=torch.int32, device=device), empty, empty,
           8, 8, 128, 16, q_data_type=torch.float16)  # fmt: skip
    q = torch.empty(0, 8, 128, dtype=torch.float16, device=device)
    cache = torch.zeros(1, 2, 16, 8, 128, dtype=torch.float16, device=device)
    res = w.run(q, cache, return_lse=return_lse)
    out = res[0] if return_lse else res
    assert out.shape == (0, 8, 128)
    if return_lse:
        assert res[1].shape == (0, 8)


@requires_aiter
def test_auto_decode_resolved_to_aiter_never_runs_the_explicit_guard(monkeypatch):
    """The runtime guard is for backend="aiter" at construction; an auto wrapper
    that resolved to AITER keeps re-planning without it."""
    from flashinfer.rocm import decode as decode_rocm

    def _guard(*a, **k):
        raise AssertionError("auto wrapper ran _require_aiter_runtime")

    monkeypatch.setattr(decode_rocm, "_require_aiter_runtime", _guard)
    device = torch.device("cuda:0")
    k, v, indptr, indices, last = _build_paged_kv(
        2, [64, 33], 16, 2, 128, torch.bfloat16, device
    )
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device=device), "NHD"
    )
    w.plan(indptr, indices, last, 8, 2, 128, 16, q_data_type=torch.bfloat16)
    if w.backend != "aiter":  # a capability gate or failed build; other tests own that
        pytest.skip(f"auto chose {w.backend}: {w.backend_fallback_reason}")
    w.plan(indptr, indices, last, 8, 2, 128, 16, q_data_type=torch.bfloat16)
    assert w.backend == "aiter", w.backend_fallback_reason


@requires_aiter
def test_batch_decode_aiter_rejects_invalid_config():
    """plan() should reject unsupported configs with a clear error."""
    device = torch.device("cuda:0")
    workspace = torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device)
    indptr = torch.tensor([0, 1], dtype=torch.int32, device=device)
    indices = torch.tensor([0], dtype=torch.int32, device=device)
    last_page_len = torch.tensor([1], dtype=torch.int32, device=device)

    # HND layout not supported.
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "HND", backend="aiter")
    with pytest.raises(ValueError, match="NHD"):
        w.plan(
            indptr,
            indices,
            last_page_len,
            8,
            8,
            128,
            16,
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )

    # ROPE not supported.
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", backend="aiter")
    with pytest.raises(ValueError, match="pos_encoding_mode"):
        w.plan(
            indptr,
            indices,
            last_page_len,
            8,
            8,
            128,
            16,
            pos_encoding_mode="ROPE_LLAMA",
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )

    # More than one query row per request: AITER decode serves one.
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", use_tensor_cores=True, backend="aiter"
    )
    with pytest.raises(ValueError, match="one query row per request"):
        w.plan(
            indptr,
            indices,
            torch.tensor([16], dtype=torch.int32, device=device),
            8,
            8,
            128,
            16,
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
            q_len_per_req=2,
        )

    # NOTE: CUDA-graph capture with backend="aiter" is now supported (the grid
    # and .so variant are fixed at capture-time shapes; the kernel early-exits
    # per-seq on context_lens). Positive coverage lives in
    # test_batch_decode_aiter_cuda_graph_replay below.


@requires_aiter
def test_batch_decode_aiter_kv_and_q_layouts():
    """PA v1 reads V with K's strides and q with only its token stride: a V
    laid out differently must raise, a q with spread-out heads must still be
    read correctly, and K/V pools may differ in page count."""
    torch.manual_seed(0xA17E5)
    device = torch.device("cuda:0")
    k, v, indptr, indices, last = _build_paged_kv(
        1, [64], 16, 8, 128, torch.bfloat16, device
    )
    ws = lambda: torch.zeros(8 << 20, dtype=torch.uint8, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws(), "NHD", backend="aiter")
    w.plan(indptr, indices, last, 8, 8, 128, 16, q_data_type=torch.bfloat16)
    ref_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws(), "NHD", backend="fa2")
    ref_w.plan(indptr, indices, last, 8, 8, 128, 16, q_data_type=torch.bfloat16)

    v_hnd = v.transpose(1, 2).contiguous().transpose(1, 2)  # same shape, HND strides
    with pytest.raises(RuntimeError, match="page shape, strides"):
        w.run(torch.randn(1, 8, 128, dtype=torch.bfloat16, device=device), (k, v_hnd))

    # Scaled so the softmax is peaked: a misread q then moves the output.
    q_wide = 8 * torch.randn(1, 8, 256, dtype=torch.bfloat16, device=device)
    q_layouts = (
        q_wide[..., :128],  # heads 256 apart
        q_wide.as_strided((1, 8, 128), (2048, 128, 2)),  # strided head_dim only
    )
    for q in q_layouts:
        torch.testing.assert_close(
            w.run(q, (k, v)), ref_w.run(q.contiguous(), (k, v)), rtol=2e-2, atol=2e-2
        )
    q = q_wide[..., :128]
    torch.testing.assert_close(
        w.run(q, (k, v[:-2])), ref_w.run(q.contiguous(), (k, v)), rtol=2e-2, atol=2e-2
    )


@requires_aiter
def test_batch_decode_aiter_batched_q_layouts():
    """At batch > 1, every decode route reads a q sliced from a fused QKV tensor
    (wide token stride) and a head-major q correctly, into a contiguous out."""
    torch.manual_seed(0xA17E6)
    device = torch.device("cuda:0")
    k, v, indptr, indices, last = _build_paged_kv(
        3, [64, 40, 17], 16, 2, 128, torch.bfloat16, device
    )
    # Scaled so the softmax is peaked: a misread q then moves the output.
    qkv = 8 * torch.randn(3, (8 + 2 * 2) * 128, dtype=torch.bfloat16, device=device)
    q_fused = qkv[:, : 8 * 128].view(3, 8, 128)
    q_head_major = (
        8 * torch.randn(8, 3, 128, dtype=torch.bfloat16, device=device)
    ).transpose(0, 1)
    routes = {}
    for name, backend, tc in (
        ("fa2", "fa2", False),
        ("fa2 tensor cores", "fa2", True),
        ("aiter", "aiter", False),
    ):
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            torch.zeros(8 << 20, dtype=torch.uint8, device=device),
            "NHD",
            backend=backend,
            use_tensor_cores=tc,
        )
        w.plan(indptr, indices, last, 8, 2, 128, 16, q_data_type=torch.bfloat16)
        routes[name] = w
    for q in (q_fused, q_head_major):
        ref = routes["fa2"].run(q.contiguous(), (k, v))
        for name, w in routes.items():
            out = w.run(q, (k, v))
            assert out.is_contiguous(), name
            torch.testing.assert_close(
                out, ref, rtol=2e-2, atol=2e-2, msg=lambda m: f"{name}: {m}"
            )


@requires_aiter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("batch_size", [1, 8])
@pytest.mark.parametrize("page_size", [16])
@pytest.mark.parametrize("num_qo_heads,num_kv_heads", [(8, 8), (32, 8)])
@pytest.mark.parametrize("head_dim", [128])
@pytest.mark.parametrize("max_kv_len", [256, 1024])
@pytest.mark.parametrize("window_left", [0, 31, 127, 1023])
def test_batch_decode_aiter_sliding_window_vs_fa2(
    dtype,
    batch_size,
    page_size,
    num_qo_heads,
    num_kv_heads,
    head_dim,
    max_kv_len,
    window_left,
):
    """AITER PA v1 with sliding_window=window_left+1 must match FA2 with window_left.

    Covers (a) the convention mapping fix in rocm/decode.py and (b) the in-kernel
    masking logic in AITER's pa_kernels.cuh. Includes the saturation regime
    (window_left >= max_kv_len-1) to exercise the no-op branch.
    """
    torch.manual_seed(0xA17E3)
    device = torch.device("cuda:0")

    kv_lens = [max(1, max_kv_len - 17 * (i % 5)) for i in range(batch_size)]
    k_cache, v_cache, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len = (
        _build_paged_kv(
            batch_size, kv_lens, page_size, num_kv_heads, head_dim, dtype, device
        )
    )
    q = (
        torch.randn(batch_size, num_qo_heads, head_dim, dtype=dtype, device=device)
        * 0.1
    ).contiguous()
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ref.plan(
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o_ref = ref.run(q, (k_cache, v_cache))

    cand = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", backend="aiter"
    )
    cand.plan(
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o_cand = cand.run(q, (k_cache, v_cache))

    rtol, atol = (5e-3, 5e-3) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(o_cand.float(), o_ref.float(), rtol=rtol, atol=atol)


@requires_aiter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("window_left", [-1, 31])
def test_batch_decode_aiter_return_lse_via_fa2(dtype, window_left):
    """run(return_lse=True) on an AITER-planned wrapper must transparently dispatch
    through the pre-built FA2 shadow plan and produce (output, lse) matching the
    pure-FA2 reference. Covers window_left=-1 and a sliding-window setting.
    """
    torch.manual_seed(0xA17E4)
    device = torch.device("cuda:0")
    batch_size = 4
    page_size = 16
    num_qo_heads = 16
    num_kv_heads = 4
    head_dim = 128
    kv_lens = [128, 256, 511, 1024]

    k_cache, v_cache, paged_kv_indptr, paged_kv_indices, paged_kv_last_page_len = (
        _build_paged_kv(
            batch_size, kv_lens, page_size, num_kv_heads, head_dim, dtype, device
        )
    )
    q = (
        torch.randn(batch_size, num_qo_heads, head_dim, dtype=dtype, device=device)
        * 0.1
    ).contiguous()
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)

    ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ref.plan(
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    o_ref, lse_ref = ref.run(q, (k_cache, v_cache), return_lse=True)

    cand = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace, "NHD", backend="aiter"
    )
    cand.plan(
        paged_kv_indptr,
        paged_kv_indices,
        paged_kv_last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
        window_left=window_left,
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    # Output-only call still goes to AITER and must match FA2.
    o_aiter = cand.run(q, (k_cache, v_cache))
    rtol, atol = (5e-3, 5e-3) if dtype == torch.bfloat16 else (1e-3, 1e-3)
    torch.testing.assert_close(o_aiter.float(), o_ref.float(), rtol=rtol, atol=atol)

    # LSE call falls back to the FA2 shadow plan; both output and LSE must match.
    o_cand, lse_cand = cand.run(q, (k_cache, v_cache), return_lse=True)
    torch.testing.assert_close(o_cand.float(), o_ref.float(), rtol=rtol, atol=atol)
    torch.testing.assert_close(lse_cand, lse_ref, rtol=1e-3, atol=1e-3)


@requires_aiter
def test_batch_decode_aiter_lse_plan_uses_the_planned_indptr():
    """The FA2 shadow plan is built at the first return_lse run, after a caller
    may have reused its CPU indptr buffer for the next batch."""
    device = torch.device("cuda:0")
    dtype, page_size, num_qo_heads, num_kv_heads, head_dim = (
        torch.float16,
        16,
        16,
        4,
        128,
    )
    kv_lens = [128, 256, 512, 1024]
    k_cache, v_cache, indptr, indices, last_page_len = _build_paged_kv(
        len(kv_lens), kv_lens, page_size, num_kv_heads, head_dim, dtype, device
    )
    indptr_cpu = indptr.cpu()
    q = torch.randn(len(kv_lens), num_qo_heads, head_dim, dtype=dtype, device=device)
    args = (indices, last_page_len, num_qo_heads, num_kv_heads, head_dim, page_size)
    workspace = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
    ref = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")
    ref.plan(indptr_cpu, *args, q_data_type=dtype)
    o_ref, lse_ref = ref.run(q, (k_cache, v_cache), return_lse=True)

    cand = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros_like(workspace), "NHD", backend="aiter"
    )
    cand.plan(indptr_cpu, *args, q_data_type=dtype)
    # The next batch, same total pages, staged into the same buffer.
    pages = torch.tensor([64, 32, 16, 8], dtype=torch.int32)
    indptr_cpu[1:] = torch.cumsum(pages, 0)
    o, lse = cand.run(q, (k_cache, v_cache), return_lse=True)
    torch.testing.assert_close(o.float(), o_ref.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


@requires_aiter
@pytest.mark.parametrize("num_qo_heads", [96, 128])
def test_batch_decode_aiter_lse_at_a_group_plain_decode_lacks(num_qo_heads):
    """Groups 12 and 16 have no plain fa2 decode kernel, so the LSE shadow plan
    must take the tensor-core kernel rather than fail in plan()."""
    device, dtype, page_size, num_kv_heads, head_dim = (
        "cuda:0",
        torch.bfloat16,
        16,
        8,
        128,
    )
    kv_lens = [128, 300, 1024]
    k_cache, v_cache, indptr, indices, last_page_len = _build_paged_kv(
        len(kv_lens), kv_lens, page_size, num_kv_heads, head_dim, dtype, device
    )
    q = torch.randn(len(kv_lens), num_qo_heads, head_dim, dtype=dtype, device=device)
    args = (
        indptr,
        indices,
        last_page_len,
        num_qo_heads,
        num_kv_heads,
        head_dim,
        page_size,
    )

    def wrapper(**kw):
        ws = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device=device)
        w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws, "NHD", **kw)
        w.plan(*args, q_data_type=dtype)
        return w

    o_ref, lse_ref = wrapper(backend="fa2", use_tensor_cores=True).run(
        q, (k_cache, v_cache), return_lse=True
    )
    cand = wrapper(backend="auto")
    assert cand.backend == "aiter"
    o, lse = cand.run(q, (k_cache, v_cache), return_lse=True)
    torch.testing.assert_close(o.float(), o_ref.float(), rtol=1e-3, atol=1e-3)
    torch.testing.assert_close(lse, lse_ref, rtol=1e-3, atol=1e-3)


@requires_aiter
def test_batch_decode_auto_routes_cuda_graph_to_fa2():
    """backend='auto' with use_cuda_graph=True and NO max_seq_len routes to fa2.
    fa2's graph path is capacity-based (correct regardless of capture-vs-replay
    sizes); without a declared capacity AITER is bound to the capture-at-max
    contract, so auto does not select it silently. See
    test_batch_decode_auto_routes_cuda_graph_to_aiter_with_max_seq_len for the
    case where a capacity IS declared."""
    device = torch.device("cuda:0")
    workspace = torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device)
    indptr_buf = torch.empty(2, dtype=torch.int32, device=device)
    indices_buf = torch.empty(8, dtype=torch.int32, device=device)
    last_page_len_buf = torch.empty(1, dtype=torch.int32, device=device)

    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_len_buf,
        backend="auto",
    )
    indptr_buf.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
    indices_buf[:1].copy_(torch.tensor([0], dtype=torch.int32, device=device))
    last_page_len_buf.copy_(torch.tensor([1], dtype=torch.int32, device=device))
    w.plan(
        indptr_buf,
        indices_buf[:1],
        last_page_len_buf,
        8,
        8,
        128,
        16,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    assert w._backend == "fa2"
    assert "max_seq_len" in w.backend_fallback_reason


@requires_aiter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_batch_decode_aiter_cuda_graph_replay(dtype):
    """Opt-in AITER decode under CUDA graph (explicit backend='aiter'): capture
    once at a maximum sequence length, then replay for a shorter sequence; the
    result must match an eager AITER run (the kernel early-exits per-seq on
    context_lens). Captures at cap_seq and replays shorter — the supported
    capture-at-max usage."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 4, 16, 8, 8, 128
    cap_seq, replay_seq = 2048, 512
    cap_pages = (cap_seq + page - 1) // page
    total_pages = batch * cap_pages

    kv = torch.randn(total_pages, 2, page, num_kv, hd, dtype=dtype, device=device)
    q = torch.randn(batch, num_qo, hd, dtype=dtype, device=device)

    def layout(seq_len):
        npages = (seq_len + page - 1) // page
        last = seq_len - (npages - 1) * page
        indptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * npages
        # Each sequence keeps a stable reserved block of cap_pages in the fixed
        # pool; a shorter seq_len just uses the first `npages` of its block. This
        # models real paged-KV (stable per-seq page pool) and exercises the
        # capture-at-max contract faithfully.
        base = (torch.arange(batch, device=device) * cap_pages).view(-1, 1)
        offs = torch.arange(npages, device=device).view(1, -1)
        indices = (base + offs).reshape(-1).to(torch.int32)
        last_page = torch.full((batch,), last, dtype=torch.int32, device=device)
        return indptr, indices, last_page

    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device)
    indptr_buf = torch.empty(batch + 1, dtype=torch.int32, device=device)
    indices_buf = torch.empty(total_pages, dtype=torch.int32, device=device)
    last_page_buf = torch.empty(batch, dtype=torch.int32, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_buf,
    )
    # plan + capture at capacity
    ip, ix, lp = layout(cap_seq)
    w.plan(
        ip,
        ix,
        lp,
        num_qo,
        num_kv,
        hd,
        page,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    assert w._backend == "aiter"
    for _ in range(3):
        w.run(q, kv)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = w.run(q, kv)

    # replay at a shorter sequence
    q.copy_(torch.randn(batch, num_qo, hd, dtype=dtype, device=device))
    ip, ix, lp = layout(replay_seq)
    w.plan(
        ip,
        ix,
        lp,
        num_qo,
        num_kv,
        hd,
        page,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    g.replay()
    torch.cuda.synchronize()

    # eager AITER reference on identical inputs
    ws2 = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device)
    ref_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws2, "NHD", backend="aiter")
    ip, ix, lp = layout(replay_seq)
    ref_w.plan(
        ip,
        ix,
        lp,
        num_qo,
        num_kv,
        hd,
        page,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    ref = ref_w.run(q, kv)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@requires_aiter
def test_batch_decode_auto_routes_cuda_graph_to_aiter_with_max_seq_len():
    """Declaring max_seq_len makes AITER capture-order-independent, so backend='auto'
    is free to select it under graph capture (contrast with
    test_batch_decode_auto_routes_cuda_graph_to_fa2, which omits the capacity)."""
    device = torch.device("cuda:0")
    workspace = torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device)
    indptr_buf = torch.empty(2, dtype=torch.int32, device=device)
    indices_buf = torch.empty(8, dtype=torch.int32, device=device)
    last_page_len_buf = torch.empty(1, dtype=torch.int32, device=device)

    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        workspace,
        "NHD",
        use_cuda_graph=True,
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_len_buf,
        backend="auto",
        max_seq_len=2048,
    )
    indptr_buf.copy_(torch.tensor([0, 1], dtype=torch.int32, device=device))
    indices_buf[:1].copy_(torch.tensor([0], dtype=torch.int32, device=device))
    last_page_len_buf.copy_(torch.tensor([1], dtype=torch.int32, device=device))
    w.plan(
        indptr_buf,
        indices_buf[:1],
        last_page_len_buf,
        8,
        8,
        128,
        16,
        q_data_type=torch.float16,
        kv_data_type=torch.float16,
    )
    assert w._backend == "aiter"


@requires_aiter
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("use_tensor_cores", [False, True])
def test_batch_decode_aiter_graph_capture_short_replay_long(dtype, use_tensor_cores):
    """The case max_seq_len exists to enable, and the one capture-at-max cannot do:
    capture at a SHORT sequence, then replay at a LONGER one. Sizing the grid /.so
    variant / partition workspace from the declared capacity (not the capture-time
    plan) is what makes this correct; without max_seq_len the replay would read past
    the captured grid and produce wrong output."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 4, 16, 8, 8, 128
    cap_seq, capture_seq, replay_seq = 2048, 256, 1536
    cap_pages = (cap_seq + page - 1) // page
    total_pages = batch * cap_pages

    kv = torch.randn(total_pages, 2, page, num_kv, hd, dtype=dtype, device=device)
    q = torch.randn(batch, num_qo, hd, dtype=dtype, device=device)

    def layout(seq_len):
        npages = (seq_len + page - 1) // page
        last = seq_len - (npages - 1) * page
        indptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * npages
        base = (torch.arange(batch, device=device) * cap_pages).view(-1, 1)
        offs = torch.arange(npages, device=device).view(1, -1)
        indices = (base + offs).reshape(-1).to(torch.int32)
        last_page = torch.full((batch,), last, dtype=torch.int32, device=device)
        return indptr, indices, last_page

    def plan(w, seq_len):
        ip, ix, lp = layout(seq_len)
        w.plan(
            ip,
            ix,
            lp,
            num_qo,
            num_kv,
            hd,
            page,
            pos_encoding_mode="NONE",
            q_data_type=dtype,
            kv_data_type=dtype,
        )

    ws = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device)
    indptr_buf = torch.empty(batch + 1, dtype=torch.int32, device=device)
    indices_buf = torch.empty(total_pages, dtype=torch.int32, device=device)
    last_page_buf = torch.empty(batch, dtype=torch.int32, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        ws,
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        use_tensor_cores=use_tensor_cores,
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_buf,
        max_seq_len=cap_seq,
    )

    # capture well below the declared capacity
    plan(w, capture_seq)
    assert w._backend == "aiter"
    for _ in range(3):
        w.run(q, kv)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = w.run(q, kv)

    # replay far above the captured length, still within capacity
    q.copy_(torch.randn(batch, num_qo, hd, dtype=dtype, device=device))
    plan(w, replay_seq)
    g.replay()
    torch.cuda.synchronize()

    ws2 = torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device)
    ref_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(ws2, "NHD", backend="aiter")
    plan(ref_w, replay_seq)
    ref = ref_w.run(q, kv)

    torch.testing.assert_close(out, ref, rtol=1e-2, atol=1e-2)


@requires_aiter
def test_batch_decode_aiter_graph_max_seq_len_exceeded_raises():
    """Under an explicit backend="aiter" a batch longer than the declared capacity
    fails loudly rather than silently truncating attention. (Under `auto` it demotes
    to fa2 instead — see test_batch_decode_auto_graph_over_capacity_degrades_to_fa2.)"""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 1, 16, 8, 8, 128
    cap_seq, over_seq = 256, 1024
    total_pages = (over_seq + page - 1) // page

    indptr_buf = torch.empty(batch + 1, dtype=torch.int32, device=device)
    indices_buf = torch.empty(total_pages, dtype=torch.int32, device=device)
    last_page_buf = torch.empty(batch, dtype=torch.int32, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(16 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_buf,
        max_seq_len=cap_seq,
    )

    npages = (over_seq + page - 1) // page
    indptr = torch.tensor([0, npages], dtype=torch.int32, device=device)
    indices = torch.arange(npages, dtype=torch.int32, device=device)
    last_page = torch.tensor(
        [over_seq - (npages - 1) * page], dtype=torch.int32, device=device
    )

    with pytest.raises(ValueError, match="exceeding the declared max_seq_len"):
        w.plan(
            indptr,
            indices,
            last_page,
            num_qo,
            num_kv,
            hd,
            page,
            pos_encoding_mode="NONE",
            q_data_type=torch.float16,
            kv_data_type=torch.float16,
        )


def _graph_pool(batch, page, cap_seq):
    """Fixed per-seq page pool: (cap_pages_per_seq, total_pages)."""
    cap_pages = (cap_seq + page - 1) // page
    return cap_pages, batch * cap_pages


def _layout(batch, page, cap_pages, seq_len, device):
    npages = (seq_len + page - 1) // page
    last = seq_len - (npages - 1) * page
    indptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * npages
    base = (torch.arange(batch, device=device) * cap_pages).view(-1, 1)
    offs = torch.arange(npages, device=device).view(1, -1)
    indices = (base + offs).reshape(-1).to(torch.int32)
    last_page = torch.full((batch,), last, dtype=torch.int32, device=device)
    return indptr, indices, last_page


@requires_aiter
def test_batch_decode_max_seq_len_rejects_invalid_values():
    """max_seq_len is a capacity, so a non-positive or non-graph value is a caller
    error — silently ignoring it hands back data-sized grids under a capacity API."""
    device = torch.device("cuda:0")

    def make(**kw):
        return flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device),
            "NHD",
            use_cuda_graph=True,
            paged_kv_indptr_buffer=torch.empty(2, dtype=torch.int32, device=device),
            paged_kv_indices_buffer=torch.empty(8, dtype=torch.int32, device=device),
            paged_kv_last_page_len_buffer=torch.empty(
                1, dtype=torch.int32, device=device
            ),
            **kw,
        )

    for bad in (0, -1):
        with pytest.raises(ValueError, match="must be positive"):
            make(max_seq_len=bad)
    with pytest.raises(TypeError, match="must be an int"):
        make(max_seq_len=2048.0)

    # A capacity without graph capture would be silently dropped; refuse it instead.
    with pytest.raises(ValueError, match="requires use_cuda_graph=True"):
        flashinfer.BatchDecodeWithPagedKVCacheWrapper(
            torch.zeros(8 * 1024 * 1024, dtype=torch.uint8, device=device),
            "NHD",
            max_seq_len=2048,
        )


@requires_aiter
def test_batch_decode_aiter_graph_over_capacity_leaves_wrapper_usable():
    """A rejected batch must not mutate the wrapper: the caller still holds a valid
    captured graph, and plan() writes the persistent buffers before it validates."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 1, 16, 8, 8, 128
    cap_seq, over_seq, dtype = 256, 1024, torch.float16
    cap_pages, _ = _graph_pool(batch, page, cap_seq)
    # Size the index buffer for the OVER-capacity batch: otherwise plan() bails on the
    # buffer-size check before it can mutate, and this passes without the fix.
    total_pages = batch * ((over_seq + page - 1) // page)

    kv = torch.randn(total_pages, 2, page, num_kv, hd, dtype=dtype, device=device)
    q = torch.randn(batch, num_qo, hd, dtype=dtype, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        paged_kv_indptr_buffer=torch.empty(batch + 1, dtype=torch.int32, device=device),
        paged_kv_indices_buffer=torch.empty(
            total_pages, dtype=torch.int32, device=device
        ),
        paged_kv_last_page_len_buffer=torch.empty(
            batch, dtype=torch.int32, device=device
        ),
        max_seq_len=cap_seq,
    )

    def plan(seq_len):
        ip, ix, lp = _layout(batch, page, cap_pages, seq_len, device)
        w.plan(
            ip,
            ix,
            lp,
            num_qo,
            num_kv,
            hd,
            page,
            pos_encoding_mode="NONE",
            q_data_type=dtype,
            kv_data_type=dtype,
        )

    plan(128)
    good = w.run(q, kv).clone()
    buffers_before = (
        w._paged_kv_indptr_buf.clone(),
        w._paged_kv_last_page_len_buf.clone(),
    )

    # Over-capacity plan must raise without touching committed state.
    over_pages = (over_seq + page - 1) // page
    with pytest.raises(ValueError, match="exceeding the declared max_seq_len"):
        w.plan(
            torch.tensor([0, over_pages], dtype=torch.int32, device=device),
            torch.arange(over_pages, dtype=torch.int32, device=device),
            torch.tensor([16], dtype=torch.int32, device=device),
            num_qo,
            num_kv,
            hd,
            page,
            pos_encoding_mode="NONE",
            q_data_type=dtype,
            kv_data_type=dtype,
        )

    assert w._max_kv_len == cap_seq, "capacity sizing was clobbered by a failed plan"
    torch.testing.assert_close(w._paged_kv_indptr_buf, buffers_before[0])
    torch.testing.assert_close(w._paged_kv_last_page_len_buf, buffers_before[1])
    torch.testing.assert_close(w.run(q, kv), good, rtol=1e-2, atol=1e-2)


@requires_aiter
def test_batch_decode_auto_graph_over_capacity_degrades_to_fa2():
    """`auto` promises a working plan, so an over-capacity batch demotes to fa2 (whose
    graph path is length-agnostic) rather than raising for a backend nobody asked for."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 1, 16, 8, 8, 128
    cap_seq, over_seq, dtype = 256, 1024, torch.float16
    over_pages = (over_seq + page - 1) // page

    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        use_cuda_graph=True,
        backend="auto",
        paged_kv_indptr_buffer=torch.empty(batch + 1, dtype=torch.int32, device=device),
        paged_kv_indices_buffer=torch.empty(
            over_pages, dtype=torch.int32, device=device
        ),
        paged_kv_last_page_len_buffer=torch.empty(
            batch, dtype=torch.int32, device=device
        ),
        max_seq_len=cap_seq,
    )
    w.plan(
        torch.tensor([0, over_pages], dtype=torch.int32, device=device),
        torch.arange(over_pages, dtype=torch.int32, device=device),
        torch.tensor([16], dtype=torch.int32, device=device),
        num_qo,
        num_kv,
        hd,
        page,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    assert w._backend == "fa2"
    assert "exceeding the declared max_seq_len" in (w._backend_fallback_reason or "")

    # The demoted plan must actually be usable, not just labelled fa2.
    kv = torch.randn(over_pages, 2, page, num_kv, hd, dtype=dtype, device=device)
    q = torch.randn(batch, num_qo, hd, dtype=dtype, device=device)
    w.run(q, kv)

    # Over-capacity is a property of that batch, not the wrapper: a later in-capacity
    # plan must resolve back to AITER rather than staying stuck on fa2 forever.
    in_pages = (cap_seq + page - 1) // page
    w.plan(
        torch.tensor([0, in_pages], dtype=torch.int32, device=device),
        torch.arange(in_pages, dtype=torch.int32, device=device),
        torch.tensor([page], dtype=torch.int32, device=device),
        num_qo,
        num_kv,
        hd,
        page,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    assert w._backend == "aiter", "over-capacity demotion must not be sticky"
    assert w._backend_fallback_reason is None


@requires_aiter
def test_batch_decode_aiter_graph_capacity_checked_against_indptr_not_seq_lens():
    """The block table is sized from the capacity but the kernel derives context_lens
    from indptr, so validating a caller-supplied seq_lens would let it read past a row."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 1, 16, 8, 8, 128
    cap_seq, dtype = 512, torch.float16
    real_pages = (2048 + page - 1) // page  # indptr says 2048 tokens...

    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        paged_kv_indptr_buffer=torch.empty(batch + 1, dtype=torch.int32, device=device),
        paged_kv_indices_buffer=torch.empty(
            real_pages, dtype=torch.int32, device=device
        ),
        paged_kv_last_page_len_buffer=torch.empty(
            batch, dtype=torch.int32, device=device
        ),
        max_seq_len=cap_seq,
    )

    # ...while seq_lens understates it as 512, which fits the capacity.
    with pytest.raises(ValueError, match="exceeding the declared max_seq_len"):
        w.plan(
            torch.tensor([0, real_pages], dtype=torch.int32, device=device),
            torch.arange(real_pages, dtype=torch.int32, device=device),
            torch.tensor([16], dtype=torch.int32, device=device),
            num_qo,
            num_kv,
            hd,
            page,
            pos_encoding_mode="NONE",
            q_data_type=dtype,
            kv_data_type=dtype,
            seq_lens=torch.full((batch,), 512, dtype=torch.int32, device=device),
        )


@requires_aiter
def test_batch_decode_aiter_graph_return_lse_raises():
    """PA v1 emits no LSE and its FA2 shadow plan is built lazily inside run(), which
    is not capture-safe — refuse inside a graph, but keep serving eager calls on the
    same graph-enabled wrapper."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 1, 16, 8, 8, 128
    cap_seq, dtype = 256, torch.float16
    cap_pages, total_pages = _graph_pool(batch, page, cap_seq)

    kv = torch.randn(total_pages, 2, page, num_kv, hd, dtype=dtype, device=device)
    q = torch.randn(batch, num_qo, hd, dtype=dtype, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        paged_kv_indptr_buffer=torch.empty(batch + 1, dtype=torch.int32, device=device),
        paged_kv_indices_buffer=torch.empty(
            total_pages, dtype=torch.int32, device=device
        ),
        paged_kv_last_page_len_buffer=torch.empty(
            batch, dtype=torch.int32, device=device
        ),
        max_seq_len=cap_seq,
    )
    ip, ix, lp = _layout(batch, page, cap_pages, 128, device)
    w.plan(
        ip,
        ix,
        lp,
        num_qo,
        num_kv,
        hd,
        page,
        pos_encoding_mode="NONE",
        q_data_type=dtype,
        kv_data_type=dtype,
    )
    # Eager on a graph-enabled wrapper still works — the shadow plan is only unsafe
    # to *build inside* a capture.
    out_eager, lse_eager = w.run(q, kv, return_lse=True)
    assert out_eager.shape == q.shape and lse_eager.shape == (batch, num_qo)

    with pytest.raises(ValueError, match="return_lse=True is not supported"):
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            w.run(q, kv, return_lse=True)


@requires_aiter
def test_batch_decode_aiter_graph_replay_past_capacity_is_clamped_not_oob():
    """The usual graph pattern writes the persistent buffers and replays with no plan()
    in between, so nothing host-side sees the new lengths. The build kernel clamps
    context_lens to the block-table width: truncated attention, not another
    sequence's pages.

    batch=2 is deliberate — with one sequence an unclamped read runs off into allocator
    slack, so the A/B would rest on whatever that memory happened to hold. Two rows make
    the pre-clamp failure a deterministic read of the next sequence's pages."""
    device = torch.device("cuda:0")
    batch, page, num_qo, num_kv, hd = 2, 16, 8, 8, 128
    cap_seq, over_seq, dtype = 256, 1024, torch.float16
    cap_pages = (cap_seq + page - 1) // page
    over_pages_per_seq = (over_seq + page - 1) // page
    over_pages = batch * over_pages_per_seq

    kv = torch.randn(over_pages, 2, page, num_kv, hd, dtype=dtype, device=device)
    q = torch.randn(batch, num_qo, hd, dtype=dtype, device=device)

    indptr_buf = torch.empty(batch + 1, dtype=torch.int32, device=device)
    indices_buf = torch.empty(over_pages, dtype=torch.int32, device=device)
    last_page_buf = torch.empty(batch, dtype=torch.int32, device=device)
    w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        use_cuda_graph=True,
        backend="aiter",
        paged_kv_indptr_buffer=indptr_buf,
        paged_kv_indices_buffer=indices_buf,
        paged_kv_last_page_len_buffer=last_page_buf,
        max_seq_len=cap_seq,
    )
    plan_kw = dict(pos_encoding_mode="NONE", q_data_type=dtype, kv_data_type=dtype)
    # In-capacity layout: each seq owns cap_pages at the head of its over-sized block.
    in_indptr = torch.arange(batch + 1, dtype=torch.int32, device=device) * cap_pages
    in_indices = (
        (
            (torch.arange(batch, device=device) * over_pages_per_seq).view(-1, 1)
            + torch.arange(cap_pages, device=device).view(1, -1)
        )
        .reshape(-1)
        .to(torch.int32)
    )
    last_page = torch.full((batch,), page, dtype=torch.int32, device=device)
    w.plan(in_indptr, in_indices, last_page, num_qo, num_kv, hd, page, **plan_kw)
    for _ in range(3):
        w.run(q, kv)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = w.run(q, kv)

    # Bypass plan(): write an over-capacity layout straight into the static buffers, so
    # seq 0's row would spill into seq 1's pages if context_lens were not clamped.
    indptr_buf.copy_(
        torch.arange(batch + 1, dtype=torch.int32, device=device) * over_pages_per_seq
    )
    indices_buf.copy_(torch.arange(over_pages, dtype=torch.int32, device=device))
    last_page_buf.copy_(last_page)
    g.replay()
    torch.cuda.synchronize()

    # Clamped to the capacity: same answer as an in-capacity batch over those pages.
    ref_w = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(64 * 1024 * 1024, dtype=torch.uint8, device=device),
        "NHD",
        backend="aiter",
    )
    ref_w.plan(in_indptr, in_indices, last_page, num_qo, num_kv, hd, page, **plan_kw)
    torch.testing.assert_close(out, ref_w.run(q, kv), rtol=1e-2, atol=1e-2)
