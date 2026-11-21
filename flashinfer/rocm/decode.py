"""
Copyright (c) 2023 by FlashInfer team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

  http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import functools
import math
import warnings
from types import SimpleNamespace
from typing import Any, Dict, List, Literal, Optional, Tuple, Union, overload

import torch

from .api_compat import ignore_enable_pdl, reject_cuda_only
from ..api_logging import flashinfer_api
from ..jit import (
    gen_batch_decode_aiter_module,
    gen_batch_decode_module,
    gen_customize_batch_decode_module,
    gen_customize_batch_prefill_module,
    gen_single_decode_module,
    get_batch_decode_aiter_uri,
    get_batch_decode_uri,
    get_single_decode_uri,
)
from .aiter_utils import handle_aiter_probe_failure
from .torch_compile import untraced
from ..jit.core import logger
from ..jit.rocm.modules import _check_fa2_fp8_dtypes
from ..page import get_seq_lens
from .prefill import (
    _aiter_bootstrap_lock,
    _auto_select_prefill_backend,
    _check_kv_dtypes_match,
    _REPLAN_REQUIRED,
    _check_run_matches_plan,
    _PlannedShapes,
    _require_aiter_runtime,
    _warn_auto_fallback_once,
    get_batch_prefill_jit_module,
    get_batch_prefill_module,
    get_single_prefill_module,
)
from ..utils import (
    MaskMode,
    PosEncodingMode,
    TensorLayout,
    _check_cached_qkv_data_type,
    _check_kv_layout,
    _check_pos_encoding_mode,
    check_shape_dtype_device,
    _get_cache_alibi_slopes_buf,
    _get_cache_buf,
    _get_range_buf,
    _unpack_paged_kv_cache,
    canonicalize_torch_dtype,
    ceil_div,
    is_float8,
    plan_info_vec_as_tensor,
    register_custom_op,
    register_fake_op,
)


# Copied from flashinfer/decode.py rather than imported: that module pulls
# gen_batch_decode_mla_module / setup_cubin_loader / gen_trtllm_gen_fmha_module
# from .jit, none of which the HIP branch exports, so it cannot be imported
# here. scripts/rocm_api_parity.py diffs the copy against the original.
_BATCH_DECODE_PLAN_LEGACY_POS_ARGS = (
    "pos_encoding_mode",
    "window_left",
    "logits_soft_cap",
    "q_data_type",
    "kv_data_type",
    "o_data_type",
    "data_type",
    "sm_scale",
    "rope_scale",
    "rope_theta",
    "non_blocking",
    "block_tables",
    "seq_lens",
    "fixed_split_size",
    "disable_split_kv",
    "q_len_per_req",
)


def _merge_deprecated_plan_kwargs(
    api_name: str,
    deprecated_positional_args: Tuple[Any, ...],
    legacy_positional_names: Tuple[str, ...],
    kwargs: Dict[str, Any],
) -> Dict[str, Any]:
    if len(deprecated_positional_args) > len(legacy_positional_names):
        raise TypeError(
            f"{api_name}.plan() accepts at most {len(legacy_positional_names)} "
            "deprecated optional positional arguments after page_size; got "
            f"{len(deprecated_positional_args)}"
        )

    merged_kwargs = dict(kwargs)
    for name, value in zip(
        legacy_positional_names, deprecated_positional_args, strict=False
    ):
        if name in merged_kwargs:
            raise TypeError(
                f"{api_name}.plan() got multiple values for argument {name!r}"
            )
        merged_kwargs[name] = value
    return merged_kwargs


def _warn_deprecated_plan_positional_args(api_name: str) -> None:
    warnings.warn(
        f"Passing optional arguments to {api_name}.plan() positionally is "
        "deprecated; pass them as keyword arguments instead. Scheduled for "
        "removal in a future release.",
        DeprecationWarning,
        stacklevel=3,
    )


@functools.cache
def get_single_decode_module(*args):
    # Before the URI: it indexes filename_safe_dtype_map, so an unsupported
    # dtype would raise KeyError rather than the allowlist's message.
    _check_fa2_fp8_dtypes("single decode", *args[:3], kv_must_match_q=False)
    uri = get_single_decode_uri(*args)
    module = gen_single_decode_module(*args).build_and_load()
    run_func = module.run.default

    # torch library for single_decode_with_kv_cache

    @register_custom_op(f"flashinfer::{uri}_run", mutates_args=("tmp", "o"))
    def run_single_decode(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tmp: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        run_func(
            q,
            k,
            v,
            tmp,
            o,
            maybe_lse,
            kv_layout_code,
            window_left,
            alibi_slopes,
            logits_soft_cap,
            sm_scale,
            1.0 / rope_scale,  # rope_rcp_scale
            1.0 / rope_theta,  # rope_rcp_theta
        )

    @register_fake_op(f"flashinfer::{uri}_run")
    def _fake_run_single_decode(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        tmp: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        alibi_slopes: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        pass

    # Register the module.
    return SimpleNamespace(run=run_single_decode)


@functools.cache
def get_batch_decode_jit_module(module_name: str, jit_module: Any):
    plan_func = jit_module.plan.default
    run_func = jit_module.run.default

    @register_custom_op(
        f"flashinfer::{module_name}_run",
        mutates_args=(
            "float_workspace_buffer",
            "int_workspace_buffer",
            # Never registered (*args fails schema inference); if it is, drop the caches.
            "paged_k_cache",
            "paged_v_cache",
            "o",
            "maybe_lse",
        ),
    )
    def run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: torch.Tensor,
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        *args,
    ) -> None:
        run_func(
            float_workspace_buffer,
            int_workspace_buffer,
            plan_info_vec,
            q,
            paged_k_cache,
            paged_v_cache,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            o,
            maybe_lse,
            kv_layout_code,
            window_left,
            # enable_pdl,  # Not supported by HIP kernels, skipped
            *args,
        )

    @register_fake_op(f"flashinfer::{module_name}_run")
    def _fake_run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: torch.Tensor,
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        *args,
    ) -> None:
        pass

    return SimpleNamespace(
        plan=plan_func,
        run=run_batch_decode,
    )


@functools.cache
def get_batch_decode_module(*args):
    # Before the URI: it indexes filename_safe_dtype_map, so an unsupported
    # dtype would raise KeyError rather than the allowlist's message.
    _check_fa2_fp8_dtypes("batch decode", *args[:3], kv_must_match_q=False)
    uri = get_batch_decode_uri(*args)
    mod = gen_batch_decode_module(*args).build_and_load()
    plan_func = mod.plan.default
    run_func = mod.run.default

    # torch library for batch_decode_with_paged_kv_cache_run

    # The caches are only read and undeclared: declared, they miscompile K/V views.
    # A new name keeps torch's on-disk compile cache from replaying the old op.
    run_op = f"flashinfer::{uri}_run_kvro"

    @register_custom_op(
        run_op,
        mutates_args=(
            "float_workspace_buffer",
            "int_workspace_buffer",
            "o",
            "maybe_lse",
        ),
    )
    def run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: torch.Tensor,
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        alibi_slopes: Optional[torch.Tensor],
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        run_func(
            float_workspace_buffer,
            int_workspace_buffer,
            plan_info_vec,
            q,
            paged_k_cache,
            paged_v_cache,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            o,
            maybe_lse,
            kv_layout_code,
            window_left,
            # enable_pdl,  # ROCm kernel does not support this parameter yet
            alibi_slopes,
            logits_soft_cap,
            sm_scale,
            1.0 / rope_scale,  # rope_rcp_scale
            1.0 / rope_theta,  # rope_rcp_theta
        )

    @register_fake_op(run_op)
    def _fake_run_batch_decode(
        float_workspace_buffer: torch.Tensor,
        int_workspace_buffer: torch.Tensor,
        plan_info_vec: torch.Tensor,
        q: torch.Tensor,
        paged_k_cache: Optional[torch.Tensor],
        paged_v_cache: Optional[torch.Tensor],
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        maybe_lse: Optional[torch.Tensor],
        kv_layout_code: int,
        window_left: int,
        enable_pdl: bool,
        alibi_slopes: Optional[torch.Tensor],
        logits_soft_cap: float,
        sm_scale: float,
        rope_scale: float,
        rope_theta: float,
    ) -> None:
        pass

    # Register the module.
    #
    # Note that plan is not part of model logic. It should not be included in
    # Cuda Graph or torch.compile. So, we don't provide a torch library for plan.
    return SimpleNamespace(
        plan=plan_func,
        run=run_batch_decode,
    )


@functools.cache
def get_batch_decode_aiter_module(
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
    dtype_o: torch.dtype,
    head_dim_qk: int,
    head_dim_vo: int,
):
    """Build & load the AITER PA v1 C++ harness extension for (dtype, head_dim).

    The returned namespace has a single ``run`` callable mirroring the C++ entry's
    signature. The per-variant AITER .so is loaded lazily inside C++ via dlopen
    on the first run() call using (so_path, func_name) resolved at plan() time.
    """
    uri = get_batch_decode_aiter_uri(
        dtype_q, dtype_kv, dtype_o, head_dim_qk, head_dim_vo
    )
    mod = gen_batch_decode_aiter_module(
        dtype_q, dtype_kv, dtype_o, head_dim_qk, head_dim_vo
    ).build_and_load()
    run_func = mod.run.default

    # The caches are only read and undeclared: declared, they miscompile K/V views.
    # A new name keeps torch's on-disk compile cache from replaying the old op.
    run_op = f"flashinfer::{uri}_run_kvro"

    @register_custom_op(
        run_op,
        mutates_args=("o",),
    )
    def run_batch_decode_aiter(
        q: torch.Tensor,
        paged_k_cache: torch.Tensor,
        paged_v_cache: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        so_path: str,
        func_name: str,
        max_context_len: int,
        partition_size: int,
        sliding_window: int,
        logits_soft_cap: float,
        sm_scale: float,
        max_blocks_per_seq: int,
    ) -> None:
        run_func(
            q,
            paged_k_cache,
            paged_v_cache,
            paged_kv_indptr,
            paged_kv_indices,
            paged_kv_last_page_len,
            o,
            so_path,
            func_name,
            max_context_len,
            partition_size,
            sliding_window,
            logits_soft_cap,
            sm_scale,
            max_blocks_per_seq,
        )

    @register_fake_op(run_op)
    def _fake_run_batch_decode_aiter(
        q: torch.Tensor,
        paged_k_cache: torch.Tensor,
        paged_v_cache: torch.Tensor,
        paged_kv_indptr: torch.Tensor,
        paged_kv_indices: torch.Tensor,
        paged_kv_last_page_len: torch.Tensor,
        o: torch.Tensor,
        so_path: str,
        func_name: str,
        max_context_len: int,
        partition_size: int,
        sliding_window: int,
        logits_soft_cap: float,
        sm_scale: float,
        max_blocks_per_seq: int,
    ) -> None:
        pass

    return SimpleNamespace(run=run_batch_decode_aiter)


# Mapping from torch dtype to AITER's pa_v1 C++ template `dtype` / `kv_dtype` strings.
_AITER_DTYPE_STR = {
    torch.float16: "_Float16",
    torch.bfloat16: "__hip_bfloat16",
}

# PA v1 splits the KV sequence into partitions of this many tokens before reduction.
_AITER_PA_V1_PARTITION_SIZE = 256

# GQA group sizes the plain fa2 decode kernel instantiates (dispatch.cuh).
_FA2_PLAIN_DECODE_GROUPS = (1, 2, 3, 4, 8)


# Largest page PA v1 builds for a 16-bit KV cache: pa_kernels.cuh asserts
# BLOCK_SIZE <= k_thread_per_block, which is 32 at two bytes per element.
_AITER_PA_V1_MAX_PAGE_SIZE = 32
# Largest GQA group PA v1 computes correctly: above 16 its per-loop head indexing
# leaves query heads unwritten (garbage or NaN), as vLLM's own gate assumes.
_AITER_PA_V1_MAX_GQA = 16
# Head dims PA v1 was measured correct at; 80, 96, 112 and 160 return wrong
# trailing columns, and nothing above 256 was measured.
_AITER_PA_V1_HEAD_DIMS = (64, 128, 192, 256)


# One-time-per-device warning that any return_lse=True call against an AITER-planned
# wrapper will be dispatched through the FA2 shadow plan (AITER PA v1 does not output LSE).
_aiter_lse_fallback_warned: set[torch.device] = set()

# One-time-per-device warning about AITER decode's capture-at-max-seq-len contract
# under CUDA-graph capture (opt-in via explicit backend="aiter").
_aiter_graph_capture_warned: set[torch.device] = set()


def _aiter_graph_capacity_overrun(
    indptr_host: torch.Tensor,
    last_page_len_host: torch.Tensor,
    page_size: int,
    capacity: int,
) -> Optional[str]:
    """Describe how this batch exceeds a declared graph capacity, or None if it fits.

    Derives lengths from indptr/last_page_len the way the PA v1 block-table kernel
    does — a caller-supplied ``seq_lens`` can understate them, and the block table
    is sized from the capacity, so trusting it would let the kernel read past a row.
    """
    kv_lens = get_seq_lens(indptr_host, last_page_len_host, page_size)
    max_kv_len = int(kv_lens.max().item()) if kv_lens.numel() else 0
    npages = indptr_host[1:].to(torch.int64) - indptr_host[:-1].to(torch.int64)
    max_blocks = int(npages.max().item()) if npages.numel() else 0
    width = ceil_div(capacity, page_size)
    if max_kv_len > capacity:
        return (
            f"batch has kv_len={max_kv_len} exceeding the declared "
            f"max_seq_len={capacity}"
        )
    if max_blocks > width:
        # Reachable with last_page_len=0, where npages is one more than kv_len implies.
        return (
            f"batch has {max_blocks} pages/seq exceeding the {width} the declared "
            f"max_seq_len={capacity} allows at page_size={page_size}"
        )
    return None


def _aiter_pa_v1_resolve(
    *,
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
    dtype_o: torch.dtype,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    page_size: int,
    max_context_len: int,
    logits_soft_cap: float,
    sliding_window: int,
    partition_size: int = _AITER_PA_V1_PARTITION_SIZE,
    warp_size: int = 64,
):
    """Invoke aiter's pa_v1.compile() to produce the variant .so for this problem,
    then return (so_path, func_name) extracted from the returned ctypes function.

    Importing AITER's csrc.cpp_itfs.pa.pa_v1 is deferred so that flashinfer can be
    imported on machines without AITER installed.
    """
    from csrc.cpp_itfs.pa.pa_v1 import compile as aiter_pa_v1_compile  # type: ignore
    from csrc.cpp_itfs.utils import BUILD_DIR  # type: ignore

    if dtype_q not in _AITER_DTYPE_STR:
        raise ValueError(f"AITER PA v1 supports fp16/bf16 only; got dtype_q={dtype_q}")
    if dtype_kv not in _AITER_DTYPE_STR:
        raise ValueError(
            f"AITER PA v1 supports fp16/bf16 only; got dtype_kv={dtype_kv}"
        )

    if num_qo_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_qo_heads ({num_qo_heads}) must be divisible by num_kv_heads ({num_kv_heads})"
        )
    gqa_ratio = num_qo_heads // num_kv_heads
    max_num_partitions = (max_context_len + partition_size - 1) // partition_size
    npar_loops = (max_num_partitions + warp_size - 1) // warp_size

    func = aiter_pa_v1_compile(
        gqa_ratio=gqa_ratio,
        head_size=head_dim,
        npar_loops=npar_loops,
        dtype=_AITER_DTYPE_STR[dtype_q],
        kv_dtype=_AITER_DTYPE_STR[dtype_kv],
        fp8_kv_dtype="auto",
        out_dtype=_AITER_DTYPE_STR[dtype_o],
        block_size=page_size,
        alibi_enabled=False,
        logits_soft_cap_enabled=(logits_soft_cap > 0),
        partition_size=partition_size,
        mtp=1,
        sliding_window_enabled=(sliding_window > 0),
    )
    # func is a ctypes._FuncPtr with .__name__ = entry symbol.
    # AITER stores the variant .so at BUILD_DIR/<folder>/lib.so where folder == func_name
    # (compile_template_op default). This convention is the authoritative way to recover
    # the .so path post-compile, since ctypes._FuncPtr doesn't expose the CDLL path
    # consistently across CPython versions.
    func_name = func.__name__
    so_path = f"{BUILD_DIR}/{func_name}/lib.so"
    return so_path, func_name


# maxsize bounds a key that carries per-request max_context_len; only
# ceil(max_context_len / (partition_size * warp_size)) reaches the compiler, so
# the entries are near-duplicates. Caching the success also spares every later
# plan() a round trip through AITER's compile() machinery.
@functools.lru_cache(maxsize=128)
def _aiter_pa_v1_available(
    dtype_q: torch.dtype,
    dtype_kv: torch.dtype,
    dtype_o: torch.dtype,
    head_dim: int,
    num_qo_heads: int,
    num_kv_heads: int,
    page_size: int,
    max_context_len: int,
    logits_soft_cap: float,
    sliding_window: int,
    partition_size: int,
    device_idx: int,
) -> Tuple[Optional[Tuple[str, str]], Optional[str]]:
    """Resolve AITER PA v1 for this problem; returns ((so_path, func_name), None)
    or (None, reason) when this AITER install cannot build the variant.

    device_idx is in the key but unused: the resolved .so is arch-specific, and
    this host can hold gfx942 and gfx950 at once. Positional-only by convention,
    since lru_cache keys kwargs by insertion order.
    """
    del device_idx
    try:
        resolved = _aiter_pa_v1_resolve(
            dtype_q=dtype_q,
            dtype_kv=dtype_kv,
            dtype_o=dtype_o,
            head_dim=head_dim,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            page_size=page_size,
            max_context_len=max_context_len,
            logits_soft_cap=logits_soft_cap,
            sliding_window=sliding_window,
            partition_size=partition_size,
        )
    except Exception as e:
        return None, handle_aiter_probe_failure(e, op="batch_decode")
    return resolved, None


@flashinfer_api
def single_decode_with_kv_cache_with_jit_module(
    jit_module: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *args,
    kv_layout: str = "NHD",
    window_left: int = -1,
    return_lse: bool = False,
):
    device = q.device
    tmp = _get_cache_buf("single_decode_with_kv_cache_tmp", 32 * 1024 * 1024, device)
    q = q.contiguous()  # one token: cheap, and o is allocated like q
    o = torch.empty_like(q)
    if return_lse:
        lse = torch.empty((q.size(0)), dtype=torch.float32, device=device)
    else:
        lse = None
    jit_module.run.default(
        q,
        k,
        v,
        tmp,
        o,
        lse,
        TensorLayout[kv_layout].value,
        window_left,
        *args,
    )
    return o


@overload
def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: Literal[False] = False,
) -> torch.Tensor: ...


@overload
def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: Literal[True] = True,
) -> Tuple[torch.Tensor, torch.Tensor]: ...


@flashinfer_api
def single_decode_with_kv_cache(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    kv_layout: str = "NHD",
    pos_encoding_mode: str = "NONE",
    use_tensor_cores: bool = False,
    q_scale: Optional[float] = None,
    k_scale: Optional[float] = None,
    v_scale: Optional[float] = None,
    window_left: int = -1,
    logits_soft_cap: Optional[float] = None,
    sm_scale: Optional[float] = None,
    rope_scale: Optional[float] = None,
    rope_theta: Optional[float] = None,
    return_lse: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    r"""Decode attention with KV Cache for single request, return attention output.

    Parameters
    ----------
    q : torch.Tensor
        The query tensor, shape: ``[num_qo_heads, head_dim]``.
    k : torch.Tensor
        The key tensor, shape: ``[kv_len, num_kv_heads, head_dim]`` if :attr:`kv_layout`
        is ``NHD``, or ``[num_kv_heads, kv_len, head_dim]`` if :attr:`kv_layout` is
        ``HND``.
    v : torch.Tensor
        The value tensor, shape: ``[kv_len, num_kv_heads, head_dim]`` if
        :attr:`kv_layout` is ``NHD``, or ``[num_kv_heads, kv_len, head_dim]`` if
        :attr:`kv_layout` is ``HND``.
    kv_layout : str
        The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.
    pos_encoding_mode : str
        The position encoding applied inside attention kernels, could be
        ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
        Defaults to ``NONE``.
    use_tensor_cores: bool
        Whether to use tensor cores for the computation. Will be faster for large group
        size in grouped query attention. Defaults to ``False``.
    q_scale : Optional[float]
        The calibration scale of query for fp8 input, if not provided, will be set to ``1.0``.
    k_scale : Optional[float]
        The calibration scale of key for fp8 input, if not provided, will be set to ``1.0``.
    v_scale : Optional[float]
        The calibration scale of value for fp8 input, if not provided, will be set to ``1.0``.
    window_left : int
        The left (inclusive) window size for the attention window, when set to ``-1``, the window
        size will be set to the full length of the sequence. Defaults to ``-1``.
    logits_soft_cap : Optional[float]
        The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
        provided, will be set to ``0``. If greater than 0, the logits will be capped according to
        formula:
        :math:`\texttt{logits_soft_cap} \times \mathrm{tanh}(x / \texttt{logits_soft_cap})`,
        where :math:`x` is the input logits.
    sm_scale : Optional[float]
        The scale of softmax, if not provided, will be set to ``1 / sqrt(head_dim)``.
    rope_scale : Optional[float]
        The scale used in RoPE interpolation, if not provided, will be set to ``1.0``.
    rope_theta : Optional[float]
        The theta used in RoPE, if not provided, will be set to ``1e4``.
    return_lse : bool
        Whether to return the log sum exp value of the attention logits.

    Returns
    -------
    Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
        If :attr:`return_lse` is ``False``, the attention output, shape: ``[qo_len, num_qo_heads, head_dim_vo]``.
        If :attr:`return_lse` is ``True``, a tuple of two tensors:

        * The attention output, shape: ``[num_qo_heads, head_dim_vo]``.
        * The log sum exp value, shape: ``[num_qo_heads]``.

    Examples
    --------

    >>> import torch
    >>> import flashinfer
    >>> kv_len = 4096
    >>> num_qo_heads = 32
    >>> num_kv_heads = 32
    >>> head_dim = 128
    >>> q = torch.randn(num_qo_heads, head_dim).half().to("cuda:0")
    >>> k = torch.randn(kv_len, num_kv_heads, head_dim).half().to("cuda:0")
    >>> v = torch.randn(kv_len, num_kv_heads, head_dim).half().to("cuda:0")
    >>> o = flashinfer.single_decode_with_kv_cache(q, k, v)
    >>> o.shape
    torch.Size([32, 128])

    Note
    ----
    The ``num_qo_heads`` must be a multiple of ``num_kv_heads``. If ``num_qo_heads`` is
    not equal to ``num_kv_heads``, the function will use
    `grouped query attention <https://arxiv.org/abs/2305.13245>`_.
    """
    _check_pos_encoding_mode(pos_encoding_mode)
    _check_kv_layout(kv_layout)
    # q is one token, so a copy is cheap; both kernels read it packed and size
    # `out` from it.
    q = q.contiguous()
    tmp = _get_cache_buf("single_decode_with_kv_cache_tmp", 32 * 1024 * 1024, q.device)
    head_dim = q.shape[-1]
    if logits_soft_cap is None:
        logits_soft_cap = 0.0
    if sm_scale is None:
        sm_scale = 1.0 / math.sqrt(head_dim)
    if q_scale is not None:
        sm_scale *= q_scale
    if k_scale is not None:
        sm_scale *= k_scale
    if rope_scale is None:
        rope_scale = 1.0
    if rope_theta is None:
        rope_theta = 1e4
    num_qo_heads = q.shape[0]

    _check_kv_dtypes_match(k, v)

    lse = None
    if return_lse:
        lse = torch.empty((num_qo_heads,), dtype=torch.float32, device=q.device)

    if use_tensor_cores:
        out = torch.empty_like(q.unsqueeze(0))
        get_single_prefill_module(
            "fa2",
            q.dtype,
            k.dtype,
            q.dtype,
            head_dim,  # head_dim_qk
            head_dim,  # head_dim_vo
            PosEncodingMode[pos_encoding_mode].value,
            window_left != -1,  # use_sliding_window
            logits_soft_cap > 0,  # use_logits_soft_cap
            False,  # use_fp16_qk_reduction
        ).run(
            q.unsqueeze(0),
            k,
            v,
            tmp,
            out,
            lse.unsqueeze(0) if lse is not None else None,
            MaskMode.NON_CAUSAL.value,
            TensorLayout[kv_layout].value,
            window_left,
            None,  # packed_custom_mask
            _get_cache_alibi_slopes_buf(num_qo_heads, q.device),
            logits_soft_cap,
            sm_scale,
            None,  # scale_q, not supported yet
            None,  # scale_k
            None,  # scale_v
            rope_scale,
            rope_theta,
        )
        out = out.squeeze(0)
        if return_lse:
            lse = lse.squeeze(0)
    else:
        out = torch.empty_like(q)
        get_single_decode_module(
            q.dtype,
            k.dtype,
            q.dtype,
            head_dim,  # head_dim_qk
            head_dim,  # head_dim_vo
            PosEncodingMode[pos_encoding_mode].value,
            window_left != -1,  # use_sliding_window
            logits_soft_cap > 0,  # use_logits_soft_cap
        ).run(
            q,
            k,
            v,
            tmp,
            out,
            lse,
            _get_cache_alibi_slopes_buf(num_qo_heads, q.device),
            TensorLayout[kv_layout].value,
            window_left,
            logits_soft_cap,
            sm_scale,
            rope_scale,
            rope_theta,
        )

    if v_scale is not None:
        # TODO(Zihao): fused into kernel
        if out.itemsize == 1:
            out = (out.to(float) * v_scale).to(out.dtype)
        else:
            out *= v_scale
    if return_lse:
        return out, lse
    else:
        return out


class BatchDecodeWithPagedKVCacheWrapper:
    r"""Wrapper class for decode attention with paged kv-cache (first proposed in
    `vLLM <https://arxiv.org/abs/2309.06180>`_) for batch of requests.

    Check :ref:`our tutorial<kv-layout>` for page table layout.

    Examples
    --------
    >>> import torch
    >>> import flashinfer
    >>> num_layers = 32
    >>> num_qo_heads = 64
    >>> num_kv_heads = 8
    >>> head_dim = 128
    >>> max_num_pages = 128
    >>> page_size = 16
    >>> # allocate 128MB workspace buffer
    >>> workspace_buffer = torch.zeros(128 * 1024 * 1024, dtype=torch.uint8, device="cuda:0")
    >>> decode_wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
    ...     workspace_buffer, "NHD"
    ... )
    >>> batch_size = 7
    >>> kv_page_indices = torch.arange(max_num_pages).int().to("cuda:0")
    >>> kv_page_indptr = torch.tensor(
    ...     [0, 17, 29, 44, 48, 66, 100, 128], dtype=torch.int32, device="cuda:0"
    ... )
    >>> # 1 <= kv_last_page_len <= page_size
    >>> kv_last_page_len = torch.tensor(
    ...     [1, 7, 14, 4, 3, 1, 16], dtype=torch.int32, device="cuda:0"
    ... )
    >>> kv_cache_at_layer = [
    ...     torch.randn(
    ...         max_num_pages, 2, page_size, num_kv_heads, head_dim, dtype=torch.float16, device="cuda:0"
    ...     ) for _ in range(num_layers)
    ... ]
    >>> # create auxiliary data structures for batch decode attention
    >>> decode_wrapper.plan(
    ...     kv_page_indptr,
    ...     kv_page_indices,
    ...     kv_last_page_len,
    ...     num_qo_heads,
    ...     num_kv_heads,
    ...     head_dim,
    ...     page_size,
    ...     pos_encoding_mode="NONE",
    ...     data_type=torch.float16
    ... )
    >>> outputs = []
    >>> for i in range(num_layers):
    ...     q = torch.randn(batch_size, num_qo_heads, head_dim).half().to("cuda:0")
    ...     kv_cache = kv_cache_at_layer[i]
    ...     # compute batch decode attention, reuse auxiliary data structures for all layers
    ...     o = decode_wrapper.run(q, kv_cache)
    ...     outputs.append(o)
    ...
    >>> outputs[0].shape
    torch.Size([7, 64, 128])

    Note
    ----
    To accelerate computation, FlashInfer's batch decode attention creates some
    auxiliary data structures, these data structures can be reused across multiple
    batch decode attention calls (e.g. different Transformer layers). This wrapper class
    manages the lifecycle of these data structures.
    """

    @flashinfer_api
    def __init__(
        self,
        float_workspace_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_cuda_graph: bool = False,
        use_tensor_cores: bool = False,
        paged_kv_indptr_buffer: Optional[torch.Tensor] = None,
        paged_kv_indices_buffer: Optional[torch.Tensor] = None,
        paged_kv_last_page_len_buffer: Optional[torch.Tensor] = None,
        backend: str = "auto",
        jit_args: Optional[List[Any]] = None,
        max_seq_len: Optional[int] = None,
    ) -> None:
        r"""Constructor of :class:`BatchDecodeWithPagedKVCacheWrapper`.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor. Must be initialized to 0 for its first use.
            The user reserved float workspace buffer used to store intermediate attention results
            in the split-k algorithm. The recommended size is 128MB, the device of the workspace
            buffer should be the same as the device of the input tensors.

        kv_layout : str
            The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.

        use_cuda_graph : bool
            Whether to enable CUDAGraph for batch decode attention, if enabled, the
            auxiliary data structures will be stored as the provided buffers. The ``batch_size``
            cannot change during the lifecycle of this wrapper when CUDAGraph is enabled.

        use_tensor_cores : bool
            Whether to use tensor cores for the computation. Will be faster for large group
            size in grouped query attention. Defaults to ``False``. Under ``auto`` at one
            query row per request, AITER serves eager calls either way; a tensor-core
            wrapper stays on fa2 under graph capture and after a ``return_lse`` run.

        paged_kv_indptr_buffer : Optional[torch.Tensor]
            The user reserved buffer on GPU to store the indptr of the paged kv cache, the size
            of the buffer should be ``[batch_size + 1]``.
            Only needed when ``use_cuda_graph`` is ``True``.

        paged_kv_indices_buffer : Optional[torch.Tensor]
            The user reserved buffer on GPU to store the page indices of the paged kv cache,
            should be large enough to store the maximum number of page indices
            (``max_num_pages``) during the lifecycle of this wrapper.
            Only needed when ``use_cuda_graph`` is ``True``.

        paged_kv_last_page_len_buffer : Optional[torch.Tensor]
            The user reserved buffer on GPU to store the number of entries in the last page, the
            size of the buffer should be ``[batch_size]``.
            Only needed when ``use_cuda_graph`` is ``True``.

        backend : str
            The implementation backend, could be ``auto``/``fa2``/``aiter``. Defaults to ``auto``.
            If set to ``auto``, the wrapper will automatically choose the backend based on the
            device architecture and kernel availability. ``aiter`` selects AMD AITER's
            paged_attention_v1 kernel and requires gfx942/gfx950 plus NHD layout, fp16/bf16,
            no positional encoding, head dims 64/128/192/256, pages up to 32,
            GQA groups up to 16, no ``jit_args``, and one query row per request
            (``q_len_per_req=1``); ``use_tensor_cores`` does not matter there. The constructor raises if the GPU or the installed amd-aiter cannot
            serve it.

            Notes on AITER-specific behavior:

            * ``use_cuda_graph=True`` IS supported with ``backend="aiter"``, but the
              launch grid and ``.so`` variant are fixed at capture time: without
              ``max_seq_len`` you must capture at your maximum sequence length, and
              ``backend="auto"`` stays on ``fa2`` under capture, as it always does
              for a tensor-core wrapper.
            * ``run(..., return_lse=True)`` raises under CUDA-graph capture on this
              backend — the FA2 shadow plan below is not capture-safe.
            * Sliding-window attention (``window_left >= 0``) IS supported by AITER PA v1.
              The wrapper handles the convention difference internally
              (AITER ``sliding_window = window_left + 1``).
            * ``run(..., return_lse=True)`` is supported: AITER PA v1 does not output
              log-sum-exp, so the wrapper transparently dispatches the call through an
              FA2 shadow plan (the tensor-core kernel for a tensor-core wrapper or a GQA
              group plain decode lacks) built lazily on the first such call, so
              AITER-only workloads pay no JIT/plan cost. A one-time-per-device warning
              is emitted on that first call so the backend switch is not silent. After
              it, ``auto`` plans an eager tensor-core wrapper on ``fa2``.
              Under ``torch.compile`` every such call breaks the graph to prepare
              that plan eagerly, so ``fullgraph=True`` needs ``backend="fa2"``.

        jit_args : Optional[List[Any]]
            If provided, the wrapper will use the provided arguments to create the JIT module,
            otherwise, the wrapper will use default attention implementation.

        max_seq_len : Optional[int]
            Graph capacity for the AITER decode backend: the largest per-sequence KV
            length that will ever be replayed. Sizing from it rather than the planned
            batch decouples capture from replay, and lets ``auto`` pick AITER under
            capture. Requires ``use_cuda_graph=True``. Note the PA v1 partition
            workspace scales with this value, so an over-generous capacity costs memory.

            ``plan()`` only sees batches routed through it — a replay that writes the
            persistent buffers directly is not checked against the capacity, and an
            over-length replay is silently clamped to the declared max_seq_len (truncated attention).
        """
        _check_kv_layout(kv_layout)
        if backend == "aiter" and jit_args is not None:
            # PA v1 has no variant hook; it would silently run plain softmax.
            raise ValueError("jit_args custom variants run only on backend='fa2'")

        if jit_args is not None:
            if use_tensor_cores:
                self._jit_module = get_batch_prefill_jit_module(
                    jit_args[0],
                    gen_customize_batch_prefill_module(
                        "fa2", *jit_args
                    ).build_and_load(),
                )
            else:
                self._jit_module = get_batch_decode_jit_module(
                    jit_args[0],
                    gen_customize_batch_decode_module(*jit_args).build_and_load(),
                )
        else:
            self._jit_module = None

        if backend == "aiter":
            # Also the first AITER import on this path: it puts AITER's csrc on
            # sys.path for _aiter_pa_v1_resolve.
            _require_aiter_runtime(float_workspace_buffer.device, "batch_decode")
        self._kv_layout = kv_layout
        self._float_workspace_buffer = float_workspace_buffer
        self.device = float_workspace_buffer.device
        self._int_workspace_buffer = torch.empty(
            (8 * 1024 * 1024,), dtype=torch.uint8, device=self.device
        )
        self._pin_memory_int_workspace_buffer = torch.empty(
            (8 * 1024 * 1024,),
            dtype=torch.uint8,
            pin_memory=True,
            device="cpu",
        )
        self._kv_lens_buffer: Optional[torch.Tensor] = None

        if use_cuda_graph:
            if not torch.is_tensor(paged_kv_indptr_buffer):
                raise ValueError(
                    "paged_kv_indptr_buffer should be a torch.Tensor in cudagraph mode"
                )
            if not torch.is_tensor(paged_kv_indices_buffer):
                raise ValueError(
                    "paged_kv_indices_buffer should be a torch.Tensor in cudagraph mode"
                )
            if not torch.is_tensor(paged_kv_last_page_len_buffer):
                raise ValueError(
                    "paged_kv_last_page_len_buffer should be a torch.Tensor in cudagraph mode"
                )
            self._fixed_batch_size = len(paged_kv_last_page_len_buffer)
            if len(paged_kv_indptr_buffer) != self._fixed_batch_size + 1:
                raise ValueError(
                    "The size of paged_kv_indptr_buffer should be batch_size + 1"
                )
        else:
            self._fixed_batch_size = 0

        self._paged_kv_indptr_buf = paged_kv_indptr_buffer
        self._paged_kv_indices_buf = paged_kv_indices_buffer
        self._paged_kv_last_page_len_buf = paged_kv_last_page_len_buffer
        self._use_tensor_cores = use_tensor_cores
        # The fa2 kernel plan() chose: also tensor-core for groups plain decode lacks.
        self._fa2_tensor_core = use_tensor_cores
        self._use_cuda_graph = use_cuda_graph

        # Declared for every configuration so it is never merely absent; only
        # the cudagraph tensor-core case can pre-bake it, the rest get theirs
        # from plan().
        self._qo_indptr_buf: Optional[torch.Tensor] = None
        if use_tensor_cores:
            if use_cuda_graph:
                # Created once; plan() rewrites it only when q_len_per_req > 1.
                self._qo_indptr_buf = torch.arange(
                    self._fixed_batch_size + 1,
                    dtype=torch.int32,
                    device=float_workspace_buffer.device,
                )
        self._backend = backend
        # plan() overwrites _backend with the concrete choice; a later plan()
        # with a longer max_context_len needs a different AITER variant, so it
        # still has to know the caller asked for auto.
        self._backend_requested = backend
        self._backend_fallback_reason: Optional[str] = None
        # Set when the last plan() demoted off AITER purely because that batch exceeded
        # the declared graph capacity — a per-batch reason, so it is re-evaluated.
        self._backend_capacity_demoted = False
        self._auto_select_memo: tuple = (None, None)
        # Set by a tensor-core wrapper's first return_lse run; auto then plans fa2.
        self._tc_lse_requested = False
        self._aiter_empty_rows: Optional[torch.Tensor] = None
        # AITER-under-CUDA-graph capacity: when set, size AITER's grid/.so/workspace
        # from this max per-seq KV length (capture-order-independent) instead of the
        # capture-time plan. Only meaningful with use_cuda_graph=True on the AITER path.
        if max_seq_len is not None:
            if not isinstance(max_seq_len, int) or isinstance(max_seq_len, bool):
                raise TypeError(f"max_seq_len must be an int, got {type(max_seq_len)}")
            if max_seq_len <= 0:
                raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")
            if not use_cuda_graph:
                raise ValueError(
                    "max_seq_len is a CUDA-graph capacity hint and requires "
                    "use_cuda_graph=True; drop it for eager decode."
                )
        self._aiter_graph_max_seq_len = max_seq_len
        # Declared here like the prefill wrappers do, so run() and the cudagraph
        # frozen-shape check can test them directly. None means "never planned";
        # plan() commits both only once its C++ plan has succeeded.
        self._plan_info: Optional[torch.Tensor] = None
        self._planned_shapes: Optional[_PlannedShapes] = None
        self._batch_size: int = 0
        self._q_len_per_req: Optional[int] = None

    @property
    def use_tensor_cores(self) -> bool:
        return self._use_tensor_cores

    @property
    def is_cuda_graph_enabled(self) -> bool:
        return self._use_cuda_graph

    @property
    def backend(self) -> str:
        """The backend in use -- concrete after :meth:`plan`, ``"auto"`` before it."""
        return self._backend

    @property
    def backend_fallback_reason(self) -> Optional[str]:
        """Why ``auto`` declined AITER, or ``None`` if it did not.

        Set only when ``auto`` resolves; an explicit ``backend=`` leaves it ``None``.
        """
        return self._backend_fallback_reason

    def reset_workspace_buffer(
        self, float_workspace_buffer: torch.Tensor, int_workspace_buffer: torch.Tensor
    ) -> None:
        r"""Reset the workspace buffer.

        Parameters
        ----------
        float_workspace_buffer : torch.Tensor
            The new float workspace buffer, the device of the new float workspace buffer should
            be the same as the device of the input tensors.

        int_workspace_buffer : torch.Tensor
            The new int workspace buffer, the device of the new int workspace buffer should
            be the same as the device of the input tensors.
        """
        self._float_workspace_buffer = float_workspace_buffer
        self._int_workspace_buffer = int_workspace_buffer
        self._pin_memory_int_workspace_buffer = torch.empty(
            self._int_workspace_buffer.shape,
            dtype=self._int_workspace_buffer.dtype,
            device="cpu",
            pin_memory=True,
        )

    def workspace_size(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        pos_encoding_mode: str = "NONE",
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        data_type: Optional[Union[str, torch.dtype]] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        q_len_per_req: int = 1,
    ) -> Tuple[int, int]:
        r"""Not available on ROCm.

        Upstream queries the CUDA scheduler for the workspace a given problem
        needs before the caller allocates it. Neither ROCm backend exposes such
        a query, so size the buffers as :meth:`__init__` documents.
        """
        raise NotImplementedError(
            "workspace_size() is not available on ROCm: neither the FA2 nor the "
            "AITER decode backend exposes a required-size query. Allocate the "
            "workspace buffers as documented on the constructor instead."
        )

    @flashinfer_api
    def plan(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *deprecated_positional_args: Any,
        **kwargs: Any,
    ) -> None:
        r"""Plan batch decode for given problem specification.

        Optional arguments after ``page_size`` are accepted positionally for
        backward compatibility, but that calling convention is deprecated. Pass
        them by keyword instead.

        Parameters
        ----------
        indptr : torch.Tensor
            The indptr of the paged kv cache, shape: ``[batch_size + 1]``
        indices : torch.Tensor
            The page indices of the paged kv cache, shape: ``[qo_indptr[-1]]``
        last_page_len : torch.Tensor
            The number of entries in the last page of each request in the paged kv
            cache, shape: ``[batch_size]``
        num_qo_heads : int
            The number of query/output heads
        num_kv_heads : int
            The number of key/value heads
        head_dim : int
            The dimension of the heads
        page_size : int
            The page size of the paged kv cache
        pos_encoding_mode : str
            The position encoding applied inside attention kernels, could be
            ``NONE``/``ROPE_LLAMA`` (LLAMA style rotary embedding) /``ALIBI``.
            Defaults to ``NONE``.
        window_left : int
            The left (inclusive) window size for the attention window, when set to ``-1``, the window
            size will be set to the full length of the sequence. Defaults to ``-1``.
        logits_soft_cap : Optional[float]
            The attention logits soft capping value (used in Gemini, Grok and Gemma-2, etc.), if not
            provided, will be set to ``0``. If greater than 0, the logits will be capped according to
            formula:
            :math:`\texttt{logits_soft_cap} \times \mathrm{tanh}(x / \texttt{logits_soft_cap})`,
            where :math:`x` is the input logits.
        q_data_type : Optional[Union[str, torch.dtype]]
            The data type of the query tensor, defaults torch.float16.
        kv_data_type : Optional[Union[str, torch.dtype]]
            The data type of the key/value tensor. If None, will be set to
            ``q_data_type``. Defaults to ``None``.
        data_type: Optional[Union[str, torch.dtype]]
            The data type of both the query and key/value tensors. Defaults to torch.float16.
            data_type is deprecated, please use q_data_type and kv_data_type instead.
        non_blocking : bool
            Whether to copy the input tensors to the device asynchronously, defaults to ``True``.
        seq_lens: Optional[torch.Tensor]
            A uint32 1D tensor indicating the kv sequence length of each prompt. shape: ``[batch_size]``.
        block_tables: Optional[torch.Tensor]
            A uint32 2D tensor indicating the block table of each prompt. shape: ``[batch_size, max_num_blocks_per_seq]``.
        o_data_type : Optional[Union[str, torch.dtype]]
            The output data type. ROCm writes the output in ``q_data_type``, so
            anything else raises. Defaults to ``None`` (follow ``q_data_type``).
        window_right : int
            CUDA-only (cute-dsl backend); raises when not ``0``.
        fixed_split_size : Optional[int]
            CUDA-only split-KV scheduler knob; raises when set. The ROCm plan
            binding has no slot for it, so it cannot be honoured.
        disable_split_kv : bool
            CUDA-only split-KV scheduler knob; raises when ``True``.
        q_len_per_req : int
            Query tokens per request, for speculative-decode verify. Needs
            ``use_tensor_cores=True`` and ``kv_len >= q_len_per_req`` on every
            request; attention is causal within a request. Part of the frozen
            shape under cudagraph, so use one wrapper per value.

            Below ``head_dim=256`` the cost steps with
            ``q_len_per_req * gqa_group_size`` rather than ``q_len_per_req``
            alone (``FA2DetermineCtaTileQ``); at or above it, no draft length
            is free. Chain drafts only -- a tree draft is silently wrong here.
            See ``docs/rocm/backends.md``.

        Note
        ----
        The :meth:`plan` method should be called before any :meth:`run` or
        :meth:`run_return_lse` calls, auxiliary data structures will be created
        during this call and cached for multiple run calls.

        The ``num_qo_heads`` must be a multiple of ``num_kv_heads``. If ``num_qo_heads``
        is not equal to ``num_kv_heads``, the function will use
        `grouped query attention <https://arxiv.org/abs/2305.13245>`_.

        The :meth:`plan` method cannot be used in Cuda Graph or in ``torch.compile``.
        """
        if not deprecated_positional_args:
            return self._plan_impl(
                indptr,
                indices,
                last_page_len,
                num_qo_heads,
                num_kv_heads,
                head_dim,
                page_size,
                **kwargs,
            )

        plan_kwargs = _merge_deprecated_plan_kwargs(
            "BatchDecodeWithPagedKVCacheWrapper",
            deprecated_positional_args,
            _BATCH_DECODE_PLAN_LEGACY_POS_ARGS,
            kwargs,
        )
        _warn_deprecated_plan_positional_args("BatchDecodeWithPagedKVCacheWrapper")
        return self._plan_impl(
            indptr,
            indices,
            last_page_len,
            num_qo_heads,
            num_kv_heads,
            head_dim,
            page_size,
            **plan_kwargs,
        )

    def _plan_impl(
        self,
        indptr: torch.Tensor,
        indices: torch.Tensor,
        last_page_len: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int,
        *,
        pos_encoding_mode: str = "NONE",
        window_left: int = -1,
        window_right: int = 0,
        logits_soft_cap: Optional[float] = None,
        q_data_type: Optional[Union[str, torch.dtype]] = "float16",
        kv_data_type: Optional[Union[str, torch.dtype]] = None,
        o_data_type: Optional[Union[str, torch.dtype]] = None,
        data_type: Optional[Union[str, torch.dtype]] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
        non_blocking: bool = True,
        block_tables: Optional[torch.Tensor] = None,
        seq_lens: Optional[torch.Tensor] = None,
        fixed_split_size: Optional[int] = None,
        disable_split_kv: bool = False,
        q_len_per_req: int = 1,
    ) -> None:
        r"""Implementation behind :meth:`plan`; see it for the parameters."""
        reject_cuda_only("window_right", window_right, 0)
        # Resolved and checked here, before the cudagraph branch below writes any
        # persistent buffer: a rejected plan has to leave the wrapper replayable
        # as it was. ROCm decode writes the output in the query dtype, so that is
        # the only o_data_type it can satisfy.
        _resolved_q_data_type = canonicalize_torch_dtype(
            data_type if q_data_type is None else q_data_type
        )
        _resolved_o_data_type = canonicalize_torch_dtype(
            _resolved_q_data_type if o_data_type is None else o_data_type
        )
        if _resolved_o_data_type != _resolved_q_data_type:
            raise NotImplementedError(
                f"o_data_type={_resolved_o_data_type} differs from q_data_type="
                f"{_resolved_q_data_type}; ROCm decode writes the output in the "
                "query dtype and cannot convert."
            )
        reject_cuda_only("fixed_split_size", fixed_split_size, None)
        reject_cuda_only("disable_split_kv", disable_split_kv, False)
        if q_len_per_req < 1:
            raise ValueError(f"q_len_per_req must be >= 1, got {q_len_per_req}")
        if q_len_per_req > 1 and not self.use_tensor_cores:
            # The tensor-core path runs the batch-prefill kernel, which is what
            # gives a multi-token query its causal mask.
            raise ValueError(
                f"q_len_per_req={q_len_per_req} requires use_tensor_cores=True; "
                "the single-token decode kernel takes one query row per request."
            )

        self._workspace_size = (
            self._float_workspace_buffer.numel()
            * self._float_workspace_buffer.element_size()
        )

        batch_size = len(last_page_len)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0

        qo_indptr_host = _get_range_buf(batch_size + 1, "cpu")
        indptr_host = indptr.to("cpu")
        last_page_len_host = last_page_len.to("cpu")

        # Computed here rather than after the buffer writes below so that a
        # plan rejected on a per-request KV length still leaves the wrapper
        # replayable, per the contract noted at the top of this method.
        if seq_lens is None:
            kv_lens_arr_host = get_seq_lens(indptr_host, last_page_len_host, page_size)
        else:
            # Sliced, not rejected: callers size seq_lens to a capacity and reuse
            # it every step, the same way paged_kv_indices is already handled.
            # Unsliced, the zero padding would sink the kv_len guard below.
            kv_lens_arr_host = seq_lens.cpu().flatten()
            # Documented as uint32, which torch cannot max() and the planner rejects.
            if kv_lens_arr_host.dtype not in (torch.int32, torch.int64):
                kv_lens_arr_host = kv_lens_arr_host.to(torch.int64)
            if kv_lens_arr_host.numel() < batch_size:
                raise ValueError(
                    f"seq_lens has {kv_lens_arr_host.numel()} entries but "
                    f"batch_size is {batch_size}"
                )
            kv_lens_arr_host = kv_lens_arr_host[:batch_size]

        # Frozen from the *first* plan and in both directions, including back
        # down to the default 1: the captured graph reads _qo_indptr_buf, and
        # any replan that rewrites its stride silently reinterprets the query
        # rows on replay. Capture cannot be detected from here, so a wrapper
        # that has been planned once keeps that q_len_per_req for good.
        frozen_q_len = self._q_len_per_req
        if (
            self.is_cuda_graph_enabled
            and frozen_q_len is not None
            and frozen_q_len != q_len_per_req
        ):
            raise ValueError(
                "q_len_per_req is part of the frozen cudagraph shape: this "
                f"wrapper was planned with {frozen_q_len}, got {q_len_per_req}. "
                "Use a separate wrapper per q_len_per_req."
            )

        # The fa2 planner refuses a causal request it sees as short, so it gets
        # the kernel's lengths whenever the query is causal.
        planner_kv_lens = kv_lens_arr_host
        if q_len_per_req > 1:
            # batch_size==0 has no request to check; .min() on an empty tensor
            # would raise where there is simply nothing to verify.
            if batch_size > 0:
                # From the paged metadata, not a caller-supplied seq_lens: an
                # override that overstates the cache would pass a request the
                # kernel then masks against a shorter KV range. Raised here, ahead
                # of any write, rather than by the fa2 planner later.
                kernel_kv_lens = get_seq_lens(
                    indptr_host, last_page_len_host, page_size
                )
                planner_kv_lens = kernel_kv_lens
                min_kv_len = int(kernel_kv_lens.min().item())
                if min_kv_len < q_len_per_req:
                    raise ValueError(
                        f"q_len_per_req={q_len_per_req} requires kv_len >= "
                        "q_len_per_req for every request (the verified tokens must "
                        "already be appended to the KV cache), but got a request "
                        f"with kv_len={min_kv_len}: its earlier rows would attend "
                        "to an empty KV range."
                    )
            # Out-of-place: _get_range_buf hands back a view into a module-global
            # cache, so an in-place scale would corrupt it for every other caller.
            qo_indptr_host = qo_indptr_host * q_len_per_req

        # The auto choice depends on this plan's inputs (q_len_per_req, page size,
        # dtypes), so eager wrappers re-resolve every plan. A captured graph keeps
        # its first answer, except that an over-capacity demotion describes one
        # batch and is undone.
        reresolve = self._backend_requested == "auto" and not self.is_cuda_graph_enabled
        backend = (
            self._backend_requested
            if reresolve or self._backend_capacity_demoted
            else self._backend
        )

        # Validate before touching any wrapper state: the caller may keep replaying
        # its captured graph, so a rejected batch has to leave the wrapper as it was.
        over_capacity_reason = None
        if (
            self._aiter_graph_max_seq_len is not None
            and q_len_per_req == 1
            # auto never captures AITER for a tensor-core wrapper.
            and (
                backend == "aiter" or (backend == "auto" and not self.use_tensor_cores)
            )
        ):
            over = _aiter_graph_capacity_overrun(
                indptr_host,
                last_page_len_host,
                page_size,
                int(self._aiter_graph_max_seq_len),
            )
            if over is not None:
                if self._backend_requested == "auto":
                    over_capacity_reason = over
                else:
                    raise ValueError(
                        f"AITER graph decode: {over}; increase max_seq_len."
                    )

        if self.is_cuda_graph_enabled:
            if batch_size != self._fixed_batch_size:
                raise ValueError(
                    "The batch size should be fixed in cudagraph mode, the runtime batch size {} "
                    " mismatches the batch size set during initialization {}".format(
                        batch_size, self._fixed_batch_size
                    )
                )
            if len(indices) > len(self._paged_kv_indices_buf):
                raise ValueError(
                    "The size of indices should be less than or equal to the allocated buffer"
                )
        # Explicit AITER, or auto resolved to it by an earlier plan(); over capacity
        # an auto wrapper demotes instead. Auto never resolves to AITER past these.
        if backend == "aiter" and over_capacity_reason is None:
            if q_len_per_req > 1:
                raise ValueError(
                    "AITER decode serves one query row per request; "
                    f"q_len_per_req={q_len_per_req} needs backend='fa2'"
                )
            if head_dim not in _AITER_PA_V1_HEAD_DIMS:
                raise ValueError(
                    f"AITER decode serves head dims {_AITER_PA_V1_HEAD_DIMS}; "
                    f"head_dim={head_dim} needs backend='fa2'"
                )
            if num_qo_heads // num_kv_heads > _AITER_PA_V1_MAX_GQA:
                raise ValueError(
                    f"AITER decode serves GQA groups up to {_AITER_PA_V1_MAX_GQA}; "
                    f"{num_qo_heads}/{num_kv_heads} heads need backend='fa2'"
                )
            if (
                self._backend_requested == "aiter"
                and page_size > _AITER_PA_V1_MAX_PAGE_SIZE
            ):
                raise ValueError(
                    f"AITER decode builds pages up to {_AITER_PA_V1_MAX_PAGE_SIZE}; "
                    f"page_size={page_size} needs backend='fa2'"
                )
            if self._kv_layout != "NHD":
                raise ValueError(
                    f"AITER decode backend requires NHD kv_layout, got {self._kv_layout!r}"
                )
            if pos_encoding_mode != "NONE":
                raise ValueError(
                    f"AITER decode backend requires pos_encoding_mode='NONE', "
                    f"got {pos_encoding_mode!r}"
                )

        if data_type is not None:
            if q_data_type is None:
                q_data_type = data_type
            if kv_data_type is None:
                kv_data_type = data_type

        q_data_type = canonicalize_torch_dtype(q_data_type)
        if kv_data_type is None:
            kv_data_type = q_data_type
        kv_data_type = canonicalize_torch_dtype(kv_data_type)

        self._planned_shapes = _REPLAN_REQUIRED  # until this plan() completes
        if reresolve or self._backend_capacity_demoted:
            self._backend = self._backend_requested
            self._backend_capacity_demoted = False
            self._backend_fallback_reason = None

        if self.is_cuda_graph_enabled:
            self._paged_kv_indptr_buf.copy_(indptr, non_blocking=non_blocking)
            self._paged_kv_last_page_len_buf.copy_(
                last_page_len, non_blocking=non_blocking
            )
            self._paged_kv_indices_buf[: len(indices)].copy_(
                indices, non_blocking=(indices.device == self.device) and non_blocking
            )
        else:
            self._paged_kv_indptr_buf = indptr.to(
                self.device, non_blocking=non_blocking
            )
            self._paged_kv_indices_buf = indices.to(
                self.device, non_blocking=non_blocking
            )
            self._paged_kv_last_page_len_buf = last_page_len.to(
                self.device, non_blocking=non_blocking
            )

        self._cached_q_data_type = q_data_type
        self._cached_kv_data_type = kv_data_type
        self._cached_o_data_type = _resolved_o_data_type
        self._num_qo_heads = num_qo_heads
        self._num_kv_heads = num_kv_heads
        self._block_tables: Optional[torch.Tensor] = block_tables
        self._max_kv_len: Optional[int] = None
        self._page_size: int = page_size

        # Resolve auto → concrete backend. Under CUDA-graph capture AITER's launch
        # grid and .so variant are fixed at the shapes seen at capture, whereas fa2's
        # graph path is capacity-based, so `auto` selects AITER under capture only
        # with a declared `max_seq_len` to size it from.
        resolved_from_auto = self._backend_requested == "auto"
        if over_capacity_reason is not None:
            # auto never fails a plan for a backend-capability reason; fa2's graph
            # path is length-agnostic, so serve the over-long batch there. Flagged so
            # the next in-capacity plan() resolves back to AITER.
            self._backend = "fa2"
            self._backend_fallback_reason = over_capacity_reason
            self._backend_capacity_demoted = True
        elif self._backend == "auto" and (
            decline := self._aiter_decode_decline_reason(
                q_len_per_req, page_size, num_qo_heads // num_kv_heads, head_dim
            )
        ):
            self._backend, self._backend_fallback_reason = "fa2", decline
        elif self._backend == "auto":
            # Memoised per wrapper: eager plans re-resolve every step, and the
            # selector's answer depends only on these inputs.
            select_key = (q_data_type, kv_data_type, head_dim, pos_encoding_mode)
            if self._auto_select_memo[0] != select_key:
                self._auto_select_memo = (
                    select_key,
                    _auto_select_prefill_backend(
                        self.device,
                        dtype_q=q_data_type,
                        dtype_kv=kv_data_type,
                        kv_layout=self._kv_layout,
                        has_custom_mask=False,
                        head_dim_qk=head_dim,
                        head_dim_vo=head_dim,
                        pos_encoding_mode=pos_encoding_mode,
                        # Decode borrows the prefill selector, but it is a distinct
                        # capability row -- the gates are not the same op.
                        op="batch_decode",
                    ),
                )
            self._backend, self._backend_fallback_reason = self._auto_select_memo[1]
        if self._backend == "aiter":
            if self._aiter_graph_max_seq_len is not None:
                # Size the grid / .so variant / partition workspace from the declared
                # capacity rather than this batch, so capture and replay decouple.
                # Validated before the buffer writes above. Round up to a whole page so
                # this matches the bound the build kernel clamps context_lens to.
                aiter_max_blocks_per_seq = ceil_div(
                    int(self._aiter_graph_max_seq_len), page_size
                )
                aiter_empty_rows = None
            else:
                if (
                    self.is_cuda_graph_enabled
                    and self.device not in _aiter_graph_capture_warned
                ):
                    _aiter_graph_capture_warned.add(self.device)
                    logger.warning(
                        "AITER decode under CUDA-graph capture without max_seq_len: the "
                        "launch grid and kernel variant are fixed at the shapes seen when "
                        "the graph is captured. Capture at your maximum sequence length — "
                        "replays with longer sequences will be incorrect. Pass max_seq_len "
                        "to the wrapper for capture-order-independent capture, or use "
                        "backend='fa2'."
                    )
                # max blocks per seq across the batch — sizes the dense block_tables.
                npages_arr = indptr_host[1:].to(torch.int64) - indptr_host[:-1].to(
                    torch.int64
                )
                aiter_max_blocks_per_seq = (
                    int(npages_arr.max().item()) if batch_size > 0 else 0
                )
                # PA v1 leaves a pageless request's row undefined; fa2 writes zeros.
                # Eager only: a captured graph would replay this batch's indices.
                aiter_empty_rows = (
                    (npages_arr == 0).nonzero().flatten()
                    if not self.is_cuda_graph_enabled
                    and batch_size > 0
                    and int(npages_arr.min()) == 0
                    else None
                )
            # Must cover the lengths the kernel derives from the page table, not
            # seq_lens; at least one page, as a zero-partition variant cannot build.
            max_kv_len = max(aiter_max_blocks_per_seq, 1) * page_size
            # Convention mapping: flashinfer's window_left = W means the query at
            # position kv_len-1 sees kv positions [kv_len-1-W, kv_len-1] (W+1 tokens).
            # AITER's sliding_window = S masks positions where local_token_idx + i <
            # context_len - S, so it admits S tokens. Therefore S = W + 1. The sentinel
            # window_left == -1 (disabled) maps to S = 0, which is also AITER's compile-
            # time "disabled" flag (sliding_window_enabled = (S > 0)).
            aiter_sliding_window = 0 if window_left == -1 else window_left + 1

            # Bootstrap & resolve (so_path, func_name) — this triggers AITER's own JIT
            # build of the variant .so on first call for this template-param combination.
            # Held in locals and committed only on success: a demotion to fa2 below must
            # leave no half-written _aiter_* state, since run() gates on _backend alone.
            resolved = None
            reason = None
            with _aiter_bootstrap_lock:
                if resolved_from_auto:
                    resolved, reason = _aiter_pa_v1_available(
                        q_data_type,
                        kv_data_type,
                        q_data_type,
                        head_dim,
                        num_qo_heads,
                        num_kv_heads,
                        page_size,
                        max_kv_len,
                        logits_soft_cap,
                        aiter_sliding_window,
                        _AITER_PA_V1_PARTITION_SIZE,
                        self.device.index if self.device.index is not None else 0,
                    )
                else:
                    resolved = _aiter_pa_v1_resolve(
                        dtype_q=q_data_type,
                        dtype_kv=kv_data_type,
                        dtype_o=q_data_type,
                        head_dim=head_dim,
                        num_qo_heads=num_qo_heads,
                        num_kv_heads=num_kv_heads,
                        page_size=page_size,
                        max_context_len=max_kv_len,
                        logits_soft_cap=logits_soft_cap,
                        sliding_window=aiter_sliding_window,
                        partition_size=_AITER_PA_V1_PARTITION_SIZE,
                    )

            if reason is None:
                self._max_kv_len = max_kv_len
                self._aiter_max_blocks_per_seq = aiter_max_blocks_per_seq
                self._aiter_empty_rows = (
                    None
                    if aiter_empty_rows is None
                    else aiter_empty_rows.to(self.device, non_blocking=non_blocking)
                )
                self._aiter_partition_size = _AITER_PA_V1_PARTITION_SIZE
                self._aiter_sliding_window = aiter_sliding_window
                self._cached_module = get_batch_decode_aiter_module(
                    q_data_type, kv_data_type, q_data_type, head_dim, head_dim
                )
                self._aiter_so_path, self._aiter_func_name = resolved
                # Skip FA2-style plan_info; AITER kernel doesn't use it.
                self._plan_info = plan_info_vec_as_tensor(
                    [], device=self._float_workspace_buffer.device
                )

                # FA2 shadow plan for return_lse=True; built lazily (AITER PA v1 has no LSE).
                self._fa2_lse_module: Optional[Any] = None
                self._fa2_lse_plan_info: Optional[torch.Tensor] = None
                self._fa2_lse_tensor_core = False
                self._fa2_lse_build_args = (
                    q_data_type,
                    kv_data_type,
                    indptr.dtype,
                    head_dim,
                    pos_encoding_mode,
                    window_left,
                    logits_soft_cap,
                    # Built at the first return_lse run; a CPU indptr is the caller's buffer.
                    indptr_host.clone(),
                    # Page-table lengths; kv_lens_arr_host already is one without seq_lens.
                    kv_lens_arr_host
                    if seq_lens is None
                    else get_seq_lens(indptr_host, last_page_len_host, page_size),
                    batch_size,
                    num_qo_heads,
                    num_kv_heads,
                    page_size,
                )

                # This path returns before the common tail, so it commits the
                # same run()-visible state itself. AITER decode is q_len 1 by
                # construction (plan() refuses or declines anything longer).
                self._batch_size = batch_size
                self._q_len_per_req = q_len_per_req
                self._planned_shapes = (
                    num_qo_heads,
                    num_kv_heads,
                    head_dim,
                    head_dim,
                    page_size,
                    None,  # q rows: run() already checks them exactly
                    None,
                )
                if not self.is_cuda_graph_enabled:
                    # Set unconditionally in eager mode before the tail moved,
                    # so keep setting it here rather than leaving the attribute
                    # absent on this path alone.
                    self._qo_indptr_buf = qo_indptr_host.to(
                        self.device, non_blocking=non_blocking
                    )
                self._pos_encoding_mode = pos_encoding_mode
                self._window_left = window_left
                self._logits_soft_cap = logits_soft_cap
                self._sm_scale = sm_scale
                self._rope_scale = rope_scale
                self._rope_theta = rope_theta
                getattr(self._prepare_fa2_lse_plan, "prepare", lambda: None)()
                return

            # auto promised fa2 when AITER cannot serve; fall through to the
            # tensor-core or plain branch below. Both are capacity-based under
            # graph capture, so a declared max_seq_len does not matter there.
            # The memo keeps later plans from retrying the failed build.
            self._backend = "fa2"
            self._backend_fallback_reason = reason
            self._auto_select_memo = (self._auto_select_memo[0], ("fa2", reason))

        # Plain decode instantiates only some GQA groups (dispatch.cuh); serve the
        # rest on the tensor-core kernel rather than fail the plan.
        self._fa2_tensor_core = self.use_tensor_cores or (
            self._jit_module is None
            and num_qo_heads // num_kv_heads not in _FA2_PLAIN_DECODE_GROUPS
        )
        if self._fa2_tensor_core:
            if self._qo_indptr_buf is None and self.is_cuda_graph_enabled:
                self._qo_indptr_buf = torch.arange(
                    self._fixed_batch_size + 1, dtype=torch.int32, device=self.device
                )
            self._max_kv_len = int(kv_lens_arr_host.max()) if batch_size > 0 else 0
        if self._fa2_tensor_core and batch_size == 0:
            # The batch-prefill planner divides by the batch size; run() returns
            # the empty output without launching.
            self._cached_module = None
            self._plan_info = plan_info_vec_as_tensor(
                [], device=self._float_workspace_buffer.device
            )
        elif self._fa2_tensor_core:
            self._cached_module, self._plan_info = self._plan_tensor_core(
                self._jit_module,
                q_data_type,
                kv_data_type,
                indptr.dtype,
                head_dim,
                pos_encoding_mode,
                window_left,
                logits_soft_cap,
                qo_indptr_host,
                indptr_host,
                planner_kv_lens,
                batch_size,
                q_len_per_req,
                num_qo_heads,
                num_kv_heads,
                page_size,
            )
        else:
            if self._jit_module is not None:
                self._cached_module = self._jit_module
            else:
                self._cached_module = get_batch_decode_module(
                    q_data_type,
                    kv_data_type,
                    q_data_type,
                    indptr.dtype,
                    head_dim,  # head_dim_qk
                    head_dim,  # head_dim_vo
                    PosEncodingMode[pos_encoding_mode].value,
                    window_left != -1,  # use_sliding_window
                    logits_soft_cap > 0,  # use_logits_soft_cap
                )

            self._plan_info = self._cached_module.plan(
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                self._pin_memory_int_workspace_buffer,
                indptr_host,
                batch_size,
                num_qo_heads,
                num_kv_heads,
                page_size,
                self.is_cuda_graph_enabled,
                window_left,
                logits_soft_cap,
                head_dim,
                head_dim,
                torch.empty(0, dtype=q_data_type),
                torch.empty(0, dtype=kv_data_type),
            )
            self._plan_info = plan_info_vec_as_tensor(
                self._plan_info, device=self._float_workspace_buffer.device
            )

        # Past the C++ plan(), the last thing that can raise: a captured graph reads
        # _qo_indptr_buf, so a plan that raised must not leave it describing that plan.
        self._batch_size = batch_size
        self._q_len_per_req = q_len_per_req
        self._planned_shapes = (
            num_qo_heads,
            num_kv_heads,
            head_dim,
            head_dim,
            page_size,
            None,
            None,
        )
        if self.is_cuda_graph_enabled:
            # __init__ already baked arange(batch+1); only a multi-token plan
            # changes it. The buffer exists there only for tensor cores.
            if self.use_tensor_cores and q_len_per_req > 1:
                self._qo_indptr_buf.copy_(qo_indptr_host, non_blocking=non_blocking)
        else:
            self._qo_indptr_buf = qo_indptr_host.to(
                self.device, non_blocking=non_blocking
            )

        self._pos_encoding_mode = pos_encoding_mode
        self._window_left = window_left
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta

    begin_forward = plan

    def _aiter_decode_decline_reason(
        self, q_len_per_req, page_size, group_size, head_dim
    ) -> Optional[str]:
        """Why AITER decode can never serve this plan, checked before the selector:
        under FLASHINFER_AITER_STRICT=1 the selector raises where AITER is unusable."""
        if self._jit_module is not None:
            return "a jit_args custom variant runs only on fa2"
        if q_len_per_req > 1:
            # PA v1's mtp mask is not FlashInfer's bottom-right causal verify mask.
            return f"q_len_per_req={q_len_per_req} (AITER decode serves one row per request)"
        if self.is_cuda_graph_enabled and self.use_tensor_cores:
            # Its fa2 graph is length-agnostic and capture-safe with return_lse;
            # an AITER one is neither.
            return "a tensor-core wrapper under CUDA-graph capture stays on fa2"
        if self.is_cuda_graph_enabled and self._aiter_graph_max_seq_len is None:
            return (
                "CUDA-graph capture without max_seq_len (AITER's grid is fixed at "
                "capture; pass max_seq_len to the wrapper to size it)"
            )
        if self._tc_lse_requested and not self.is_cuda_graph_enabled:
            # Plain fa2 decode can be far slower than AITER, so only a tensor-core
            # wrapper, whose fa2 kernel is what it ran before, stops here.
            return (
                "return_lse=True on a tensor-core wrapper (AITER decode emits no LSE)"
            )
        reason = None
        if head_dim not in _AITER_PA_V1_HEAD_DIMS:
            reason = (
                f"head_dim {head_dim} is outside {_AITER_PA_V1_HEAD_DIMS}, where "
                "AITER PA v1 was measured correct"
            )
        elif group_size > _AITER_PA_V1_MAX_GQA:
            reason = (
                f"GQA group {group_size} exceeds AITER PA v1's {_AITER_PA_V1_MAX_GQA}"
            )
        elif page_size > _AITER_PA_V1_MAX_PAGE_SIZE:
            reason = (
                f"page_size {page_size} exceeds AITER PA v1's "
                f"{_AITER_PA_V1_MAX_PAGE_SIZE}"
            )
        if reason is not None:
            _warn_auto_fallback_once(self.device, reason)
        return reason

    def _plan_tensor_core(
        self,
        jit_module,
        q_data_type,
        kv_data_type,
        indptr_dtype,
        head_dim,
        pos_encoding_mode,
        window_left,
        logits_soft_cap,
        qo_indptr_host,
        indptr_host,
        kv_lens_host,
        batch_size,
        q_len_per_req,
        num_qo_heads,
        num_kv_heads,
        page_size,
    ):
        """Build and plan the batch-prefill kernel that serves tensor-core decode."""
        if jit_module is not None:
            module = jit_module
        else:
            module = get_batch_prefill_module(
                "fa2",
                q_data_type,
                kv_data_type,
                q_data_type,
                indptr_dtype,
                head_dim,  # head_dim_qk
                head_dim,  # head_dim_vo
                PosEncodingMode[pos_encoding_mode].value,
                window_left != -1,  # use_sliding_window
                logits_soft_cap > 0,  # use_logits_soft_cap
                False,  # use_fp16_qk_reduction
            )
        plan_info = module.plan(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._pin_memory_int_workspace_buffer,
            qo_indptr_host,
            indptr_host,
            kv_lens_host,
            batch_size * q_len_per_req,  # total_num_rows
            batch_size,
            num_qo_heads,
            num_kv_heads,
            page_size,
            self.is_cuda_graph_enabled,
            head_dim,
            head_dim,
            # The planner refuses a short causal request; MaskMode in run() is
            # what actually makes a multi-token query causal.
            q_len_per_req > 1,  # causal
            causal_mask_applies=True,
        )
        return module, plan_info_vec_as_tensor(
            plan_info, device=self._float_workspace_buffer.device
        )

    def _run_tensor_core(
        self,
        module,
        plan_info,
        qo_indptr,
        q,
        k_cache,
        v_cache,
        out,
        lse,
        mask_mode,
        window_left,
        enable_pdl,
        logits_soft_cap,
        sm_scale,
        rope_scale,
        rope_theta,
        page_size,
        sinks,
        jit_args,
    ) -> None:
        """Run a plan from :meth:`_plan_tensor_core`; ``jit_args`` is a custom variant's tail."""
        run_args = [
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            plan_info,
            q,
            k_cache,
            v_cache,
            qo_indptr,
            self._paged_kv_indptr_buf,
            self._paged_kv_indices_buf,
            self._paged_kv_last_page_len_buf,
            out,
            lse,
            mask_mode,
            TensorLayout[self._kv_layout].value,
            window_left,
            enable_pdl,
        ]
        if jit_args is not None:
            run_args.extend(jit_args)
        else:
            run_args += [
                None,  # packed_custom_mask
                None,  # mask_indptr_buf
                _get_cache_alibi_slopes_buf(q.shape[1], q.device),
                None,  # maybe_prefix_len_ptr
                None,  # maybe_token_pos_in_items_ptr
                None,  # maybe_max_item_len_ptr
                logits_soft_cap,
                sm_scale,
                None,  # scale_q, not supported yet
                None,  # scale_k
                None,  # scale_v
                rope_scale,
                rope_theta,
                0,  # token_pos_in_items_len
                self._workspace_size,
                self._num_qo_heads,
                self._num_kv_heads,
                self._block_tables,
                self._kv_lens_buffer,
                page_size,
                None,  # max_q_len: the fa2 paged_run wrapper drops it
                self._max_kv_len,
                None,  # batch_size
                None,  # cum_seq_lens_q
                None,  # cum_seq_lens_kv
                sinks,
            ]
        module.paged_run(*run_args)

    def _prepare_fa2_lse_plan_eager(self) -> None:
        if torch.cuda.is_current_stream_capturing():
            # The shadow plan is built lazily and re-nulled by every plan(), so
            # capturing it would JIT-load inside the graph and later replay a
            # freed plan_info. Eager calls are fine, hence the capture check
            # rather than is_cuda_graph_enabled.
            raise ValueError(
                "return_lse=True is not supported for AITER decode under "
                "CUDA-graph capture (PA v1 emits no LSE and its FA2 shadow "
                "plan is not capture-safe); use backend='fa2'."
            )
        self._ensure_fa2_lse_plan()

    # The shadow plan calls an unregistered plan op, so torch.compile runs it
    # outside the graph rather than tracing it.
    def _prepare_fa2_lse_plan_dispatch(self) -> None:
        self._prepare_fa2_lse_plan_eager()

    _prepare_fa2_lse_plan = untraced(
        _prepare_fa2_lse_plan_dispatch,
        reason="AITER PA v1 emits no LSE, so return_lse=True builds an fa2 shadow "
        "plan outside the graph; use backend='fa2' for fullgraph=True.",
    )

    def _ensure_fa2_lse_plan(self) -> None:
        if self._fa2_lse_plan_info is not None:
            return
        self._tc_lse_requested = self.use_tensor_cores
        (
            q_data_type,
            kv_data_type,
            indptr_dtype,
            head_dim,
            pos_encoding_mode,
            window_left,
            logits_soft_cap,
            indptr_host,
            kv_lens_host,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            page_size,
        ) = self._fa2_lse_build_args

        if self.device not in _aiter_lse_fallback_warned:
            _aiter_lse_fallback_warned.add(self.device)
            logger.warning(
                "AITER decode wrapper on device %s received a return_lse=True call; "
                "dispatching through an FA2 shadow plan (AITER PA v1 does not "
                "output log-sum-exp). Expect a per-call performance cliff vs. "
                "return_lse=False on the same wrapper.",
                self.device,
            )

        # The plain decode kernel dispatches only these GQA groups (dispatch.cuh);
        # a tensor-core caller also expects its own kernel's numerics.
        self._fa2_lse_tensor_core = self.use_tensor_cores or (
            num_qo_heads // num_kv_heads not in _FA2_PLAIN_DECODE_GROUPS
        )
        if self._fa2_lse_tensor_core:
            qo_indptr_host = _get_range_buf(batch_size + 1, "cpu")
            self._fa2_lse_module, self._fa2_lse_plan_info = self._plan_tensor_core(
                None,
                q_data_type,
                kv_data_type,
                indptr_dtype,
                head_dim,
                pos_encoding_mode,
                window_left,
                logits_soft_cap,
                qo_indptr_host,
                indptr_host,
                kv_lens_host,
                batch_size,
                1,  # q_len_per_req: AITER decode serves one token per request
                num_qo_heads,
                num_kv_heads,
                page_size,
            )
            self._fa2_lse_qo_indptr = qo_indptr_host.to(self.device)
            return

        self._fa2_lse_module = get_batch_decode_module(
            q_data_type,
            kv_data_type,
            q_data_type,
            indptr_dtype,
            head_dim,
            head_dim,
            PosEncodingMode[pos_encoding_mode].value,
            window_left != -1,
            logits_soft_cap > 0,
        )
        fa2_lse_plan = self._fa2_lse_module.plan(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._pin_memory_int_workspace_buffer,
            indptr_host,
            batch_size,
            num_qo_heads,
            num_kv_heads,
            page_size,
            self.is_cuda_graph_enabled,
            window_left,
            logits_soft_cap,
            head_dim,
            head_dim,
            torch.empty(0, dtype=q_data_type),
            torch.empty(0, dtype=kv_data_type),
        )
        self._fa2_lse_plan_info = plan_info_vec_as_tensor(
            fa2_lse_plan, device=self._float_workspace_buffer.device
        )

    def forward(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        pos_encoding_mode: str = "NONE",
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> torch.Tensor:
        r"""Warning: this function is deprecated, please use :meth:`run` instead."""
        self._pos_encoding_mode = pos_encoding_mode
        self._window_left = window_left
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        return self.run(
            q, paged_kv_cache, q_scale=q_scale, k_scale=k_scale, v_scale=v_scale
        )

    @overload
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[False] = False,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor: ...

    @overload
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: Literal[True] = True,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]: ...

    @flashinfer_api
    def run(
        self,
        q: torch.Tensor,
        paged_kv_cache: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        *args,
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        out: Optional[torch.Tensor] = None,
        lse: Optional[torch.Tensor] = None,
        return_lse: bool = False,
        enable_pdl: Optional[bool] = None,
        window_left: Optional[int] = None,
        sinks: Optional[torch.Tensor] = None,
        q_len_per_req: Optional[int] = None,
        skip_softmax_threshold_scale_factor: Optional[float] = None,
        kv_cache_sf: Optional[torch.Tensor] = None,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        r"""Compute batch decode attention between query and paged kv cache.

        Parameters
        ----------
        q : torch.Tensor
            The query tensor, shape:
            ``[batch_size * q_len_per_req, num_qo_heads, head_dim]``
            (``q_len_per_req`` is 1 for ordinary decode).
        paged_kv_cache : Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            The paged KV-Cache stored as a tuple of tensors or a single tensor:

            * a tuple ``(k_cache, v_cache)`` of 4-D tensors, each with shape:
              ``[max_num_pages, page_size, num_kv_heads, head_dim]`` if :attr:`kv_layout` is ``NHD``,
              and ``[max_num_pages, num_kv_heads, page_size, head_dim]`` if :attr:`kv_layout` is ``HND``.

            * a single 5-D tensor with shape:
              ``[max_num_pages, 2, page_size, num_kv_heads, head_dim]`` if
              :attr:`kv_layout` is ``NHD``, and
              ``[max_num_pages, 2, num_kv_heads, page_size, head_dim]`` if
              :attr:`kv_layout` is ``HND``. Where ``paged_kv_cache[:, 0]`` is the key-cache and
              ``paged_kv_cache[:, 1]`` is the value-cache.
        *args
            Additional arguments for the custom kernel.
        q_scale : Optional[float]
            The calibration scale of query for fp8 input, if not provided, will be set to ``1.0``.
        k_scale : Optional[float]
            The calibration scale of key for fp8 input, if not provided, will be set to ``1.0``.
        v_scale : Optional[float]
            The calibration scale of value for fp8 input, if not provided, will be set to ``1.0``.
        out : Optional[torch.Tensor]
            The output tensor, if not provided, will be allocated internally.
        lse : Optional[torch.Tensor]
            The log-sum-exp of attention logits, if not provided, will be allocated internally.
        return_lse : bool
            Whether to return the logsumexp of attention scores, defaults to ``False``.
        enable_pdl : bool
            Whether to enable Programmatic Dependent Launch (PDL). See https://docs.nvidia.com/cuda/cuda-c-programming-guide/#programmatic-dependent-launch-and-synchronization
            Only supported for >= sm90, and currently only for FA2 and CUDA core decode.
        q_len_per_req : Optional[int]
            Query tokens per request. ``None`` infers it from ``q``; a value
            given here is checked against ``q`` and against the planned value.
            ``q`` is ``[batch_size * q_len_per_req, num_qo_heads, head_dim]``.
        Returns
        -------
        Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
            With ``N = batch_size * q_len_per_req``:
            if :attr:`return_lse` is ``False``, the attention output, shape: ``[N, num_qo_heads, head_dim]``.
            If :attr:`return_lse` is ``True``, a tuple of two tensors:

            * attention output, shape: ``[N, num_qo_heads, head_dim]``
            * logsumexp of attention scores, shape: ``[N, num_qo_heads]``.
        """
        reject_cuda_only(
            "skip_softmax_threshold_scale_factor",
            skip_softmax_threshold_scale_factor,
            None,
        )
        reject_cuda_only("kv_cache_sf", kv_cache_sf, None)
        # No ROCm decode kernel applies attention sinks; dropping them is wrong output.
        reject_cuda_only("sinks", sinks, None)

        # Resolved before the AITER branch below, not just before the tensor-core
        # one: AITER's PA v1 kernel reads q as [batch, heads, dim], so a query
        # carrying multiple rows per request has to be rejected before it gets
        # there rather than being silently misread.
        # Under cudagraph the paged buffers are allocated in __init__, so they
        # cannot stand in for "has a plan" -- the check has to be on plan state.
        if self._plan_info is None:
            raise ValueError("plan info is not initialized; call plan() first")
        k_cache, v_cache = _unpack_paged_kv_cache(paged_kv_cache, self._kv_layout)
        _check_run_matches_plan(
            self._planned_shapes, q, k_cache, v_cache, self._kv_layout
        )
        planned_q_len = self._q_len_per_req or 1
        actual_batch_size = self._batch_size
        if q_len_per_req is not None:
            warnings.warn(
                "Passing `q_len_per_req` to BatchDecodeWithPagedKVCacheWrapper.run() "
                "is deprecated; pass it to plan() instead.",
                DeprecationWarning,
                stacklevel=2,
            )
        if q_len_per_req is None:
            # Exact division, not floor: at batch_size=3 a stray q of 5 rows
            # floors to 1, matches the planned value, and leaves the trailing
            # rows of `out` uninitialised because the kernel only writes 3.
            # A zero-request plan has nothing to divide by, so it takes the
            # same rule spelled out: no rows at all.
            if actual_batch_size == 0:
                if q.size(0) != 0:
                    raise ValueError(
                        f"q.shape[0] ({q.size(0)}) must be 0: plan() was called "
                        "with an empty batch."
                    )
                q_len_per_req = planned_q_len
            elif q.size(0) % actual_batch_size:
                raise ValueError(
                    f"q.shape[0] ({q.size(0)}) is not a multiple of batch_size "
                    f"({actual_batch_size}); q must be "
                    "[batch_size * q_len_per_req, num_qo_heads, head_dim]."
                )
            else:
                q_len_per_req = q.size(0) // actual_batch_size
        elif q.size(0) != actual_batch_size * q_len_per_req:
            raise ValueError(
                f"q.shape[0] ({q.size(0)}) does not match batch_size * q_len_per_req "
                f"({actual_batch_size} * {q_len_per_req} = "
                f"{actual_batch_size * q_len_per_req})."
            )
        if q_len_per_req > 1 and not self.use_tensor_cores:
            # Ahead of the equality check, whose message would tell the caller to
            # re-plan with this q_len_per_req -- which this wrapper cannot do.
            raise ValueError(
                f"q implies q_len_per_req={q_len_per_req}, but the non-tensor-core "
                "decode kernel only supports q_len_per_req=1."
            )
        if q_len_per_req != planned_q_len:
            raise ValueError(
                f"q implies q_len_per_req={q_len_per_req} but plan() used "
                f"{planned_q_len}; re-plan with the matching q_len_per_req."
            )
        # No use_tensor_cores check here: plan() refuses q_len_per_req > 1 without
        # it, and the equality above ties this call to that plan.

        # ROCm has no PDL: the default resolves to off, and only an explicit request warns.
        enable_pdl = ignore_enable_pdl(enable_pdl)
        if self._kv_layout == "NHD":
            page_size = k_cache.shape[1]
        else:
            page_size = k_cache.shape[2]
        _check_cached_qkv_data_type(
            q, k_cache, self._cached_q_data_type, self._cached_kv_data_type
        )

        pos_encoding_mode = self._pos_encoding_mode
        window_left = self._window_left if window_left is None else window_left
        # NOTE(Siyuan): since window_left is appeared in the plan function, we
        # need to make sure it is the same as the one in the plan function.
        # Remove this check if the backend supports dynamic window_left.
        assert window_left == self._window_left
        logits_soft_cap = self._logits_soft_cap
        sm_scale = self._sm_scale
        rope_scale = self._rope_scale
        rope_theta = self._rope_theta
        _check_pos_encoding_mode(pos_encoding_mode)
        if logits_soft_cap is None:
            logits_soft_cap = 0.0
        if sm_scale is None:
            head_dim = q.shape[-1]
            sm_scale = 1.0 / math.sqrt(head_dim)
        if q_scale is not None:
            sm_scale *= q_scale
        if k_scale is not None:
            sm_scale *= k_scale
        if rope_scale is None:
            rope_scale = 1.0
        if rope_theta is None:
            rope_theta = 1e4

        if return_lse:
            if lse is None:
                lse = torch.empty(
                    (q.size(0), q.size(1)), dtype=torch.float32, device=q.device
                )
            else:
                check_shape_dtype_device(
                    lse, (q.size(0), q.size(1)), torch.float32, q.device, "lse"
                )

        if out is None:
            # Contiguous whatever q's layout: every decode kernel writes o densely.
            out = torch.empty_like(q, memory_format=torch.contiguous_format)
        else:
            check_shape_dtype_device(out, q.shape, q.dtype, q.device, "out")

        if self._backend == "aiter":
            if self._batch_size == 0:  # an empty grid is a launch error, not a no-op
                return (out, lse) if return_lse else out
            if return_lse:
                self._prepare_fa2_lse_plan()
                if self._fa2_lse_tensor_core:
                    self._run_tensor_core(
                        self._fa2_lse_module,
                        self._fa2_lse_plan_info,
                        self._fa2_lse_qo_indptr,
                        q,
                        k_cache,
                        v_cache,
                        out,
                        lse,
                        MaskMode.NON_CAUSAL.value,
                        window_left,
                        enable_pdl,
                        logits_soft_cap,
                        sm_scale,
                        rope_scale,
                        rope_theta,
                        page_size,
                        None,  # sinks: refused above
                        None,
                    )
                else:
                    self._fa2_lse_module.run(
                        self._float_workspace_buffer,
                        self._int_workspace_buffer,
                        self._fa2_lse_plan_info,
                        q,
                        k_cache,
                        v_cache,
                        self._paged_kv_indptr_buf,
                        self._paged_kv_indices_buf,
                        self._paged_kv_last_page_len_buf,
                        out,
                        lse,
                        TensorLayout[self._kv_layout].value,
                        window_left,
                        enable_pdl,
                        _get_cache_alibi_slopes_buf(q.shape[1], q.device),
                        logits_soft_cap,
                        sm_scale,
                        rope_scale,
                        rope_theta,
                    )
                if v_scale is not None:
                    if is_float8(out):
                        out = (out.to(torch.float32) * v_scale).to(out.dtype)
                    else:
                        out *= v_scale
                return (out, lse)
            if self._aiter_max_blocks_per_seq == 0:
                # No request has a page: return fa2's zeros, as AITER's reduce would
                # read partition -1.
                out.zero_()
                return out
            self._cached_module.run(
                q,
                k_cache,
                v_cache,
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._paged_kv_last_page_len_buf,
                out,
                self._aiter_so_path,
                self._aiter_func_name,
                self._max_kv_len or 0,
                self._aiter_partition_size,
                self._aiter_sliding_window,
                logits_soft_cap,
                sm_scale,
                self._aiter_max_blocks_per_seq,
            )
            if self._aiter_empty_rows is not None:
                out[self._aiter_empty_rows] = 0
            if v_scale is not None:
                if is_float8(out):
                    out = (out.to(torch.float32) * v_scale).to(out.dtype)
                else:
                    out *= v_scale
            return (out, lse) if return_lse else out

        if self._fa2_tensor_core and self._batch_size == 0:
            return (out, lse) if return_lse else out
        if self._fa2_tensor_core:
            self._run_tensor_core(
                self._cached_module,
                self._plan_info,
                self._qo_indptr_buf,
                q,
                k_cache,
                v_cache,
                out,
                lse,
                # Multi-token verify is causal within each request. The ROCm
                # kernel's causal mask is bottom-right aligned, so the last of
                # the q_len_per_req rows sees the whole KV — which is what makes
                # this the speculative-decode verify semantics. Keyed on the
                # planned length, since that is what the plan above was built
                # for; the check earlier ties the inferred value to it.
                (
                    MaskMode.CAUSAL.value
                    if planned_q_len > 1
                    else MaskMode.NON_CAUSAL.value
                ),
                window_left,
                enable_pdl,
                logits_soft_cap,
                sm_scale,
                rope_scale,
                rope_theta,
                page_size,
                sinks,
                list(args) if self._jit_module is not None else None,
            )
        else:
            plan_info = self._plan_info

            run_args = [
                self._float_workspace_buffer,
                self._int_workspace_buffer,
                plan_info,
                q,
                k_cache,
                v_cache,
                self._paged_kv_indptr_buf,
                self._paged_kv_indices_buf,
                self._paged_kv_last_page_len_buf,
                out,
                lse,
                TensorLayout[self._kv_layout].value,
                window_left,
                enable_pdl,
            ]

            if self._jit_module is not None:
                run_args.extend(list(args))
            else:
                run_args += [
                    _get_cache_alibi_slopes_buf(q.shape[1], q.device),
                    logits_soft_cap,
                    sm_scale,
                    rope_scale,
                    rope_theta,
                ]

            self._cached_module.run(*run_args)
        if v_scale is not None:
            # TODO(Zihao): fused into kernel
            if is_float8(out):
                out = (out.to(torch.float32) * v_scale).to(out.dtype)
            else:
                out *= v_scale

        return (out, lse) if return_lse else out

    def forward_return_lse(
        self,
        q: torch.Tensor,
        paged_kv_cache: torch.Tensor,
        pos_encoding_mode: str = "NONE",
        q_scale: Optional[float] = None,
        k_scale: Optional[float] = None,
        v_scale: Optional[float] = None,
        window_left: int = -1,
        logits_soft_cap: Optional[float] = None,
        sm_scale: Optional[float] = None,
        rope_scale: Optional[float] = None,
        rope_theta: Optional[float] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        r"""Warning: this function is deprecated, please use :meth:`run_return_lse` instead."""
        self._pos_encoding_mode = pos_encoding_mode
        self._window_left = window_left
        self._logits_soft_cap = logits_soft_cap
        self._sm_scale = sm_scale
        self._rope_scale = rope_scale
        self._rope_theta = rope_theta
        return self.run(
            q,
            paged_kv_cache,
            q_scale=q_scale,
            k_scale=k_scale,
            v_scale=v_scale,
            return_lse=True,
        )

    run_return_lse = functools.partialmethod(run, return_lse=True)

    def end_forward(self) -> None:
        r"""Warning: this function is deprecated and has no effect."""
        pass


class CUDAGraphBatchDecodeWithPagedKVCacheWrapper(BatchDecodeWithPagedKVCacheWrapper):
    r"""CUDAGraph-compatible Wrapper class for decode attention with paged kv-cache (first
    proposed in `vLLM <https://arxiv.org/abs/2309.06180>`_) for batch of requests.

    Note that this wrapper may not be as efficient as :class:`BatchDecodeWithPagedKVCacheWrapper`
    because we won't dispatch to different kernels for different batch sizes/sequence lengths/etc
    to accommodate the CUDAGraph requirement.

    Check :ref:`our tutorial<kv-layout>` for page table layout.

    Note
    ----
    The :meth:`plan` method could not be captured by CUDAGraph.

    See Also
    --------
    :class:`BatchDecodeWithPagedKVCacheWrapper`
    """

    def __init__(
        self,
        workspace_buffer: torch.Tensor,
        indptr_buffer: torch.Tensor,
        indices_buffer: torch.Tensor,
        last_page_len_buffer: torch.Tensor,
        kv_layout: str = "NHD",
        use_tensor_cores: bool = False,
        backend: str = "auto",
        max_seq_len: Optional[int] = None,
    ) -> None:
        r"""Constructor of :class:`BatchDecodeWithPagedKVCacheWrapper`.

        Parameters
        ----------
        workspace_buffer : torch.Tensor
            The user reserved workspace buffer on GPU used to store auxiliary data structures,
            recommended size is 128MB, the device of the workspace buffer should be the
            same as the device of the input tensors.

        indptr_buffer : torch.Tensor
            The user reserved buffer on GPU to store the indptr of the paged kv cache, should
            be large enough to store the indptr of maximum batch size (``[max_batch_size + 1]``)
            during the lifecycle of this wrapper.

        indices_buffer : torch.Tensor
            The user reserved buffer on GPU to store the page indices of the paged kv cache,
            should be large enough to store the maximum number of page indices
            (``max_num_pages``) during the lifecycle of this wrapper.

        last_page_len_buffer : torch.Tensor
            The user reserved buffer on GPU to store the number of entries in the last page,
            should be large enough to store the maximum batch size (``[max_batch_size]``)
            during the lifecycle of this wrapper.

        use_tensor_cores : bool
            Whether to use tensor cores for the computation. Will be faster for large group
            size in grouped query attention. Defaults to ``False``. This wrapper
            always captures, so under ``auto`` a tensor-core wrapper stays on fa2 and
            only a plain one with ``max_seq_len`` reaches AITER.

        kv_layout : str
            The layout of the input k/v tensors, could be either ``NHD`` or ``HND``.

        backend : str
            Decode backend (``auto``/``fa2``/``aiter``). Defaults to ``auto``. With
            ``max_seq_len`` set, ``auto`` may select AITER under graph capture.

        max_seq_len : Optional[int]
            Capacity hint (max per-seq KV length) enabling capture-order-independent
            AITER decode under CUDA graph. See
            :class:`BatchDecodeWithPagedKVCacheWrapper` for details.
        """
        super().__init__(
            workspace_buffer,
            kv_layout,
            use_cuda_graph=True,
            use_tensor_cores=use_tensor_cores,
            paged_kv_indptr_buffer=indptr_buffer,
            paged_kv_indices_buffer=indices_buffer,
            paged_kv_last_page_len_buffer=last_page_len_buffer,
            backend=backend,
            max_seq_len=max_seq_len,
        )
