# -------------------------------------------------------------------------
# This file is part of the MindStudio project.
# Copyright (c) 2026 Huawei Technologies Co.,Ltd.
#
# MindStudio is licensed under Mulan PSL v2.
# You can use this software according to the terms and conditions of the Mulan PSL v2.
# You may obtain a copy of Mulan PSL v2 at:
#
#          http://license.coscl.org.cn/MulanPSL2
#
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND,
# EITHER EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT,
# MERCHANTABILITY OR FIT FOR A PARTICULAR PURPOSE.
# See the Mulan PSL v2 for more details.
# -------------------------------------------------------------------------

"""Shared K3/K3.1 SP contracts, including padding and shared expert TP."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from tensor_cast.layers.moe_layer import ParallelMoELayer
from tensor_cast.layers.parallel_linear import RowParallelLinear
from tensor_cast.transformers.builtin_model.kimi_k3 import _install_attn_res_op
from tensor_cast.transformers.builtin_model.kimi_k3 import KimiSPTextModel
from tensor_cast.transformers.builtin_model import kimi_k3 as kimi_family


class Group:
    world_size = 4
    rank_group = [0, 1, 2, 3]

    def __init__(self):
        self.calls = []

    def slice(self, x, dim=0):
        self.calls.append(('slice', x.shape))
        return x.narrow(dim, 0, x.shape[dim] // self.world_size)

    def all_gather(self, x, dim=0):
        self.calls.append(('gather', x.shape))
        shape = list(x.shape)
        shape[dim] *= self.world_size
        return x.new_empty(shape)

    def reduce_scatter(self, x, dim=0):
        self.calls.append(('scatter', x.shape))
        assert x.shape[dim] % self.world_size == 0
        shape = list(x.shape)
        shape[dim] //= self.world_size
        return x.new_empty(shape)


@pytest.mark.parametrize('sp,tp', [(False, 8), (False, 1), (True, 1), (True, 8)])
@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('stage_id,start,end', [(0, 0, 24), (1, 24, 48), (2, 48, 72), (3, 72, 93)])
def test_pipeline_stage_rebases_attention_independently_of_sp(monkeypatch, sp, tp, sparse, stage_id, start, end):
    from tensor_cast.pipeline_parallel import PipelineStageSpec
    from tensor_cast.transformers.builtin_model.kimi_k31 import validate_dsa_config

    full = list(range(4, 93, 4)) + [93]
    text = SimpleNamespace(
        num_hidden_layers=93,
        linear_attn_config={'full_attn_layers': full, 'kda_layers': [i for i in range(1, 94) if i not in full]},
    )
    if sparse:
        text.dsa_config = {
            'dsa_layers': full.copy(),
            'index_topk': 2048,
            'index_head_dim': 128,
            'index_num_heads': 32,
            'index_rope_dim': 0,
            'indexer_use_fp8': False,
            'index_k_norm_type': 'layernorm',
            'index_topk_freq': 1,
            'index_skip_topk_offset': 1,
        }
    hf = SimpleNamespace(get_text_config=lambda: text)
    stage_config = SimpleNamespace(hf_config=hf, parallel_config=SimpleNamespace(tensor_parallel_size=tp))
    stage = PipelineStageSpec(stage_id, 4, start, end, stage_id == 0, stage_id == 3)
    monkeypatch.setattr(kimi_family.config.compilation.passes, 'enable_sequence_parallel', sp)

    kimi_family._configure_kimi_pipeline_stage(stage_config, stage)
    expected_full = [i - start for i in full if start < i <= end]
    assert text.num_hidden_layers == end - start
    assert text.linear_attn_config['full_attn_layers'] == expected_full
    assert set(text.linear_attn_config['kda_layers']) == set(range(1, end - start + 1)) - set(expected_full)
    if sp and tp > 1:
        assert hf._kimi_pipeline_stage is stage
    else:
        assert not hasattr(hf, '_kimi_pipeline_stage')
    if sparse:
        assert text.dsa_config['dsa_layers'] == expected_full
        validate_dsa_config(text)


class Projection(RowParallelLinear):
    def __init__(self, group):
        nn.Module.__init__(self)
        self.tp_group = group
        self.gather_slice_data = False
        self.reduce_output = True
        self.inputs = []

    def forward(self, x):
        assert not self.reduce_output
        self.inputs.append(x.shape)
        return x


class Norm(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(32, device='meta'))
        self.variance_epsilon = 1e-5
        self.inputs = []

    def forward(self, x):
        self.inputs.append(x.shape)
        return x


class Attention(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.o_proj = Projection(group)
        self._extra_forward_kwargs = {'attention_meta': SimpleNamespace(is_decode_values=[True])}

    def forward(self, hidden_states, **kwargs):
        return self.o_proj(hidden_states)


class Dense(nn.Module):
    def __init__(self, group):
        super().__init__()
        self.down_proj = Projection(group)

    def forward(self, x):
        return self.down_proj(x)


class Layer(nn.Module):
    def __init__(self, group, index):
        super().__init__()
        self.layer_idx = index
        self.attn_res_block_size = 2
        self.self_attn = Attention(group)
        self.mlp = Dense(group)
        for name in ('self_attention_res_norm', 'mlp_res_norm', 'input_layernorm', 'post_attention_layernorm'):
            setattr(self, name, Norm())
        self.self_attention_res_proj = nn.Linear(32, 1, bias=False, device='meta')
        self.mlp_res_proj = nn.Linear(32, 1, bias=False, device='meta')


class Body(nn.Module):
    use_attn_residuals = True

    def __init__(self, group):
        super().__init__()
        self.layers = nn.ModuleList([Layer(group, i) for i in range(4)])
        self.norm = Norm()
        self.output_blocks = None

    def _apply_output_attn_res(self, hidden, blocks):
        self.output_blocks = blocks.shape
        return hidden


@pytest.mark.parametrize('tokens', [16, 17, 1])
def test_decoder_local_residuals_and_full_attention_tokens(tokens):
    _install_attn_res_op()
    group = Group()
    body = Body(group)
    model = KimiSPTextModel(body, group)
    result = model(inputs_embeds=torch.empty(1, tokens, 32, device='meta'))
    local = (tokens + 3) // 4
    assert result.last_hidden_state.shape == (1, tokens, 32)
    assert body.output_blocks == (local, 2, 32)
    for layer in body.layers:
        assert layer.input_layernorm.inputs == []  # RMSNorm is inside attn_res_fused.
        assert layer.post_attention_layernorm.inputs == []
        assert layer.self_attn.o_proj.inputs == [torch.Size([1, tokens, 32])]
        assert layer.mlp.down_proj.inputs == [torch.Size([local * 4, 32])]
    assert sum(name == 'slice' for name, _ in group.calls) == 1
    assert sum(name == 'scatter' for name, _ in group.calls) == 8


def test_prefill_preserves_full_attention_and_local_norm_tokens():
    _install_attn_res_op()
    body = Body(Group())
    body.layers[0].self_attn._extra_forward_kwargs['attention_meta'].is_decode_values = [False]
    model = KimiSPTextModel(body, Group())
    result = model(inputs_embeds=torch.empty(1, 17, 32, device='meta'))
    assert result.last_hidden_state.shape == (1, 17, 32)
    assert body.layers[0].input_layernorm.inputs == []
    assert body.layers[0].self_attn.o_proj.inputs == [torch.Size([1, 17, 32])]


@pytest.mark.parametrize('sparse', [False, True])
def test_sp_scope_and_pp_guard(monkeypatch, sparse):
    monkeypatch.setattr(kimi_family.config.compilation.passes, 'enable_sequence_parallel', False)
    assert not kimi_family.kimi_sequence_parallel_enabled(None)
    monkeypatch.setattr(kimi_family.config.compilation.passes, 'enable_sequence_parallel', True)
    text = SimpleNamespace(dsa_config={'index_topk': 2048}) if sparse else SimpleNamespace()
    hf = SimpleNamespace(model_type='kimi_k3', get_text_config=lambda: text)
    parallel = SimpleNamespace(tensor_parallel_size=1, source_pipeline_parallel_size=4)
    model = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf, parallel_config=parallel))
    assert not kimi_family.kimi_sequence_parallel_enabled(model)
    parallel.tensor_parallel_size = 4
    assert kimi_family.kimi_sequence_parallel_enabled(model)


@pytest.mark.parametrize('sparse', [False, True])
@pytest.mark.parametrize('pipeline', [False, True])
def test_family_configure_selects_shared_sp_and_kda_continuation(monkeypatch, sparse, pipeline):
    monkeypatch.setattr(kimi_family.config.compilation.passes, 'enable_sequence_parallel', True)
    group = Group()

    class KimiLinearModel(Body):
        pass

    body = KimiLinearModel(group)
    for layer in body.layers:
        for attr in ('q_conv1d', 'f_a_proj', 'f_b_proj'):
            setattr(layer.self_attn, attr, nn.Identity())
    container = nn.Module()
    container.body = body
    text = SimpleNamespace(dsa_config={'index_topk': 2048}) if sparse else SimpleNamespace()
    hf = SimpleNamespace(model_type='kimi_k3', get_text_config=lambda: text)
    if pipeline:
        hf._kimi_pipeline_stage = SimpleNamespace(layer_start=24)
    model = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=hf,
            parallel_config=SimpleNamespace(tensor_parallel_size=4),
            has_draft_spec=lambda: False,
            mtp_config=None,
        ),
        _inner=container,
        parallel_group_manager=SimpleNamespace(tp_group=group),
    )
    kimi_family.configure_kimi_sequence_parallel(model)
    assert isinstance(container.body, KimiSPTextModel)
    assert container.body.layer_offset == (24 if pipeline else 0)
    assert all(layer.self_attn._kimi_varlen_prefill for layer in body.layers)
    assert all(not layer.self_attn.o_proj.reduce_output for layer in body.layers)
    if pipeline:
        assert model._pipeline_body_path == 'body'
        assert model._pipeline_stage is hf._kimi_pipeline_stage


def test_mixed_phase_remains_explicitly_rejected():
    body = Body(Group())
    body.layers[0].self_attn._extra_forward_kwargs['attention_meta'].is_decode_values = [False, True]
    model = KimiSPTextModel(body, Group())
    with pytest.raises(ValueError, match='pure Prefill or pure Decode'):
        model(inputs_embeds=torch.empty(1, 17, 32, device='meta'))


def test_pp_transfers_full_tokens_and_residual_blocks_across_unaligned_boundary():
    _install_attn_res_op()
    from tensor_cast.pipeline_parallel import PipelineStageSpec

    group0, group1 = Group(), Group()
    body0, body1 = Body(group0), Body(group1)
    body0.embed_tokens = nn.Embedding(16, 32, device='meta')
    body0.layers = nn.ModuleList(list(body0.layers)[:3])
    body1.layers = nn.ModuleList(list(body1.layers)[:1])
    body1.config = SimpleNamespace(hidden_size=32)
    model0, model1 = KimiSPTextModel(body0, group0), KimiSPTextModel(body1, group1)
    model1.layer_offset = 3
    stage0 = PipelineStageSpec(0, 2, 0, 3, True, False)
    stage1 = PipelineStageSpec(1, 2, 3, 4, False, True)
    meta = SimpleNamespace(is_decode_values=[False, False], query_lens_values=[7, 10], seq_lens_values=[7, 30])
    positions = torch.empty(1, 17, dtype=torch.int64, device='meta')
    ids = torch.empty_like(positions)
    packed = model0.forward_pipeline(ids, positions, None, stage0, attention_meta=meta)
    assert packed.shape == (1, 17, 96)  # hidden + two AttnRes blocks
    assert body0.output_blocks is None  # no premature final AttnRes
    result = model1.forward_pipeline(None, positions, packed, stage1, attention_meta=meta)
    assert result.shape == (1, 17, 32)
    assert body1.output_blocks == (5, 2, 32)  # global index 3 doesn't start a new block
    assert group0.calls[-1] == ('gather', torch.Size([5, 96]))
    assert group1.calls[0] == ('slice', torch.Size([20, 96]))


def test_varlen_kda_internal_chunks_and_state_are_per_request():
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo
    from tensor_cast.performance_model.linear_attention import chunk_gated_delta_rule_ops

    q = torch.empty(1, 66, 6, 128, dtype=torch.bfloat16, device='meta')
    beta = torch.empty(1, 66, 6, dtype=torch.bfloat16, device='meta')
    op = torch.ops.tensor_cast.linear_attn_varlen_chunk_gated_delta_rule.default
    args = (q, q, q, beta, q, [33, 33], [0, 100], 64)
    out = op(*args)
    p = OpInvokeInfo(op, args, {}, out).get_perf_properties()
    assert out.shape == q.shape
    assert p.compute_ops[torch.float32].mma_ops == 2 * chunk_gated_delta_rule_ops(1, 33, 6, 128, 128, 64)[0]
    # Same query shapes: continuation changes state reads, not math or launches.
    args0 = (q, q, q, beta, q, [33, 33], [0, 0], 64)
    p0 = OpInvokeInfo(op, args0, {}, op(*args0)).get_perf_properties()
    assert p.memory_read_bytes - p0.memory_read_bytes == 6 * 128 * 128 * 4
    assert p.extra_static_cost_count == p0.extra_static_cost_count
    with pytest.raises(ValueError, match='boundaries'):
        op(q, q, q, beta, q, [33], [0], 64)


def test_varlen_conv_tail_is_carried_per_request_not_per_sp_rank():
    from tensor_cast.performance_model.op_invoke_info import OpInvokeInfo

    x = torch.empty(1, 18 * 128, 50, dtype=torch.bfloat16, device='meta')
    weights = [torch.empty(96 * 128, 4, dtype=torch.float32, device='meta') for _ in range(3)]
    op = torch.ops.tensor_cast.linear_attn_varlen_causal_conv.default
    args = (x, *weights, [33, 17], [0, 512], 4)
    p = OpInvokeInfo(op, args, {}, op(*args)).get_perf_properties()
    args0 = (x, *weights, [33, 17], [0, 0], 4)
    p0 = OpInvokeInfo(op, args0, {}, op(*args0)).get_perf_properties()
    assert p.memory_read_bytes - p0.memory_read_bytes == 18 * 128 * 3 * 2
    assert p.memory_write_bytes == p0.memory_write_bytes
    assert p.compute_ops == p0.compute_ops


def test_pp_payload_mismatch_fails_before_attention():
    from tensor_cast.pipeline_parallel import PipelineStageSpec

    body = Body(Group())
    body.config = SimpleNamespace(hidden_size=32)
    model = KimiSPTextModel(body, Group())
    stage = PipelineStageSpec(1, 2, 3, 4, False, True)
    positions = torch.empty(1, 17, dtype=torch.int64, device='meta')
    with pytest.raises(ValueError, match='payload width'):
        model.forward_pipeline(
            None,
            positions,
            torch.empty(1, 17, 32, device='meta'),
            stage,
            attention_meta=SimpleNamespace(is_decode_values=[False]),
        )
    assert not body.layers[0].self_attn.o_proj.inputs


def test_mismatched_output_tp_rejected():
    group = Group()
    projection = Projection(group)
    projection.gather_slice_data = True
    with pytest.raises(ValueError, match='match Attention TP'):
        kimi_family._kimi_partial_output(projection, group)
    assert projection.reduce_output


class Routed(nn.Module):
    def __init__(self):
        super().__init__()
        self.shared_experts = nn.Identity()
        self.routed_shapes = []
        self.shared_shapes = []

    def forward(self, x, ids, weights, skip_shared_experts=False):
        assert skip_shared_experts
        self.routed_shapes.append(x.shape)
        return x

    def _run_shared_experts(self, x):
        self.shared_shapes.append(x.shape)
        return x


class Moe(nn.Module):
    def __init__(self):
        super().__init__()
        self.fused_moe = Routed()
        self.route_shapes = []

    def route(self, x, input_ids=None):
        self.route_shapes.append(x.shape)
        return x.new_empty(x.shape[0], 2, dtype=torch.int64), x.new_empty(x.shape[0], 2)


@pytest.mark.parametrize('shared_tp', [True, False])
def test_moe_does_not_slice_again_and_shared_tp_gathers(shared_tp):
    module = object.__new__(ParallelMoELayer)
    nn.Module.__init__(module)
    module._inner = Moe()
    module.sequence_parallel_input = True
    module.num_external_shared_experts = 0
    module.global_tp_group = Group()
    module.shared_expert_tp_group = module.global_tp_group
    module.shared_expert_tp_enabled = shared_tp
    x = torch.empty(1, 12, 32, device='meta')
    out = module(x)
    assert out.shape == x.shape
    assert module._inner.route_shapes == [torch.Size([12, 32])]
    assert module._inner.fused_moe.routed_shapes == [torch.Size([12, 32])]
    assert module._inner.fused_moe.shared_shapes == [torch.Size([48 if shared_tp else 12, 32])]
    assert [name for name, _ in module.global_tp_group.calls] == (['gather', 'scatter'] if shared_tp else [])


def test_fused_residuals_include_entry_and_defer_mlp_add():
    from torch.utils._python_dispatch import TorchDispatchMode

    body = Body(Group())
    body.output_attn_res_norm = Norm()
    body.output_attn_res_proj = nn.Linear(32, 1, bias=False, device='meta')
    model = KimiSPTextModel(body, Group())
    residual_args = []
    adds = []

    class Record(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == torch.ops.tensor_cast.attn_res_fused.default:
                residual_args.append(args)
            if func == torch.ops.aten.add.Tensor:
                adds.append(args)
            return func(*args, **(kwargs or {}))

    with Record():
        model(inputs_embeds=torch.empty(1, 16, 32, device='meta'))
    assert len(residual_args) == 2 * len(body.layers) + 1
    assert residual_args[0][2].shape == (4, 0, 32)
    assert residual_args[0][1] is None
    assert residual_args[2][1] is not None  # previous MLP add enters next Attention
    assert residual_args[-1][1] is not None  # last MLP enters final residual
    assert not adds


def test_metadata_reuse_is_scoped_to_one_forward(monkeypatch):
    body = Body(Group())
    caches = []
    producers = []

    def attention_forward(self, hidden_states, **kwargs):
        cache = kwargs['_kimi_qli_metadata_cache']
        caches.append(cache)
        if 'same-group' not in cache:
            cache['same-group'] = torch.ops.tensor_cast.quant_lightning_indexer_metadata(
                torch.empty(2, dtype=torch.int32, device='meta'),
                torch.empty(1, dtype=torch.int32, device='meta'),
                32,
                128,
                2048,
                4,
                0,
            )
            producers.append(cache['same-group'])
        return self.o_proj(hidden_states)

    monkeypatch.setattr(Attention, 'forward', attention_forward)
    model = KimiSPTextModel(body, Group())
    for _ in range(2):
        model(inputs_embeds=torch.empty(1, 16, 32, device='meta'))
    assert len(producers) == 2
    assert all(cache is caches[0] for cache in caches[:4])
    assert all(cache is caches[4] for cache in caches[4:])
    assert caches[0] is not caches[4]
