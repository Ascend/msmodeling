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

"""Minimum sampling gates work with scalar and structured candidate values."""

import contextlib
import json
import pathlib
from math import isfinite
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from loguru import logger

from optix.config.config import AgentOptimizerConfig, OptimizerConfigField, PerformanceIndex
from optix.optimizer.agentic.candidates import SearchResult
from optix.optimizer.agentic.coverage import search_space_coverage
from optix.optimizer.agentic.orchestrator import AgentOptimizer


@pytest.mark.parametrize('min_rounds,min_trials,expected', [(2, 3, True), (3, 3, False), (2, 4, False)])
def test_round_and_trial_minima_with_structured_params(tmp_path, min_rounds, min_trials, expected):
    for round_id, params in [
        (1, [{'cudagraph_capture_sizes': [1, 4]}, {'structured_param': {'enabled': True}}]),
        (2, [{'tp': 8}]),
    ]:
        trials = [
            {'params': value, 'metadata': {'round_id': round_id}, 'error': None, 'fitness': 1.0} for value in params
        ]
        (tmp_path / f'results.round-{round_id}.json').write_text(json.dumps({'trials': trials}), encoding='utf-8')

    coverage = search_space_coverage(tmp_path, min_rounds=min_rounds, min_trials=min_trials)

    assert coverage['rounds_done'] == 2
    assert coverage['trials_done'] == 3
    assert coverage['ok'] is expected
    assert bool(coverage['reasons']) is not expected


def test_empty_run_does_not_satisfy_minimum_coverage(tmp_path):
    coverage = search_space_coverage(tmp_path, min_rounds=1, min_trials=1)
    assert coverage['ok'] is False
    assert coverage['rounds_done'] == coverage['trials_done'] == 0
    assert len(coverage['reasons']) == 2


@pytest.mark.parametrize(
    'failed_trial',
    [
        {'params': {'tp': 8}, 'error': 'oom', 'fitness': 1.0},
        {'params': {'tp': 8}, 'error': None, 'fitness': float('inf')},
        {'params': {'tp': 8}, 'error': None},
    ],
)
def test_failed_trials_do_not_count_towards_coverage(tmp_path, failed_trial):
    """失败 trial（error 非空 / fitness 非有限）与 orchestrator 完成轮口径一致，不计入覆盖。"""
    good = {'params': {'tp': 4}, 'error': None, 'fitness': 1.0}
    failed = {**failed_trial, 'metadata': {'round_id': 2}}
    (tmp_path / 'results.round-1.json').write_text(json.dumps({'trials': [good]}), encoding='utf-8')
    (tmp_path / 'results.round-2.json').write_text(json.dumps({'trials': [failed]}), encoding='utf-8')

    coverage = search_space_coverage(tmp_path, min_rounds=2, min_trials=2)

    assert coverage['rounds_done'] == 1
    assert coverage['trials_done'] == 1
    assert coverage['ok'] is False


@pytest.mark.parametrize('context', [{}, {'search_space': None}, {'search_space': ['not', 'a', 'dict']}])
def test_search_space_context_missing_or_malformed_raises(tmp_path, context):
    (tmp_path / 'context.json').write_text(json.dumps(context), encoding='utf-8')
    optimizer = AgentOptimizer(pso=Mock(), agent_config=Mock(), run_dir=tmp_path)
    with pytest.raises(ValueError, match='skill workflow'):
        optimizer._load_search_space_context()


def test_missing_search_space_context_file_raises(tmp_path):
    optimizer = AgentOptimizer(pso=Mock(), agent_config=Mock(), run_dir=tmp_path)
    with pytest.raises(ValueError, match='skill workflow'):
        optimizer._load_search_space_context()


def test_search_space_context_loads_when_well_formed(tmp_path):
    (tmp_path / 'context.json').write_text(
        json.dumps({'search_space': {'parameters': [], 'constants': []}}), encoding='utf-8'
    )
    context = AgentOptimizer(pso=Mock(), agent_config=Mock(), run_dir=tmp_path)._load_search_space_context()
    assert context['search_space'] == {'parameters': [], 'constants': []}


def test_orchestrator_applies_coverage_gate_to_array_candidates(tmp_path):
    config = tmp_path / 'config.toml'
    config.write_text('[vllm.command]\nothers=""\n', encoding='utf-8')
    context = {
        'engine': 'vllm',
        'source': {'config_toml': str(config)},
        'constraints': {'world_size': 1, 'expressions': ['$TP==$WORLD_SIZE']},
        'search_space': {
            'parameters': [
                {'name': 'tp', 'dtype': 'int', 'min': 1, 'max': 1, 'default': 1, 'config_position': 'run'},
                {
                    'name': 'cudagraph_capture_sizes',
                    'dtype': 'enum',
                    'min': 0,
                    'max': 1,
                    'choices': [[1, 4]],
                    'default': [1, 4],
                    'config_position': 'run',
                },
            ],
            'constants': [],
        },
    }
    fields = [OptimizerConfigField(name='tp', dtype='int', value=1, min=1, max=1, config_position='run')]
    for round_id in range(1, 5):
        candidate = {
            'candidate_id': f'r{round_id}-a',
            'params': {
                'cudagraph_capture_sizes': [1, 4],
            },
        }
        (tmp_path / f'candidates.round-{round_id}.json').write_text(
            json.dumps({'round': round_id, 'candidates': [candidate]}), encoding='utf-8'
        )
    scheduler = Mock(error_info='', last_outcome=None)
    scheduler.disable_early_exit.return_value = contextlib.nullcontext()
    scheduler.run.return_value = PerformanceIndex(
        generate_speed=100, time_to_first_token=0.5, time_per_output_token=0.02, success_rate=1
    )
    evaluator = SimpleNamespace(scheduler=scheduler, minimum_algorithm=lambda perf: 1.0, ttft_slo=1, tpot_slo=0.1)
    agent_config = AgentOptimizerConfig(max_rounds=4, convergence_rounds=2, min_rounds=3, min_trials=3)

    AgentOptimizer(pso=evaluator, agent_config=agent_config, run_dir=tmp_path)._run_rounds(
        set(), float('inf'), fields, context
    )

    assert scheduler.run.call_count == 3
    assert not (tmp_path / 'results.round-4.json').exists()
    result = json.loads((tmp_path / 'results.round-3.json').read_text(encoding='utf-8'))
    assert result['trials'][0]['params']['cudagraph_capture_sizes'] == [1, 4]


def _pd_single_round_setup(tmp_path, monkeypatch, best_fitness):
    """PD 单轮环境：候选就绪，strategy 用 stub 隔离——被测对象是 orchestrator 的最终状态判定。"""
    config = tmp_path / 'config.toml'
    config.write_text('[vllm.command]\nothers=""\n', encoding='utf-8')
    context = {
        'engine': 'vllm',
        'source': {'config_toml': str(config)},
        'constraints': {'world_size': 1, 'expressions': ['$TP==$WORLD_SIZE']},
        'search_space': {
            'parameters': [{'name': 'tp', 'dtype': 'int', 'min': 1, 'max': 1, 'default': 1, 'config_position': 'run'}],
            'constants': [],
        },
    }
    fields = [OptimizerConfigField(name='tp', dtype='int', value=1, min=1, max=1, config_position='run')]
    (tmp_path / 'candidates.round-1.json').write_text(
        json.dumps({'round': 1, 'candidates': [{'candidate_id': 'r1-a', 'params': {}}]}), encoding='utf-8'
    )
    scheduler = Mock(error_info='', last_outcome=None)
    scheduler.engine = 'vllm_pd'
    evaluator = SimpleNamespace(scheduler=scheduler, minimum_algorithm=lambda perf: 1.0, ttft_slo=1, tpot_slo=0.1)
    agent_config = AgentOptimizerConfig(max_rounds=6, convergence_rounds=6, min_rounds=4, min_trials=4)

    class _StubStrategy:
        """复刻真实 strategy 的对外行为：写 results.round-N.json 并返回轮最优。"""

        def __init__(self, **kwargs):
            self._kwargs = kwargs

        def run(self, scheduler, fixed_target, ctx):
            round_index = self._kwargs['round_index']
            (tmp_path / f'results.round-{round_index}.json').write_text(
                json.dumps(
                    {
                        'trials': [
                            {
                                'candidate_id': 'r1-a',
                                'params': {},
                                'metadata': {'round_id': round_index},
                                'error': None,
                                'fitness': best_fitness,
                            }
                        ]
                    }
                ),
                encoding='utf-8',
            )
            return SearchResult(best_params={}, best_fitness=best_fitness)

    monkeypatch.setattr('optix.optimizer.agentic.orchestrator.AgentCandidateStrategy', _StubStrategy)
    return evaluator, agent_config, fields, context


def test_pd_single_round_success_reports_final_status(tmp_path, monkeypatch):
    """PD 单轮成功后，最终状态必须反映本轮结果，不得误报 no successful trials（ISSUE-012）。"""
    evaluator, agent_config, fields, context = _pd_single_round_setup(tmp_path, monkeypatch, best_fitness=1.0)
    records = []
    handler_id = logger.add(lambda message: records.append(message.record['message']), level='INFO')
    try:
        AgentOptimizer(pso=evaluator, agent_config=agent_config, run_dir=tmp_path)._run_rounds(
            set(), float('inf'), fields, context
        )
    finally:
        logger.remove(handler_id)

    joined = '\n'.join(records)
    assert 'Agent optimization complete' in joined
    assert 'no successful trials' not in joined
    assert 'best_fitness=1.0' in joined
    results = json.loads((tmp_path / 'results.round-1.json').read_text(encoding='utf-8'))
    assert results['trials'][0]['fitness'] == 1.0


def test_run_aborts_before_baseline_when_search_space_missing(tmp_path):
    """ISSUE-031: standalone runs must fail fast before paying for a baseline deployment."""
    pso = SimpleNamespace(
        default_res=None,
        default_fitness=float('inf'),
        scheduler=SimpleNamespace(engine='vllm', simulate_run_info=[]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    with pytest.raises(ValueError, match='Search-space context not found'):
        optimizer._run()

    assert not (tmp_path / 'baseline.json').exists()


def test_run_aborts_before_baseline_when_search_space_section_missing(tmp_path):
    """ISSUE-031: a context.json without search_space must abort before baseline too."""
    (tmp_path / 'context.json').write_text(json.dumps({'model': 'qwen'}), encoding='utf-8')
    pso = SimpleNamespace(
        default_res=None,
        default_fitness=float('inf'),
        scheduler=SimpleNamespace(engine='vllm', simulate_run_info=[]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    with pytest.raises(ValueError, match="has no 'search_space' section"):
        optimizer._run()

    assert not (tmp_path / 'baseline.json').exists()


def test_pd_single_round_failure_still_reports_no_trials(tmp_path, monkeypatch):
    """PD 单轮全失败时，必须保留 no successful trials 的正确失败语义（ISSUE-012）。"""
    evaluator, agent_config, fields, context = _pd_single_round_setup(tmp_path, monkeypatch, best_fitness=float('inf'))
    records = []
    handler_id = logger.add(lambda message: records.append(message.record['message']), level='INFO')
    try:
        AgentOptimizer(pso=evaluator, agent_config=agent_config, run_dir=tmp_path)._run_rounds(
            set(), float('inf'), fields, context
        )
    finally:
        logger.remove(handler_id)

    joined = '\n'.join(records)
    assert 'no successful trials' in joined
    assert 'Agent optimization complete' not in joined


def test_baseline_mirrored_to_results_round0(tmp_path):
    """ISSUE-024: baseline must be readable by tools that only scan results.round-*.json."""
    perf = PerformanceIndex(
        generate_speed=100,
        time_to_first_token=0.5,
        time_per_output_token=0.02,
        success_rate=1,
        throughput=200,
    )
    pso = SimpleNamespace(
        default_res=perf,
        default_fitness=1.0,
        scheduler=SimpleNamespace(simulate_run_info=[SimpleNamespace(name='tp', value=8)]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    optimizer._write_baseline_results_round0()

    path = tmp_path / 'results.round-0.json'
    assert path.exists()
    payload = json.loads(path.read_text(encoding='utf-8'))
    assert payload['round'] == 0
    trial = payload['trials'][0]
    assert trial['candidate_id'] == 'baseline'
    assert trial['fitness'] == 1.0
    assert trial['params'] == {'tp': 8}
    assert trial['metadata']['round_id'] == 0
    assert trial['metadata']['source'] == 'engine-baseline'
    assert trial['performance']['generate_speed'] == 100

    before = path.read_text(encoding='utf-8')
    optimizer._write_baseline_results_round0()
    assert path.read_text(encoding='utf-8') == before


def test_baseline_mirrored_from_checkpoint_round0(tmp_path):
    """ISSUE-024: checkpoint-resumed runs must also expose the baseline in results.round-0.json."""
    perf_payload = {
        "generate_speed": 100,
        "time_to_first_token": 0.5,
        "time_per_output_token": 0.02,
        "success_rate": 1,
        "throughput": 200,
    }
    (tmp_path / 'baseline.json').write_text(json.dumps({"fitness": 1.0, "performance": perf_payload}), encoding='utf-8')
    pso = SimpleNamespace(
        default_res=None,
        default_fitness=float('inf'),
        scheduler=SimpleNamespace(simulate_run_info=[SimpleNamespace(name='tp', value=8)]),
        prepare_plugin=lambda: None,
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    optimizer._ensure_baseline()

    assert getattr(pso, '_baseline_from_checkpoint') is True
    path = tmp_path / 'results.round-0.json'
    assert path.exists()
    payload = json.loads(path.read_text(encoding='utf-8'))
    trial = payload['trials'][0]
    assert trial['candidate_id'] == 'baseline'
    assert trial['fitness'] == 1.0
    # 镜像统一发生在插件准备之后（prepare_plugin 装配 simulate_run_info），
    # params 不再是 checkpoint 恢复路径下的空字典。
    assert trial['params'] == {'tp': 8}


def test_baseline_mirror_pd_checkpoint_params_fallback(tmp_path):
    """PD checkpoint 恢复时插件字段缺失，params 必须回退 baseline.json 的 pd_parameters。"""
    perf_payload = {
        'generate_speed': 100,
        'time_to_first_token': 0.5,
        'time_per_output_token': 0.02,
        'success_rate': 1,
        'throughput': 200,
    }
    (tmp_path / 'baseline.json').write_text(
        json.dumps(
            {
                'fitness': 1.0,
                'performance': perf_payload,
                'pd_launch_plan': {'layout': {}},
                'pd_parameters': {'tp': 4, 'dp': 2},
            }
        ),
        encoding='utf-8',
    )
    scheduler = SimpleNamespace(
        engine='vllm_pd',
        simulate_run_info=[],
        pd_trial_purpose='resume',
        pd_agent_context={'roles': {}},
    )
    pso = SimpleNamespace(
        default_res=None,
        default_fitness=float('inf'),
        scheduler=scheduler,
        prepare_plugin=lambda: None,
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    optimizer._ensure_baseline()

    trial = json.loads((tmp_path / 'results.round-0.json').read_text(encoding='utf-8'))['trials'][0]
    assert trial['params'] == {'tp': 4, 'dp': 2}


def test_baseline_mirror_non_pd_checkpoint_params_fallback(tmp_path):
    """非 PD checkpoint 恢复时，镜像同样必须回读通用参数快照。"""
    perf_payload = {
        'generate_speed': 100,
        'time_to_first_token': 0.5,
        'time_per_output_token': 0.02,
        'success_rate': 1,
        'throughput': 200,
    }
    (tmp_path / 'baseline.json').write_text(
        json.dumps({'fitness': 1.0, 'performance': perf_payload, 'parameters': {'tp': 8}}),
        encoding='utf-8',
    )
    pso = SimpleNamespace(
        default_res=PerformanceIndex(**perf_payload),
        default_fitness=1.0,
        scheduler=SimpleNamespace(engine='vllm', simulate_run_info=[]),
        prepare_plugin=lambda: None,
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    optimizer._ensure_baseline()

    payload = json.loads((tmp_path / 'baseline.json').read_text(encoding='utf-8'))
    assert payload['parameters'] == {'tp': 8}
    trial = json.loads((tmp_path / 'results.round-0.json').read_text(encoding='utf-8'))['trials'][0]
    assert trial['params'] == {'tp': 8}


def test_baseline_mirror_rewrites_existing_empty_params(tmp_path):
    """旧版本留下的空 params 镜像必须补写，不能因文件存在而永久跳过。"""
    perf_payload = {
        'generate_speed': 100,
        'time_to_first_token': 0.5,
        'time_per_output_token': 0.02,
        'success_rate': 1,
        'throughput': 200,
    }
    (tmp_path / 'baseline.json').write_text(
        json.dumps({'fitness': 1.0, 'performance': perf_payload, 'pd_parameters': {'tp': 4}}),
        encoding='utf-8',
    )
    results_path = tmp_path / 'results.round-0.json'
    results_path.write_text(
        json.dumps(
            {
                'round': 0,
                'trials': [
                    {
                        'candidate_id': 'baseline',
                        'params': {},
                        'fitness': 1.0,
                        'metadata': {'source': 'engine-baseline'},
                    }
                ],
            }
        ),
        encoding='utf-8',
    )
    pso = SimpleNamespace(
        default_res=PerformanceIndex(**perf_payload),
        default_fitness=1.0,
        scheduler=SimpleNamespace(engine='vllm_pd', simulate_run_info=[]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    optimizer._write_baseline_results_round0()

    trial = json.loads(results_path.read_text(encoding='utf-8'))['trials'][0]
    assert trial['params'] == {'tp': 4}


def test_baseline_mirror_skips_without_default_res(tmp_path):
    """ISSUE-024: nothing to mirror when the engine produced no baseline result."""
    pso = SimpleNamespace(
        default_res=None,
        default_fitness=float('inf'),
        scheduler=SimpleNamespace(simulate_run_info=[]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)

    optimizer._write_baseline_results_round0()

    assert not (tmp_path / 'results.round-0.json').exists()


def test_baseline_mirror_failure_logs_warning(tmp_path, monkeypatch):
    """ISSUE-024: mirroring failures must be reported without aborting the run."""
    perf = PerformanceIndex(
        generate_speed=100,
        time_to_first_token=0.5,
        time_per_output_token=0.02,
        success_rate=1,
        throughput=200,
    )
    pso = SimpleNamespace(
        default_res=perf,
        default_fitness=1.0,
        scheduler=SimpleNamespace(simulate_run_info=[SimpleNamespace(name='tp', value=8)]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)
    records = []
    handler_id = logger.add(lambda message: records.append(message.record['message']), level='WARNING')
    broken_write_text = Mock(side_effect=OSError('disk full'))
    monkeypatch.setattr(pathlib.Path, 'write_text', broken_write_text)
    try:
        optimizer._write_baseline_results_round0()
    finally:
        logger.remove(handler_id)

    broken_write_text.assert_called_once()
    assert not (tmp_path / 'results.round-0.json').exists()
    assert any('Failed to mirror baseline' in message for message in records)


def test_coverage_excludes_mirrored_baseline_from_convergence(tmp_path):
    """基线镜像只服务统计工具：不得计入收敛门槛（否则 4 轮门槛 3 轮就提前停止）。"""
    baseline_trial = {
        'candidate_id': 'baseline',
        'params': {'tp': 8},
        'fitness': 1.0,
        'error': None,
        'metadata': {'round_id': 0, 'trial_type': 'optimization', 'source': 'engine-baseline'},
    }
    (tmp_path / 'results.round-0.json').write_text(json.dumps({'round': 0, 'trials': [baseline_trial]}))
    for round_id in range(1, 4):
        (tmp_path / f'results.round-{round_id}.json').write_text(
            json.dumps(
                {
                    'round': round_id,
                    'trials': [
                        {
                            'candidate_id': f'r{round_id}-a',
                            'params': {'tp': 8},
                            'fitness': 1.2,
                            'error': None,
                            'metadata': {'round_id': round_id},
                        }
                    ],
                }
            )
        )

    coverage = search_space_coverage(tmp_path, min_rounds=4, min_trials=4)

    assert coverage['rounds_done'] == 3
    assert coverage['trials_done'] == 3
    assert coverage['ok'] is False

    (tmp_path / 'results.round-4.json').write_text(
        json.dumps(
            {
                'round': 4,
                'trials': [
                    {
                        'candidate_id': 'r4-a',
                        'params': {'tp': 8},
                        'fitness': 1.2,
                        'error': None,
                        'metadata': {'round_id': 4},
                    }
                ],
            }
        )
    )

    coverage = search_space_coverage(tmp_path, min_rounds=4, min_trials=4)

    assert coverage['ok'] is True


def test_baseline_mirror_atomic_failure_cleans_up_and_recovers(tmp_path, monkeypatch):
    """半写失败不得留下损坏的 results.round-0.json：失败清理临时文件，恢复后可重新补写。"""
    perf = PerformanceIndex(
        generate_speed=100,
        time_to_first_token=0.5,
        time_per_output_token=0.02,
        success_rate=1,
        throughput=200,
    )
    pso = SimpleNamespace(
        default_res=perf,
        default_fitness=1.0,
        scheduler=SimpleNamespace(simulate_run_info=[SimpleNamespace(name='tp', value=8)]),
    )
    optimizer = AgentOptimizer(pso=pso, agent_config=AgentOptimizerConfig(), run_dir=tmp_path)
    records = []
    handler_id = logger.add(lambda message: records.append(message.record['message']), level='WARNING')
    broken_replace = Mock(side_effect=OSError('disk full'))
    try:
        with monkeypatch.context() as m:
            m.setattr('optix.optimizer.agentic.orchestrator.os.replace', broken_replace)
            optimizer._write_baseline_results_round0()
    finally:
        logger.remove(handler_id)

    broken_replace.assert_called_once()
    assert not (tmp_path / 'results.round-0.json').exists()
    assert not (tmp_path / 'results.round-0.json.tmp').exists()
    assert any('Failed to mirror baseline' in message for message in records)

    optimizer._write_baseline_results_round0()

    mirrored = json.loads((tmp_path / 'results.round-0.json').read_text(encoding='utf-8'))
    assert mirrored['trials'][0]['candidate_id'] == 'baseline'


def _agent_search_fixture(tmp_path):
    config = tmp_path / 'config.toml'
    config.write_text('[vllm.command]\nothers=""\n', encoding='utf-8')
    return {
        'engine': 'vllm',
        'source': {'config_toml': str(config)},
        'constraints': {'world_size': 1, 'expressions': ['$TP==$WORLD_SIZE']},
        'search_space': {
            'parameters': [
                {'name': 'tp', 'dtype': 'int', 'min': 1, 'max': 1, 'default': 1, 'config_position': 'run'},
            ],
            'constants': [],
        },
    }, [OptimizerConfigField(name='tp', dtype='int', value=1, min=1, max=1, config_position='run')]


def _run_agent_search(tmp_path, context, fields, agent_config, provided_rounds):
    scheduler = Mock(error_info='', last_outcome=None)
    scheduler.disable_early_exit.return_value = contextlib.nullcontext()
    scheduler.run.return_value = PerformanceIndex(
        generate_speed=100, time_to_first_token=0.5, time_per_output_token=0.02, success_rate=1
    )
    evaluator = SimpleNamespace(scheduler=scheduler, minimum_algorithm=lambda perf: 1.0, ttft_slo=1, tpot_slo=0.1)
    for round_id in provided_rounds:
        candidate = {'candidate_id': f'r{round_id}-a', 'params': {'tp': 1}}
        (tmp_path / f'candidates.round-{round_id}.json').write_text(
            json.dumps({'round': round_id, 'candidates': [candidate]}), encoding='utf-8'
        )
    status = AgentOptimizer(pso=evaluator, agent_config=agent_config, run_dir=tmp_path)._run_rounds(
        set(), float('inf'), fields, context
    )
    return status, scheduler


def test_run_propagates_round_status(tmp_path, monkeypatch):
    """run() 必须保留 stop status，供 CLI 转换为非零退出码。"""
    optimizer = AgentOptimizer(pso=Mock(), agent_config=AgentOptimizerConfig(), run_dir=tmp_path)
    monkeypatch.setattr(optimizer, '_run', lambda: 'incomplete')

    assert optimizer.run() == 'incomplete'


def test_run_invokes_rounds_exactly_once(tmp_path, monkeypatch):
    # rebase 冲突曾同时保留 master 的调用和状态透传调用，导致整轮寻优重复执行。
    optimizer = AgentOptimizer(pso=Mock(), agent_config=AgentOptimizerConfig(), run_dir=tmp_path)
    monkeypatch.setattr(optimizer, '_scan_completed_rounds', lambda: (set(), float('inf')))
    monkeypatch.setattr(optimizer, '_load_multihost_context', lambda: None)
    monkeypatch.setattr(optimizer, '_load_search_space_context', lambda: {})
    monkeypatch.setattr(optimizer, '_ensure_baseline', lambda: None)
    monkeypatch.setattr(optimizer, '_pin_concurrency', lambda: [])
    run_rounds = Mock(return_value='completed')
    monkeypatch.setattr(optimizer, '_run_rounds', run_rounds)

    assert optimizer._run() == 'completed'
    assert run_rounds.call_count == 1


def test_missing_next_candidate_below_min_rounds_reports_incomplete(tmp_path):
    """ISSUE-004: stopping before min_rounds must be INCOMPLETE, never complete."""
    context, fields = _agent_search_fixture(tmp_path)
    agent_config = AgentOptimizerConfig(max_rounds=6, convergence_rounds=6, min_rounds=4, min_trials=3)

    status, scheduler = _run_agent_search(tmp_path, context, fields, agent_config, provided_rounds=[1, 2])

    assert status == 'incomplete'
    assert scheduler.run.call_count == 2


def test_missing_next_candidate_after_coverage_reports_stopped(tmp_path):
    """ISSUE-004: stopping after coverage is met must be stopped_no_next_candidate."""
    context, fields = _agent_search_fixture(tmp_path)
    agent_config = AgentOptimizerConfig(max_rounds=6, convergence_rounds=6, min_rounds=3, min_trials=3)

    status, scheduler = _run_agent_search(tmp_path, context, fields, agent_config, provided_rounds=[1, 2, 3, 4])

    assert status == 'stopped_no_next_candidate'
    assert scheduler.run.call_count == 4


def test_missing_next_candidate_with_trials_shortfall_reports_incomplete(tmp_path):
    """ISSUE-004: rounds_done ≥ min_rounds 但 trial 不足仍是 INCOMPLETE，不是 stopped。"""
    context, fields = _agent_search_fixture(tmp_path)
    agent_config = AgentOptimizerConfig(max_rounds=6, convergence_rounds=6, min_rounds=2, min_trials=4)

    status, scheduler = _run_agent_search(tmp_path, context, fields, agent_config, provided_rounds=[1, 2])

    assert status == 'incomplete'
    assert scheduler.run.call_count == 2


def test_agent_round_budget_exhausted_with_coverage_unmet_reports_incomplete(tmp_path):
    """ISSUE-004: agent 模式自然跑满轮次但 coverage 未达标同样是 INCOMPLETE，不是 complete。"""
    context, fields = _agent_search_fixture(tmp_path)
    agent_config = AgentOptimizerConfig(max_rounds=2, convergence_rounds=6, min_rounds=3, min_trials=3)

    status, scheduler = _run_agent_search(tmp_path, context, fields, agent_config, provided_rounds=[1, 2])

    assert status == 'incomplete'
    assert scheduler.run.call_count == 2


def _agent_rounds_stub_setup(tmp_path, monkeypatch, per_round_fitness):
    """agent 多轮环境：候选逐轮就绪，strategy 用 stub 逐轮返回 fitness——被测对象是轮失败的状态判定。"""
    config = tmp_path / 'config.toml'
    config.write_text('[vllm.command]\nothers=""\n', encoding='utf-8')
    context = {
        'engine': 'vllm',
        'source': {'config_toml': str(config)},
        'constraints': {'world_size': 1, 'expressions': ['$TP==$WORLD_SIZE']},
        'search_space': {
            'parameters': [{'name': 'tp', 'dtype': 'int', 'min': 1, 'max': 1, 'default': 1, 'config_position': 'run'}],
            'constants': [],
        },
    }
    fields = [OptimizerConfigField(name='tp', dtype='int', value=1, min=1, max=1, config_position='run')]
    max_rounds = len(per_round_fitness)
    for round_id in range(1, max_rounds + 1):
        (tmp_path / f'candidates.round-{round_id}.json').write_text(
            json.dumps({'round': round_id, 'candidates': [{'candidate_id': f'r{round_id}-a', 'params': {}}]}),
            encoding='utf-8',
        )
    scheduler = Mock(error_info='', last_outcome=None)
    evaluator = SimpleNamespace(scheduler=scheduler, minimum_algorithm=lambda perf: 1.0, ttft_slo=1, tpot_slo=0.1)
    agent_config = AgentOptimizerConfig(max_rounds=max_rounds, convergence_rounds=6, min_rounds=4, min_trials=4)

    class _StubStrategy:
        """复刻真实 strategy 的对外行为：每轮落盘 results（失败轮记录 error）并返回轮最优。"""

        def __init__(self, **kwargs):
            self._kwargs = kwargs

        def run(self, scheduler, fixed_target, ctx):
            round_index = self._kwargs['round_index']
            fitness = per_round_fitness[round_index - 1]
            trial = {
                'candidate_id': f'r{round_index}-a',
                'params': {},
                'metadata': {'round_id': round_index},
                'fitness': fitness,
            }
            if not isfinite(fitness):
                trial['error'] = 'benchmark failed'
            (tmp_path / f'results.round-{round_index}.json').write_text(
                json.dumps({'round': round_index, 'trials': [trial]}), encoding='utf-8'
            )
            return SearchResult(best_params={}, best_fitness=fitness)

    monkeypatch.setattr('optix.optimizer.agentic.orchestrator.AgentCandidateStrategy', _StubStrategy)
    return evaluator, agent_config, fields, context


def test_agent_round_failure_budget_exhausted_reports_failed(tmp_path, monkeypatch):
    """当前轮压测全失败时，历史成功轮不得掩盖本轮失败：跑满轮次也是 failed 而非 completed。"""
    evaluator, agent_config, fields, context = _agent_rounds_stub_setup(
        tmp_path, monkeypatch, [1.0, 1.0, 1.0, 1.0, float('inf')]
    )
    records = []
    handler_id = logger.add(lambda message: records.append(message.record['message']), level='INFO')
    try:
        status = AgentOptimizer(pso=evaluator, agent_config=agent_config, run_dir=tmp_path)._run_rounds(
            set(), float('inf'), fields, context
        )
    finally:
        logger.remove(handler_id)

    assert status == 'failed'
    joined = '\n'.join(records)
    assert 'no successful trials' in joined
    assert 'Agent optimization complete' not in joined
    results = json.loads((tmp_path / 'results.round-5.json').read_text(encoding='utf-8'))
    assert results['trials'][0]['error'] == 'benchmark failed'


def test_agent_round_failure_missing_next_candidate_reports_failed(tmp_path, monkeypatch):
    """当前轮失败后即终止，不得落入缺候选分支用历史覆盖报 stopped_no_next_candidate。"""
    evaluator, agent_config, fields, context = _agent_rounds_stub_setup(
        tmp_path, monkeypatch, [1.0, 1.0, 1.0, 1.0, float('inf')]
    )
    # 拉长轮预算且不提供第 6 轮候选：修复前会继续走缺候选分支并用历史覆盖判定。
    agent_config.max_rounds = 32
    records = []
    handler_id = logger.add(lambda message: records.append(message.record['message']), level='INFO')
    try:
        status = AgentOptimizer(pso=evaluator, agent_config=agent_config, run_dir=tmp_path)._run_rounds(
            set(), float('inf'), fields, context
        )
    finally:
        logger.remove(handler_id)

    assert status == 'failed'
    assert 'Agent optimization complete' not in '\n'.join(records)
    assert not (tmp_path / 'results.round-6.json').exists()


def test_agent_stop_exit_code_mapping():
    """CLI 退出码契约：incomplete=3（逐轮工作流可继续）、failed=1、正常停止=0。"""
    from optix.optimizer.optimizer import _agent_stop_exit_code

    assert _agent_stop_exit_code('incomplete') == 3
    assert _agent_stop_exit_code('failed') == 1
    assert _agent_stop_exit_code('completed') == 0
    assert _agent_stop_exit_code('converged') == 0
    assert _agent_stop_exit_code('stopped_no_next_candidate') == 0
