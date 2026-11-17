"""Open-domain generation is removed; official evaluation remains supported."""
import json
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError

from quarl.memsp import aggregate_proposer as ap, search_proposer as sp
from quarl.trainer.ppo import memsp_ray_trainer as T


def test_open_domain_has_no_generation_task_or_demonstrations():
    assert not hasattr(sp, 'OPEN_DOMAIN_TASK')
    assert 'open_domain' not in sp.QTYPE_TASK
    assert 'open_domain' not in sp.SESSION_ONLY_QTYPES
    assert 'open_domain' not in T.SESSION_QTYPES
    assert 'open_domain' not in T.TERMINAL_QTYPES
    assert 'open_domain' not in T.QGEN_UNIFIED_QUOTA
    assert 'open_domain' not in ap.UNIFIED_QTYPES
    assert 'open_domain' not in ap._UNIFIED_COMPOSE_DEMOS
    with pytest.raises(ValueError, match='unsupported'):
        sp.build_search_proposer_row(window_id='w', stream_id='s', index=0,
                                    qtype='open_domain', focus_text='x', focus_header='y', episode_id='e')
    for prompt in [ap.unified_draft_system, ap.unified_compose_system]:
        with pytest.raises(ValueError, match='unsupported'):
            prompt('open_domain')


@pytest.mark.parametrize('weight', [0, .1])
def test_removed_quota_fails_explicitly_even_before_unified_overrides(weight):
    with pytest.raises(ValueError, match='open_domain'):
        T.validate_terminal_generation_quota({'single_hop': 1, 'open_domain': weight})
    T.validate_terminal_generation_quota(dict(T.QGEN_UNIFIED_QUOTA))


def test_default_config_cannot_reenable_open_domain_with_struct_override():
    from pathlib import Path
    cfg = OmegaConf.load(Path(__file__).resolve().parents[1] / 'quarl/config/rl_config.yaml')
    OmegaConf.set_struct(cfg, True)
    assert 'open_domain' not in cfg.memsp.m7.stage4_quota
    with pytest.raises(ConfigKeyError, match='open_domain'):
        OmegaConf.merge(cfg, {'memsp': {'m7': {'stage4_quota': {'open_domain': .1}}}})


def test_official_open_domain_evaluation_is_preserved(tmp_path, monkeypatch):
    raw = tmp_path / 'data/raw'
    raw.mkdir(parents=True)
    (raw / 'locomo10.json').write_text(json.dumps([{'sample_id': 'conv-26', 'qa': [
        {'category': 3, 'question': 'Which category applies?', 'answer': 'A category', 'evidence': []},
    ]}]))
    monkeypatch.setenv('REPO_DIR', str(tmp_path))
    monkeypatch.setattr(T, 'apply_locomo_qa_repairs', lambda rows: rows)
    trainer = SimpleNamespace(validation_session_cutoff=None)
    result = T.MemSPRayTrainer._official_locomo_questions(
        trainer, {'locomo_conv-26'}, {'locomo_conv-26': [{}]})
    assert result['locomo_conv-26'][0]['qtype'] == 'open_domain'
    assert result['locomo_conv-26'][0]['a'] == 'A category'
