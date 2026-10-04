from pathlib import Path


def test_validation_canonical_metric_is_official_question_micro_alias():
    """Prevent the headline metric from drifting back to conversation macro."""
    source = Path("quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert '"val/question_micro_f1": question_micro_f1' in source
    assert '"val/canonical_f1": question_micro_f1' in source
    assert '"val/conversation_macro_f1": float(np.mean(list(per_conv.values())))' in source


def test_validation_evidence_ladder_is_diagnostic_and_writer_search_is_default():
    config = Path("quarl/config/rl_config.yaml").read_text()
    source = Path("quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert "validation_evidence_mode: writer_search" in config
    assert '"gold_direct",' in source
    assert '"gold_session_direct",' in source
    assert '"writer_oracle",' in source
    assert '"gold_memory_search",' in source
    assert '"full_raw_search",' in source
    assert "direct_evidence_jsons=direct_evidence_jsons" in source


def test_validation_distinguishes_emitted_from_final_retained_coverage():
    source = Path("quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert '"val/writer_rebuild_source_span_coverage"' in source
    assert '"val/writer_rebuild_emitted_source_span_coverage_session_macro"' in source
    assert '"val/writer_memory_retained_source_span_coverage"' in source
    assert '"val/writer_memory_retained_source_span_coverage_macro"' in source


def test_prefix_refresh_persists_accepted_memory_without_retention_probe_metrics():
    source = Path("quarl/trainer/ppo/memsp_ray_trainer.py").read_text()
    assert 'f"step_{self.global_steps:04d}_memory.json"' in source
    assert '"candidate_question_provenance_pass_rate"' not in source
    assert '"incumbent_question_provenance_pass_rate"' not in source
    assert '"memsp/prefix_refresh_question_provenance_regressions"' not in source
    assert '"memsp/prefix_accepted_cache_coverage"' in source
