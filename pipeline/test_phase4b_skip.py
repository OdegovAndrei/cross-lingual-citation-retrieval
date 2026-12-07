"""Smoke test: Phase 4b skips cleanly when math_translated status is absent/incomplete."""
import json, os, sys, tempfile, types, logging
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

# ---- Minimal stubs so import works without torch/faiss ----
for mod in ['torch', 'src.modules.rankers', 'src.modules.hybrid_ranker',
            'src.evaluating.metrics', 'src.evaluating.direct_plm_evaluating',
            'src.training.run_training', 'src.bm25', 'src.bm25_ru_stemmer',
            'src.utils.helper']:
    sys.modules[mod] = types.ModuleType(mod)
sys.modules['torch'].cuda = types.SimpleNamespace(empty_cache=lambda: None)
sys.modules['src.utils.helper'].ensure_dir_exists = lambda p: None
sys.modules['src.modules.rankers'].PLMRanker = object
sys.modules['src.modules.rankers'].BM25Ranker_whoosh = object

# Patch constants before import
import src.utils.constants as _c  # noqa: must exist
import importlib

import pipeline.run_math_pipeline as pipe

warnings = []
_orig_warning = pipe.logger.warning
pipe.logger.warning = lambda msg: warnings.append(msg)


def _make_status():
    return {'dataset': 'math', 'experiments': {}, 'best': {'loss_study': {'exp': 'x'}},
            'start_time': '', 'end_time': None, '_total': 36, 'summary': ''}


def test_skip_when_no_status_file(tmp_path):
    """Phase 4b skips when math_translated status file does not exist."""
    pipe.STATUS_DIR = str(tmp_path)
    warnings.clear()
    status = _make_status()
    pipe.run_phase4b_cross_hybrid(status, 'math')
    assert any('math_translated status not found' in w for w in warnings), warnings
    assert not status['experiments'], 'No experiments should be added'


def test_skip_when_best_bm25_missing(tmp_path):
    """Phase 4b skips when math_translated best.bm25 key is absent."""
    pipe.STATUS_DIR = str(tmp_path)
    mt_status = {'best': {}}  # no bm25 key
    mt_path = tmp_path / 'status_math_pipeline_math_translated.json'
    mt_path.write_text(json.dumps(mt_status))
    warnings.clear()
    status = _make_status()
    pipe.run_phase4b_cross_hybrid(status, 'math')
    assert any('best.bm25 not set' in w for w in warnings), warnings
    assert not status['experiments']


if __name__ == '__main__':
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        from pathlib import Path
        test_skip_when_no_status_file(Path(d))
        print('PASS: test_skip_when_no_status_file')
    with tempfile.TemporaryDirectory() as d:
        test_skip_when_best_bm25_missing(Path(d))
        print('PASS: test_skip_when_best_bm25_missing')
    print('All smoke tests passed.')
