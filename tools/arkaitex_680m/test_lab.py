import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import bench
import prepare_fork


class PatchTests(unittest.TestCase):
    def test_strata_git_blob_known_value(self):
        self.assertEqual(prepare_fork.git_blob(b'hello\n'), 'ce013625030ba8dba906f756967f9e9ca394464a')

    def test_pin_check_rejects_changed_upstream(self):
        originals = {name: b'unsafe edited file' for name in prepare_fork.UPSTREAM_BLOBS}
        with self.assertRaisesRegex(ValueError, 'Refusing changed upstream file'):
            prepare_fork.build_changes(originals)

    def test_gfx1035_option_is_explicit_only(self):
        self.assertIn('OFF', prepare_fork.OPT_IN)
        self.assertIn('NOT STRATA_EXPERIMENTAL_GFX1035', prepare_fork.TARGET_GUARD)
        self.assertIn('gfx1035', prepare_fork.PREFILL_GUARD)
        self.assertIn('integrated', prepare_fork.PREFILL_GUARD)


class SSETests(unittest.TestCase):
    def test_stream_measures_first_content_and_keeps_engine_usage(self):
        clock = iter([20., 21.])
        sse = [
            b': keepalive\n',
            b'data: {"choices":[{"delta":{}}]}\n',
            b'data: {"choices":[{"delta":{"reasoning_content":"think"}}]}\n',
            b'data: {"choices":[{"delta":{"content":"answer"}}]}\n',
            b'data: {"usage":{"completion_tokens":12},"timings":{"predicted_per_second":14.2}}\n',
            b'data: [DONE]\n',
        ]
        r = bench.parse_sse(sse, mark=lambda: next(clock))
        self.assertEqual(r['first'], 20.)
        self.assertEqual(r['reasoning'], 'think')
        self.assertEqual(r['content'], 'answer')
        self.assertEqual(r['usage']['completion_tokens'], 12)
        self.assertEqual(r['timings']['predicted_per_second'], 14.2)

    def test_incomplete_or_injected_stream_does_not_succeed(self):
        with self.assertRaisesRegex(ValueError, 'without'):
            bench.parse_sse([b'data: {"choices":[]}\n'])
        with self.assertRaisesRegex(ValueError, 'Malformed'):
            bench.parse_sse([b'data: invalid\n', b'data: [DONE]\n'])
        with self.assertRaisesRegex(ValueError, 'streaming error'):
            bench.parse_sse([b'data: {"error": "secret"}\n', b'data: [DONE]\n'])

    def test_localhost_is_required_without_credentials(self):
        for url in ('http://127.0.0.1:8080', 'http://localhost:8080/'):
            self.assertEqual(bench.safe_endpoint(url), 'http://127.0.0.1:8080')
        for url in ('http://example.com:8080', 'https://127.0.0.1:8080',
                    'http://user:secret@127.0.0.1:8080',
                    'http://127.0.0.1:8080/?x=y', 'http://127.0.0.1:8080/path',
                    'http://[::1]:8080', 'http://127.0.0.1', 'http://127.0.0.1:nope', 'file:///tmp/server'):
            with self.subTest(url=url), self.assertRaises(ValueError):
                bench.safe_endpoint(url)


class QualityGateTests(unittest.TestCase):
    def setUp(self):
        self.rows = []
        for rid in ['decode_code', 'decode_reasoning', 'decode_long', 'tool_call', 'structured']:
            for rnd in range(1, 4):
                row = {'id': rid, 'round': rnd, 'decode_tps_engine': 10.,
                       'ttft_s': 2., 'response_sha256': 'abc'}
                if rid == 'structured':
                    row['structured_valid'] = True
                if rid == 'tool_call':
                    row['tool_valid'] = True
                self.rows.append(row)
        self.base = {'suite_sha256': bench.SUITE_HASH, 'model': 'strata',
                     'pack_sha256': 'a' * 64, 'reasoning': 'high',
                     'temperature': 0, 'runs': 3, 'rows': self.rows}

    def test_strict_improvement_passes_as_review_candidate(self):
        trial = copy.deepcopy(self.base)
        for r in trial['rows']:
            r['decode_tps_engine'] = 12.
        found = bench.compare(self.base, trial)
        self.assertTrue(found['candidate_for_review'])
        self.assertAlmostEqual(found['speedup'], 1.2)

    def test_any_output_or_json_quality_regression_blocks(self):
        trial = copy.deepcopy(self.base)
        for r in trial['rows']:
            r['decode_tps_engine'] = 30.
        trial['rows'][0]['response_sha256'] = 'different'
        self.assertFalse(bench.compare(self.base, trial)['candidate_for_review'])
        trial['rows'][0]['response_sha256'] = 'abc'
        trial['rows'][-1]['structured_valid'] = False
        self.assertFalse(bench.compare(self.base, trial)['candidate_for_review'])

    def test_invalid_tool_call_blocks_promotion(self):
        trial = copy.deepcopy(self.base)
        for r in trial['rows']:
            r['decode_tps_engine'] = 12.
        trial['rows'][9]['tool_valid'] = False
        self.assertFalse(bench.compare(self.base, trial)['candidate_for_review'])

    def test_missing_real_token_timings_blocks_promotion(self):
        trial = copy.deepcopy(self.base)
        trial['rows'][0]['decode_tps_engine'] = None
        self.assertIsNone(bench.compare(self.base, trial)['speedup'])
        self.assertFalse(bench.compare(self.base, trial)['candidate_for_review'])

    def test_ttft_regression_blocks_promotion(self):
        trial = copy.deepcopy(self.base)
        for r in trial['rows']:
            r['decode_tps_engine'] = 11.
            r['ttft_s'] = 2.5
        self.assertFalse(bench.compare(self.base, trial)['candidate_for_review'])

    def test_different_models_packs_reasoning_or_suite_block(self):
        for k, v in [('model', 'other'), ('pack_sha256', 'b' * 64),
                     ('reasoning', 'off'), ('suite_sha256', 'xx'), ('runs', 2)]:
            trial = copy.deepcopy(self.base)
            trial[k] = v
            with self.subTest(k=k), self.assertRaisesRegex(ValueError, 'Incomparable'):
                bench.compare(self.base, trial)
        trial = copy.deepcopy(self.base)
        trial['pack_sha256'] = 'unknown'
        with self.assertRaisesRegex(ValueError, 'Incomparable'):
            bench.compare(self.base, trial)


    def test_missing_required_tool_or_structured_cases_is_rejected(self):
        for missing in ('tool_call', 'structured'):
            trial = copy.deepcopy(self.base)
            trial['rows'] = [r for r in trial['rows'] if r['id'] != missing]
            with self.subTest(missing=missing), self.assertRaisesRegex(ValueError, 'Incomplete'):
                bench.compare(self.base, trial)

    def test_duplicate_case_and_wrong_suite_are_rejected(self):
        trial = copy.deepcopy(self.base)
        trial['rows'][-1] = copy.deepcopy(trial['rows'][0])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            bench.compare(self.base, trial)
        trial = copy.deepcopy(self.base)
        trial['suite_sha256'] = 'wrong'
        with self.assertRaisesRegex(ValueError, 'Incomparable'):
            bench.compare(self.base, trial)

    def test_other_fast_cases_cannot_hide_coding_slowdown(self):
        trial = copy.deepcopy(self.base)
        for row in trial['rows']:
            row['decode_tps_engine'] = 25.0
            if row['id'] == 'decode_code':
                row['decode_tps_engine'] = 8.0
        result = bench.compare(self.base, trial)
        self.assertGreater(result['speedup'], 1.05)
        self.assertFalse(result['no_case_over_10pct_slower'])
        self.assertFalse(result['candidate_for_review'])

    def test_missing_or_nonfinite_timings_cannot_be_promoted(self):
        for value in (None, float('nan'), float('inf'), 0.0):
            trial = copy.deepcopy(self.base)
            trial['rows'][0]['decode_tps_engine'] = value
            with self.subTest(value=value):
                self.assertFalse(bench.compare(self.base, trial)['candidate_for_review'])

    def test_different_row_order_aligns_same_rounds(self):
        trial = copy.deepcopy(self.base)
        trial['rows'].reverse()
        for row in trial['rows']:
            row['decode_tps_engine'] = 12.0
        self.assertTrue(bench.compare(self.base, trial)['candidate_for_review'])


if __name__ == '__main__':
    unittest.main()
