#!/usr/bin/env python3
"""Reproducible Qwen4-35B Strata decode/quality checks for A/B engine experiments.

Run against *an already running* OpenAI-compatible server on loopback. Does not
start/stop models, read credentials from a URL, or change inference settings.
No output text or system-specific identifiers are stored; only salted-free hashes
of synthetic replies, timings and protocol shape are recorded.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import re
from pathlib import Path
import statistics
import math
import time
import urllib.error
import urllib.parse
import urllib.request

SUITE = [
    {'id': 'decode_code', 'system': 'You are a careful software engineer. Return just the requested code.',
     'prompt': 'Write a Python function that finds the median in two sorted integer arrays in O(log(m+n)).', 'tokens': 256},
    {'id': 'decode_reasoning', 'system': 'Solve the task step by step and check the answer.',
     'prompt': 'A train travels 120 km at 60 km/h and then 180 km at 90 km/h. What is the overall average speed?', 'tokens': 256},
    {'id': 'decode_long', 'system': 'You are a helpful coding assistant. Preserve the full task context.',
     'prompt': ('Consider a Python service with a queue, cancellation, retries, a job database and a worker. '
                'Describe a robust idempotent recovery scheme. ' * 12), 'tokens': 256},
    {'id': 'tool_call', 'system': 'Use the provided tools for calculations.',
     'prompt': 'Call the sum_numbers tool to add 37 and 58, then stop.', 'tokens': 96,
     'tools': [{'type': 'function', 'function': {'name': 'sum_numbers',
              'description': 'Adds two integers', 'parameters': {'type': 'object',
              'properties': {'a': {'type': 'integer'}, 'b': {'type': 'integer'}},
              'required': ['a', 'b'], 'additionalProperties': False}}}]},
    {'id': 'structured', 'system': 'Return only valid JSON. No markdown.',
     'prompt': 'Return JSON with exactly keys status ("ok"), count (integer 3), and labels (array ["a","b","c"]).', 'tokens': 96},
]
SUITE_HASH = hashlib.sha256(json.dumps(SUITE, sort_keys=True).encode()).hexdigest()


def safe_endpoint(value: str) -> str:
    try:
        p = urllib.parse.urlsplit(value)
        port = p.port
    except ValueError:
        raise ValueError('Invalid local endpoint port') from None
    if (p.scheme != 'http' or p.hostname not in ('127.0.0.1', 'localhost') or
            p.username or p.password or p.query or p.fragment or not p.port or p.path not in ('', '/')):
        raise ValueError('Server must be a literal local http://127.0.0.1:PORT endpoint without credentials')
    return f'http://127.0.0.1:{port}'


def parse_sse(lines, mark=time.perf_counter):
    """Return first meaningful delta, text hash material and engine timings.

    A usage field alone never manufactures token counts. A stream without
    reported usage/timings can still measure wall latency but not exact tok/s.
    """
    first = None
    text = []
    reasoning = []
    tools = {}
    usage = {}
    timings = {}
    done = False
    for raw in lines:
        line = raw.decode('utf-8', 'replace').strip() if isinstance(raw, bytes) else raw.strip()
        if not line.startswith('data:'):
            continue
        val = line[5:].strip()
        if val == '[DONE]':
            done = True
            continue
        if not val:
            continue
        try:
            payload = json.loads(val)
        except (json.JSONDecodeError, UnicodeError):
            raise ValueError('Malformed stream JSON') from None
        if payload.get('error'):
            raise ValueError('Engine reported a streaming error')
        usage = payload.get('usage') or usage
        timings = payload.get('timings') or timings
        for choice in payload.get('choices') or []:
            delta = choice.get('delta') or {}
            a = delta.get('content') or ''
            b = delta.get('reasoning_content') or delta.get('reasoning') or ''
            if a:
                text.append(a)
            if b:
                reasoning.append(b)
            for item in delta.get('tool_calls') or []:
                idx = item.get('index', 0)
                current = tools.setdefault(idx, {'name': '', 'arguments': ''})
                function = item.get('function') or {}
                current['name'] += function.get('name') or ''
                current['arguments'] += function.get('arguments') or ''
            if first is None and (a or b or delta.get('tool_calls')):
                first = mark()
    if not done:
        raise ValueError('Stream ended without [DONE]')
    return {'first': first, 'content': ''.join(text), 'reasoning': ''.join(reasoning),
            'tools': [tools[k] for k in sorted(tools)], 'usage': usage, 'timings': timings}


def probe(url: str, model: str, task: dict, reasoning: str, api_key: str = '', timeout: int = 900):
    body = {'model': model, 'stream': True, 'temperature': 0, 'max_tokens': task['tokens'],
            'reasoning_effort': reasoning,
            'messages': [{'role': 'system', 'content': task['system']},
                         {'role': 'user', 'content': task['prompt']}]}
    if task.get('tools'):
        body['tools'] = task['tools']
        body['tool_choice'] = 'required'
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    if api_key:
        headers['Authorization'] = 'Bearer ' + api_key
    request = urllib.request.Request(url + '/v1/chat/completions',
                                     data=json.dumps(body).encode(), headers=headers)
    start = time.perf_counter()
    # Disable inherited HTTP_PROXY even when users have an unusual NO_PROXY.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=timeout) as response:
            stream = parse_sse(response)
    except (urllib.error.URLError, ValueError) as exc:
        # Exclude response bodies / tokens from reports; they can contain secrets.
        raise RuntimeError('Request failed; inspect the local engine without sharing its response body') from None
    total = time.perf_counter() - start
    answer = (stream['content'] + '\n' + stream['reasoning'] + '\n' +
              json.dumps(stream['tools'], sort_keys=True))
    signature = hashlib.sha256(answer.encode()).hexdigest()
    timing = stream['timings']
    usage = stream['usage']
    decode = timing.get('predicted_per_second')
    # No fabricated t/s from characters, SSE chunks or word counts.
    if type(decode) not in (int, float) or not 0 < decode < 100000:
        decode = None
    result = {'id': task['id'], 'total_s': round(total, 4),
              'ttft_s': round(stream['first'] - start, 4) if stream['first'] is not None else None,
              'decode_tps_engine': round(decode, 3) if decode else None,
              'completion_tokens_engine': usage.get('completion_tokens') if type(usage.get('completion_tokens')) is int else None,
              'response_sha256': signature, 'reasoning_sha256': hashlib.sha256(stream['reasoning'].encode()).hexdigest(),
              'content_present': bool(stream['content']), 'tool_count': len(stream['tools'])}
    if task['id'] == 'tool_call':
        try:
            call = stream['tools']
            result['tool_valid'] = (len(call) == 1 and call[0]['name'] == 'sum_numbers' and
                                    json.loads(call[0]['arguments']) == {'a': 37, 'b': 58})
        except (ValueError, TypeError):
            result['tool_valid'] = False
    if task['id'] == 'structured':
        try:
            parsed = json.loads(stream['content'])
            result['structured_valid'] = (parsed == {'status': 'ok', 'count': 3, 'labels': ['a', 'b', 'c']})
        except ValueError:
            result['structured_valid'] = False
    return result


def run(args):
    base = safe_endpoint(args.url)
    if args.runs < 1 or args.runs > 20:
        raise ValueError('runs must be between 1 and 20')
    if not re.fullmatch(r'[0-9a-f]{64}', args.pack_sha256):
        raise ValueError('A real 64-character lowercase pack SHA-256 is required')
    rows = []
    for round_idx in range(args.runs):
        for task in SUITE:
            row = probe(base, args.model, task, args.reasoning, args.api_key, args.timeout)
            row['round'] = round_idx + 1
            rows.append(row)
            print(f'{row["id"]} [{row["round"]}]: decode {row["decode_tps_engine"]} engine tok/s')
    result = {'schema': 1, 'suite_sha256': SUITE_HASH,
              'recorded_utc': datetime.now(timezone.utc).isoformat(),
              'profile': args.profile, 'model': args.model, 'pack_sha256': args.pack_sha256,
              'reasoning': args.reasoning, 'temperature': 0, 'runs': args.runs, 'rows': rows,
              'hardware_claim': 'not_probed', 'source_claim': 'not_probed'}
    path = Path(args.out).resolve()
    if path.exists() or path.is_symlink():
        raise ValueError('Output file exists; will not overwrite')
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, 'w', encoding='utf-8') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print('Saved:', path)


def summarize(rows):
    d = [row['decode_tps_engine'] for row in rows if row['decode_tps_engine'] is not None]
    f = [row['ttft_s'] for row in rows if row['ttft_s'] is not None]
    return {'median_decode_tps': statistics.median(d) if len(d) == len(rows) and d else None,
            'median_ttft_s': statistics.median(f) if len(f) == len(rows) and f else None}


def compare(first, second, *, min_speedup=1.05):
    keys = ('suite_sha256', 'model', 'pack_sha256', 'reasoning', 'temperature', 'runs')
    if any(first.get(k) != second.get(k) for k in keys):
        raise ValueError('Incomparable runs (suite/model/pack/reasoning/sample count differ)')
    if not isinstance(first.get('pack_sha256'), str) or not re.fullmatch(r'[0-9a-f]{64}', first['pack_sha256']):
        raise ValueError('Supply the actual pack SHA-256 before promoting a candidate')
    if first.get('suite_sha256') != SUITE_HASH:
        raise ValueError('Unknown benchmark suite')
    runs = first.get('runs')
    if type(runs) is not int or not 1 <= runs <= 20:
        raise ValueError('Invalid sample count')
    required = [(task['id'], rnd) for rnd in range(1, runs + 1) for task in SUITE]
    aligned = []
    for report in (first, second):
        rows = report.get('rows')
        if not isinstance(rows, list) or len(rows) != len(required):
            raise ValueError('Incomplete benchmark suite')
        lookup = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError('Invalid benchmark row')
            key = (row.get('id'), row.get('round'))
            if key not in required or key in lookup:
                raise ValueError('Duplicate or unexpected benchmark case')
            lookup[key] = row
        aligned.append([lookup[key] for key in required])
    a, b = aligned
    ta, tb = summarize(a), summarize(b)
    same_output = all(x['response_sha256'] == y['response_sha256'] for x, y in zip(a, b))
    structured_ok = all(x.get('structured_valid') is True and y.get('structured_valid') is True
                        for x, y in zip(a, b) if x['id'] == 'structured')
    tool_ok = all(x.get('tool_valid') is True and y.get('tool_valid') is True
                  for x, y in zip(a, b) if x['id'] == 'tool_call')
    valid_timings = all(
        type(row.get('decode_tps_engine')) in (int, float)
        and math.isfinite(row['decode_tps_engine'])
        and row['decode_tps_engine'] > 0
        and type(row.get('ttft_s')) in (int, float)
        and math.isfinite(row['ttft_s'])
        and row['ttft_s'] > 0
        for row in (*a, *b))
    speedup = tb['median_decode_tps'] / ta['median_decode_tps'] if valid_timings else None
    case_speedup = {}
    if valid_timings:
        for task in SUITE:
            key = task['id']
            old = statistics.median(r['decode_tps_engine'] for r in a if r['id'] == key)
            new = statistics.median(r['decode_tps_engine'] for r in b if r['id'] == key)
            case_speedup[key] = round(new / old, 5)
    # Overall medians can conceal a coding or tool-use workload regression.
    no_case_slower = valid_timings and all(ratio >= 0.90 for ratio in case_speedup.values())
    ttft_ok = (ta['median_ttft_s'] is not None and tb['median_ttft_s'] is not None and
               tb['median_ttft_s'] <= ta['median_ttft_s'] * 1.10)
    # Never auto-adopt an engine from quality/speed summaries alone. This is a
    # strict *candidate* gate, followed by human review and agent acceptance.
    candidate = bool(same_output and structured_ok and tool_ok and ttft_ok and no_case_slower
                     and speedup is not None and speedup >= min_speedup)
    return {'baseline': ta, 'candidate': tb, 'speedup': speedup,
            'per_case_decode_speedup': case_speedup,
            'no_case_over_10pct_slower': bool(no_case_slower),
            'same_greedy_output_hashes': same_output, 'structured_json_valid': structured_ok, 'tool_call_valid': tool_ok,
            'ttft_within_10pct': bool(ttft_ok), 'candidate_for_review': candidate,
            'note': 'No automatic promotion; equal output hashes are a conservative proxy, not a full quality evaluation.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--url', default='http://127.0.0.1:8080')
    p.add_argument('--model', default='strata')
    p.add_argument('--reasoning', default='high', choices=['off', 'low', 'high', 'xhigh'])
    p.add_argument('--profile', required=True)
    p.add_argument('--pack-sha256', required=True)
    p.add_argument('--runs', type=int, default=3)
    p.add_argument('--timeout', type=int, default=900)
    p.add_argument('--out', required=True)
    p.add_argument('--api-key-env', default='ARKAITEX_STRATA_API_KEY', help='Environment variable holding local API key, never CLI argument')
    q = sub.add_parser('compare')
    q.add_argument('baseline')
    q.add_argument('candidate')
    q.add_argument('--min-speedup', type=float, default=1.05)
    args = parser.parse_args()
    try:
        if args.command == 'run':
            args.api_key = os.environ.get(args.api_key_env, '')
            run(args)
        else:
            a = json.loads(Path(args.baseline).read_text())
            b = json.loads(Path(args.candidate).read_text())
            if not math.isfinite(args.min_speedup) or args.min_speedup <= 1.0 or args.min_speedup > 3.0:
                raise ValueError('min-speedup must be between 1.0 and 3.0')
            print(json.dumps(compare(a, b, min_speedup=args.min_speedup), indent=2))
        return 0
    except (OSError, ValueError, RuntimeError) as exc:
        print('Failed:', str(exc))
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
