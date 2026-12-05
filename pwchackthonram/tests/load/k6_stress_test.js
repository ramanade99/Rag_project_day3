// Grafana k6 staged stress test: 50 -> 500 -> 1000 VUs against concurrent multi-hop Graph RAG queries.
//   k6 run -e BASE_URL=https://<app>.azurecontainerapps.io -e API_KEY=<key> -e ADMIN_KEY=<admin> \
//          tests/load/k6_stress_test.js            (writes tests/load/k6_summary.json via handleSummary)
// Optional: -e STAGE_SCALE=0.25 shortens every stage (local smoke), -e TENANT=hospital_A (dev mode, no key)
// Thresholds encode the acceptance criteria: P95 < 2500 ms, error rate < 1 %, P95 < 400 ms on cache hits.
// SRE circuit-breaker / hop-throttle activation is reported in teardown() from /v1/ops/summary.
import http from 'k6/http';
import { check, sleep } from 'k6';
import { Rate, Trend, Counter } from 'k6/metrics';
import { SharedArray } from 'k6/data';

const BASE = __ENV.BASE_URL || 'http://localhost:8000';
const SCALE = parseFloat(__ENV.STAGE_SCALE || '1');
const questions = new SharedArray('q', () =>
  JSON.parse(open('../../data/eval/eval_set.json')).questions.filter((q) => q.tenant === 'hospital_A').map((q) => q.question));
const PARAPHRASE = ['', ' Please be concise.', ' (for audit)', ' Cite sources.'];

const headers = { 'Content-Type': 'application/json', 'X-Tenant-ID': __ENV.TENANT || 'hospital_A' };
if (__ENV.API_KEY) headers['X-API-Key'] = __ENV.API_KEY;

const degraded = new Rate('degraded_responses');
const cacheHit = new Rate('cache_hit_ratio');
const hopsThrottled = new Rate('hops_throttled');
const latencyHit = new Trend('latency_cache_hit', true);
const latencyMiss = new Trend('latency_cache_miss', true);
const failures = new Counter('failed_requests');
const s = (sec) => `${Math.max(1, Math.round(sec * SCALE))}s`;

export const options = {
  scenarios: {
    ramp: {
      executor: 'ramping-vus', startVUs: 0, gracefulRampDown: '10s',
      stages: [
        { duration: s(30), target: 50 },    // warm-up
        { duration: s(60), target: 500 },
        { duration: s(60), target: 1000 },  // spike
        { duration: s(60), target: 1000 },  // hold
        { duration: s(30), target: 0 },
      ],
    },
  },
  thresholds: {
    http_req_duration: ['p(95)<2500'],
    http_req_failed: ['rate<0.01'],
    failed_requests: ['count<1'],
    latency_cache_hit: ['p(95)<400'],
  },
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'p(99)', 'max'],
};

export default function () {
  const base = questions[Math.floor(Math.random() * questions.length)];
  // 60 % exact repeats (semantic-cache hits), 40 % lightly varied text (misses unless similarity >= 0.94)
  const q = Math.random() < 0.6 ? base : base + PARAPHRASE[Math.floor(Math.random() * PARAPHRASE.length)];
  const res = http.post(`${BASE}/v1/query`, JSON.stringify({ query: q, max_hops: Math.random() < 0.5 ? 2 : 3 }),
    { headers, tags: { name: 'POST /v1/query' }, timeout: '10s' });
  const ok = check(res, { 'status 200': (r) => r.status === 200, 'has answer': (r) => r.status === 200 && r.json('answer') !== '' });
  if (!ok) { failures.add(1); sleep(0.2); return; }
  const body = res.json();
  degraded.add(body.degraded ? 1 : 0);
  cacheHit.add(body.cache_hit ? 1 : 0);
  hopsThrottled.add((body.sre && (body.sre.reasons || []).some((x) => x.indexOf('hop throttle') >= 0)) ? 1 : 0);
  (body.cache_hit ? latencyHit : latencyMiss).add(res.timings.duration);
  sleep(0.3 + Math.random() * 0.7);
}

export function teardown() {
  const r = http.get(`${BASE}/v1/ops/summary`, { headers: { 'X-Admin-Key': __ENV.ADMIN_KEY || '' } });
  if (r.status !== 200) { console.warn(`ops summary unavailable (${r.status}); skipping SRE verification`); return; }
  const sre = r.json('sre');
  console.log(`SRE counters: ${JSON.stringify(sre.counters)} breaker=${sre.breaker}`);
  console.log(`incidents recorded: ${r.json('incidents').length}`);
}

export function handleSummary(data) {
  return { 'tests/load/k6_summary.json': JSON.stringify(data, null, 2) };
}
