/**
 * Node test verifying frontend/js/app.js fetchJSONWithRetry() and escapeHTML() semantics:
 *   - 202, 408, 429, 5xx (500/502/503/504), and network errors keep retrying
 *   - Other 4xx statuses (400/401/403/404/422) fail fast on the first attempt
 *   - escapeHTML() neutralizes HTML special characters
 *
 * Run: node tests/test_retry_semantics.mjs
 */

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const appJsPath = path.resolve(__dirname, '..', 'frontend', 'js', 'app.js');
const appJs = fs.readFileSync(appJsPath, 'utf8');

function extractFunction(source, signature) {
  const start = source.indexOf(signature);
  assert.notEqual(start, -1, `Could not find "${signature}" in frontend/js/app.js`);
  const braceStart = source.indexOf('{', start);
  let depth = 0;
  for (let i = braceStart; i < source.length; i++) {
    if (source[i] === '{') depth++;
    else if (source[i] === '}') {
      depth--;
      if (depth === 0) return source.slice(start, i + 1);
    }
  }
  throw new Error(`Unbalanced braces while extracting "${signature}"`);
}

const escapeFn = extractFunction(appJs, 'function escapeHTML(');
const retryFn = extractFunction(appJs, 'async function fetchJSONWithRetry(');

function makeHarness(fetchImpl) {
  const ctx = {
    API_BASE: 'http://localhost:5000',
    fetch: fetchImpl,
    setTimeout: (cb) => cb(),
    Promise,
    Error,
    String,
  };
  vm.createContext(ctx);
  vm.runInContext(`${escapeFn}\n${retryFn}`, ctx);
  return ctx;
}

// 1. Retryable HTTP statuses must retry until 200 (and progress callback fires at attempt >= 6)
for (const status of [202, 408, 429, 500, 502, 503, 504]) {
  let calls = 0;
  const ctx = makeHarness(async () => {
    calls++;
    if (calls <= 2) return { status, ok: status === 202 };
    return { status: 200, ok: true, json: async () => ({ recoveredFrom: status }) };
  });
  const res = await ctx.fetchJSONWithRetry('/api/test', 5, 1);
  assert.deepEqual(res, { recoveredFrom: status });
  assert.equal(calls, 3, `HTTP ${status} should retry until 200 (expected 3 calls, got ${calls})`);

  // Exhaustion case: retries maxRetries times (maxRetries + 1 total attempts)
  let exhaustCalls = 0;
  const progressCalls = [];
  const ctxExhaust = makeHarness(async () => {
    exhaustCalls++;
    return { status, ok: status === 202 };
  });
  await assert.rejects(
    () => ctxExhaust.fetchJSONWithRetry('/api/test', 7, 1, (a) => progressCalls.push(a)),
    /timed out/,
  );
  assert.equal(exhaustCalls, 8, `HTTP ${status} should exhaust all retries`);
  assert.deepEqual(progressCalls, [6], `HTTP ${status} should fire onProgress at attempt 6`);
}

// 2. Network errors must keep retrying until recovery and exhaust properly
{
  let calls = 0;
  const ctx = makeHarness(async () => {
    calls++;
    if (calls <= 3) throw new TypeError('Failed to fetch');
    return { status: 200, ok: true, json: async () => ({ ok: true }) };
  });
  const res = await ctx.fetchJSONWithRetry('/api/test', 5, 1);
  assert.deepEqual(res, { ok: true });
  assert.equal(calls, 4, 'Network error should retry until recovery');

  let exhaustCalls = 0;
  const ctxExhaust = makeHarness(async () => {
    exhaustCalls++;
    throw new TypeError('Failed to fetch');
  });
  await assert.rejects(() => ctxExhaust.fetchJSONWithRetry('/api/test', 4, 1), TypeError);
  assert.equal(exhaustCalls, 5, 'Persistent network error should exhaust all retries');
}

// 3. Non-retryable 4xx statuses must fail fast on attempt 1
for (const status of [400, 401, 403, 404, 422]) {
  let calls = 0;
  const ctx = makeHarness(async () => {
    calls++;
    return { status, ok: false };
  });
  await assert.rejects(
    () => ctx.fetchJSONWithRetry('/api/test', 90, 1),
    new RegExp(`API Error: ${status}`),
  );
  assert.equal(calls, 1, `HTTP ${status} must fail fast after 1 attempt (got ${calls})`);
}

// 4. escapeHTML neutralizes HTML injection characters
{
  const ctx = makeHarness(async () => ({}));
  assert.equal(
    ctx.escapeHTML(`<img src=x onerror="alert('xss')">&`),
    '&lt;img src=x onerror=&quot;alert(&#39;xss&#39;)&quot;&gt;&amp;',
  );
  assert.equal(ctx.escapeHTML(null), '');
  assert.equal(ctx.escapeHTML(undefined), '');
}

console.log('PASS: all retry semantics (202/408/429/5xx/network retry; other 4xx fail-fast) and escapeHTML checks passed.');
