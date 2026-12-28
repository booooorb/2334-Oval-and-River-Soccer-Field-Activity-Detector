import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import worker from "./scheduler.mjs";

const config = JSON.parse(readFileSync(new URL("./wrangler.json", import.meta.url)));
const env = { ...config.vars, GITHUB_DISPATCH_TOKEN: "test-value" };

test("dispatches 168 times per Vancouver day, including across clock changes", async (t) => {
  const request = t.mock.method(globalThis, "fetch", async () => new Response(null, { status: 204 }));
  t.mock.method(console, "log", () => {});
  assert.deepEqual(config.triggers.crons, ["*/5 * * * *"]);
  // Use the UTC opening instant as an independent reference for the whole window.
  for (const start of ["2026-01-10T16:00Z", "2026-03-08T15:00Z", "2026-07-10T15:00Z"]) {
    request.mock.resetCalls();
    const opening = Date.parse(start);
    for (let minute = -480; minute < 960; minute += 5) {
      const scheduledTime = opening + minute * 60000;
      const before = request.mock.callCount();
      await worker.scheduled({ scheduledTime }, env);
      assert.equal(request.mock.callCount() - before, Number(minute >= 0 && minute < 840));
    }
    assert.equal(request.mock.callCount(), 168);
  }
  const [url, options] = request.mock.calls[0].arguments;
  assert.equal(url, `https://api.github.com/repos/${env.GITHUB_REPOSITORY}/actions/workflows/fetch-camera-image.yml/dispatches`);
  assert.equal(options.method, "POST");
  assert.equal(options.headers.Authorization, "Bearer test-value");
  assert.deepEqual(JSON.parse(options.body), { ref: "main" });
});

test("skips missing credentials and reports a rejected dispatch", async (t) => {
  const request = t.mock.method(globalThis, "fetch", async () => new Response(null, { status: 403 }));
  const tick = { scheduledTime: Date.parse("2026-12-27T19:00:00Z") };
  await worker.scheduled(tick, config.vars);
  assert.equal(request.mock.callCount(), 0);
  await assert.rejects(worker.scheduled(tick, env), /HTTP 403/);
});
