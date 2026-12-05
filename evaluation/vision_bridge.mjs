/**
 * VisionForge QA evaluation bridge.
 *
 * Reads a JSON request file describing (task_id, images, prompt) items, sends
 * each item to a Z.AI vision model, and writes one JSON result per line.
 *
 * The bridge is resumable: task ids already present in the response file are
 * skipped, so a rate-limited run can be continued without re-paying for calls.
 *
 * Usage:
 *   node vision_bridge.mjs request.json response.jsonl
 */

import ZAI from 'z-ai-web-dev-sdk';
import { readFileSync, writeFileSync, appendFileSync, existsSync } from 'node:fs';
import { extname } from 'node:path';

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) {
  console.error('usage: node vision_bridge.mjs <request.json> <response.jsonl>');
  process.exit(2);
}

const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const { model, thinking = false, items = [], delayMs = 1200 } = request;

const MIME = { '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg' };

function dataUrl(path) {
  const mime = MIME[extname(path).toLowerCase()] || 'image/png';
  return `data:${mime};base64,${readFileSync(path).toString('base64')}`;
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

const done = new Set();
if (existsSync(responsePath)) {
  for (const line of readFileSync(responsePath, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    try {
      const record = JSON.parse(line);
      if (!record.error) done.add(record.task_id);
    } catch {
      /* ignore partial trailing line */
    }
  }
} else {
  writeFileSync(responsePath, '');
}

const pending = items.filter((item) => !done.has(item.task_id));
console.error(`[bridge] ${pending.length} pending, ${done.size} already done`);

let completed = done.size;
for (const item of pending) {
  const content = [{ type: 'text', text: item.prompt }];
  for (const image of item.images) {
    content.push({ type: 'image_url', image_url: { url: dataUrl(image) } });
  }

  let result = null;
  for (let attempt = 1; attempt <= 5; attempt += 1) {
    try {
      const zai = await ZAI.create();
      const response = await zai.chat.completions.createVision({
        model,
        messages: [{ role: 'user', content }],
        thinking: { type: thinking ? 'enabled' : 'disabled' },
      });
      result = {
        task_id: item.task_id,
        model,
        raw: response.choices?.[0]?.message?.content ?? null,
        usage: response.usage ?? null,
      };
      break;
    } catch (error) {
      const message = String(error?.message || error);
      const retryable = /429|rate|limit|timeout|5\d\d|ECONNRESET|fetch failed/i.test(message);
      if (!retryable || attempt === 5) {
        result = { task_id: item.task_id, model, raw: null, error: message };
        break;
      }
      const backoff = 2000 * 2 ** (attempt - 1);
      console.error(`[bridge] ${item.task_id} attempt ${attempt} failed (${message.slice(0, 80)}); retry in ${backoff}ms`);
      await sleep(backoff);
    }
  }

  appendFileSync(responsePath, `${JSON.stringify(result)}\n`);
  completed += 1;
  if (completed % 10 === 0 || completed === items.length) {
    console.error(`[bridge] ${completed}/${items.length} done`);
  }
  await sleep(delayMs);
}
