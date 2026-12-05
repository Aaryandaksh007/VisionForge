/**
 * Text-only bridge for the blindness gate.
 *
 * Sends the question with no image and records the answer. If a model can beat
 * chance here, the question is answerable from language priors alone and the
 * task must be rejected.
 */

import ZAI from 'z-ai-web-dev-sdk';
import { readFileSync, writeFileSync, appendFileSync, existsSync } from 'node:fs';

const [requestPath, responsePath] = process.argv.slice(2);
if (!requestPath || !responsePath) {
  console.error('usage: node text_bridge.mjs <request.json> <response.jsonl>');
  process.exit(2);
}

const request = JSON.parse(readFileSync(requestPath, 'utf8'));
const { model = 'glm-5.3-flash', items = [], delayMs = 800 } = request;

const done = new Set();
if (existsSync(responsePath)) {
  for (const line of readFileSync(responsePath, 'utf8').split('\n')) {
    if (!line.trim()) continue;
    try {
      const record = JSON.parse(line);
      if (!record.error) done.add(record.task_id);
    } catch {
      /* ignore */
    }
  }
} else {
  writeFileSync(responsePath, '');
}

const pending = items.filter((item) => !done.has(item.task_id));
console.error(`[text-bridge] ${pending.length} pending`);

for (const item of pending) {
  let result;
  try {
    const zai = await ZAI.create();
    const response = await zai.chat.completions.create({
      model,
      messages: [
        {
          role: 'user',
          content: item.prompt,
        },
      ],
    });
    result = { task_id: item.task_id, raw: response.choices?.[0]?.message?.content ?? null };
  } catch (error) {
    result = { task_id: item.task_id, raw: null, error: String(error?.message || error) };
  }
  appendFileSync(responsePath, `${JSON.stringify(result)}\n`);
  await new Promise((resolve) => setTimeout(resolve, delayMs));
}
