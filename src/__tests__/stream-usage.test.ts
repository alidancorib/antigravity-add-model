import { afterAll, afterEach, describe, expect, it, vi } from 'vitest';
import * as http from 'node:http';
import { randomUUID } from 'node:crypto';
import type { CustomModel } from '../proxy';
import { runCustomModelRequest, stopCustomRequests } from '../proxy/customRequest';
import { stopCleanupInterval } from '../proxy/shared';

vi.mock('electron-log', () => ({ default: { info: vi.fn(), warn: vi.fn(), error: vi.fn(), debug: vi.fn() } }));

const servers: http.Server[] = [];
afterEach(async () => {
  stopCustomRequests();
  await Promise.all(
    servers.splice(0).map(
      (server) =>
        new Promise<void>((resolve) => {
          server.closeAllConnections();
          server.close(() => resolve());
        }),
    ),
  );
});
afterAll(stopCleanupInterval);

async function serve(handler: http.RequestListener): Promise<string> {
  const server = http.createServer(handler);
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  return `http://127.0.0.1:${(server.address() as { port: number }).port}`;
}
function model(apiUrl: string, fields: Partial<CustomModel> = {}): CustomModel {
  return {
    name: `models/${randomUUID()}`,
    displayName: 'Test model',
    description: '',
    provider: 'openai',
    apiKey: 'none',
    externalModelName: 'test-model',
    apiUrl,
    maxRetries: 0,
    ...fields,
  };
}
const proxy = (target: CustomModel, stream = true) =>
  serve((_req, res) => {
    void runCustomModelRequest(
      res,
      target,
      { contents: [{ role: 'user', parts: [{ text: 'hello' }] }] },
      stream,
      [target],
      false,
    );
  });

/** Upstream that records the request body and replays the given SSE events. */
async function upstream(events: unknown[], seen: Record<string, any>[] = []): Promise<string> {
  return serve(async (req, res) => {
    const chunks: Buffer[] = [];
    for await (const chunk of req) chunks.push(chunk as Buffer);
    seen.push(JSON.parse(Buffer.concat(chunks).toString('utf8')));
    res.setHeader('Content-Type', 'text/event-stream');
    for (const event of events) res.write(`data: ${typeof event === 'string' ? event : JSON.stringify(event)}\n\n`);
    res.end();
  });
}
async function frames(url: string): Promise<Record<string, any>[]> {
  const text = await (await fetch(url)).text();
  return text
    .split('\n')
    .filter((line) => line.startsWith('data: '))
    .map((line) => JSON.parse(line.slice(6)));
}
const textOf = (list: Record<string, any>[]) =>
  list.flatMap((frame) => frame.candidates?.[0]?.content?.parts ?? []).map((part) => part.text ?? '').join('');
const finals = (list: Record<string, any>[]) =>
  list.filter((frame) => frame.candidates?.[0]?.finishReason && frame.candidates[0].finishReason !== 'OTHER');

const usage = { prompt_tokens: 120, completion_tokens: 30, total_tokens: 150 };
const expected = { promptTokenCount: 120, candidatesTokenCount: 30, totalTokenCount: 150 };

describe('streamed token usage', () => {
  it('asks OpenAI-compatible providers to include usage in the stream', async () => {
    const seen: Record<string, any>[] = [];
    const url = await upstream([{ choices: [{ delta: { content: 'OK' }, finish_reason: 'stop' }] }, '[DONE]'], seen);
    await frames(await proxy(model(url)));
    expect(seen[0].stream_options).toEqual({ include_usage: true });
  });

  it('forwards usage that arrives after the finish chunk, on a single final frame', async () => {
    const url = await upstream([
      { choices: [{ delta: { content: 'Hello' } }] },
      { choices: [{ delta: {}, finish_reason: 'stop' }] },
      { choices: [], usage },
      '[DONE]',
    ]);
    const list = await frames(await proxy(model(url)));
    expect(textOf(list)).toBe('Hello');
    expect(finals(list)).toHaveLength(1);
    expect(finals(list)[0].usageMetadata).toMatchObject(expected);
  });

  it('forwards usage that arrives together with the finish chunk', async () => {
    const url = await upstream([{ choices: [{ delta: { content: 'Hi' }, finish_reason: 'stop' }], usage }, '[DONE]']);
    const list = await frames(await proxy(model(url)));
    expect(textOf(list)).toBe('Hi');
    expect(finals(list)).toHaveLength(1);
    expect(finals(list)[0].usageMetadata).toMatchObject(expected);
  });

  it('completes normally without inventing usage when the provider omits it', async () => {
    const url = await upstream([{ choices: [{ delta: { content: 'Hi' }, finish_reason: 'stop' }] }, '[DONE]']);
    const list = await frames(await proxy(model(url)));
    expect(textOf(list)).toBe('Hi');
    expect(finals(list)).toHaveLength(1);
    expect(finals(list)[0].usageMetadata).toBeUndefined();
  });

  it('still delivers the final frame when the connection drops before usage arrives', async () => {
    const url = await serve((_req, res) => {
      res.setHeader('Content-Type', 'text/event-stream');
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'Hello' } }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: ' end' }, finish_reason: 'stop' }] })}\n\n`);
      setTimeout(() => res.destroy(), 50);
    });
    const text = await (await fetch(await proxy(model(url)))).text();
    expect(text).toContain(' end');
    expect(text).toContain('"finishReason":"STOP"');
  });
});

describe('non-streamed token usage', () => {
  it('forwards token usage on a complete JSON response', async () => {
    const seen: Record<string, any>[] = [];
    const url = await serve(async (req, res) => {
      const chunks: Buffer[] = [];
      for await (const chunk of req) chunks.push(chunk as Buffer);
      seen.push(JSON.parse(Buffer.concat(chunks).toString('utf8')));
      res.setHeader('Content-Type', 'application/json');
      res.end(
        JSON.stringify({
          choices: [{ message: { role: 'assistant', content: 'Hi' }, finish_reason: 'stop' }],
          usage,
        }),
      );
    });
    const response = await fetch(await proxy(model(url), false));
    const body = (await response.json()) as Record<string, any>;
    expect(seen[0].stream).toBe(false);
    expect(body.candidates?.[0]?.content?.parts?.[0]?.text).toBe('Hi');
    expect(body.usageMetadata).toMatchObject(expected);
  });
});

describe('paused model message', () => {
  it('explains that the model is paused after repeated failures', async () => {
    const url = await serve((_req, res) => {
      res.writeHead(503);
      res.end();
    });
    const target = await proxy(model(url, { circuitBreaker: { failureThreshold: 1 } }));
    await fetch(target);
    const second = await fetch(target);
    expect(second.status).toBe(503);
    const message = ((await second.json()) as { error: { message: string } }).error.message;
    expect(message).toMatch(/Test model/);
    expect(message).toMatch(/paused after repeated failures/i);
  });
});
