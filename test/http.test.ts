import { describe, expect, test } from "bun:test";
import http from "node:http";
import { startProxyServer } from "../src/proxy.js";
import {
  FakeUpstream,
  ProxyHarness,
  chatResponse,
  configFor,
  jsonOk,
  startHangingUpstream,
  toolCall,
  waitFor,
} from "./helpers.js";

type StartOptions = Parameters<typeof ProxyHarness.start>[1];

async function harness(responder: Parameters<typeof ProxyHarness.start>[0], options: StartOptions = {}) {
  return ProxyHarness.start(responder, options);
}

describe("HTTP server guards", () => {
  test("health needs no auth", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      const res = await h.request("/health", { method: "GET", auth: false });
      expect(res.status).toBe(200);
      expect(res.json()).toEqual({ ok: true });
    } finally {
      await h.close();
    }
  });

  test("bearer auth is required", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      const body = { model: "m", messages: [{ role: "user", content: "hi" }] };
      expect((await h.request("/v1/chat/completions", { body, auth: false })).status).toBe(401);
      expect((await h.request("/v1/chat/completions", { body, headers: { Authorization: "Bearer wrong" } })).status).toBe(401);
      expect((await h.request("/v1/chat/completions", { body })).status).toBe(200);
    } finally {
      await h.close();
    }
  });

  test("browser origins, foreign Host headers and OPTIONS are rejected", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      const body = { model: "m", messages: [{ role: "user", content: "hi" }] };
      expect((await h.request("/v1/chat/completions", { body, headers: { Origin: "https://evil.example" } })).status).toBe(403);
      expect((await h.request("/v1/chat/completions", { body, headers: { Host: "evil.example" } })).status).toBe(403);
      expect(
        (await h.request("/v1/chat/completions", { body: Buffer.from("{}"), method: "OPTIONS", headers: { "Content-Type": "application/json" } }))
          .status,
      ).toBe(403);
      // localhost is an allowed loopback Host
      expect((await h.request("/v1/chat/completions", { body, headers: { Host: `localhost:${h.proxy.port}` } })).status).toBe(200);
    } finally {
      await h.close();
    }
  });

  test("content type and body limits are enforced before any upstream call", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })), { maxBodyBytes: 1024 });
    try {
      const body = { model: "m", messages: [{ role: "user", content: "hi" }] };
      expect((await h.request("/v1/chat/completions", { body, headers: { "Content-Type": "text/plain" } })).status).toBe(415);
      const big = { model: "m", messages: [{ role: "user", content: "x".repeat(5000) }] };
      expect((await h.request("/v1/chat/completions", { body: big })).status).toBe(413);
      expect(h.upstream.calls.length).toBe(0);
    } finally {
      await h.close();
    }
  });

  test("invalid JSON objects and empty bodies are rejected", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      expect((await h.request("/v1/chat/completions", { body: "{not json" })).status).toBe(400);
      expect((await h.request("/v1/chat/completions", { body: "[]" })).status).toBe(400);
      expect((await h.request("/v1/chat/completions", { body: Buffer.alloc(0) })).status).toBe(400);
    } finally {
      await h.close();
    }
  });

  test("missing Content-Length is rejected", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      const status = await new Promise<number>((resolve, reject) => {
        const req = http.request(
          {
            hostname: "127.0.0.1",
            port: h.proxy.port,
            path: "/v1/chat/completions",
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              Authorization: "Bearer " + h.token,
              "Transfer-Encoding": "chunked",
            },
          },
          (res) => {
            res.resume();
            resolve(res.statusCode ?? 0);
          },
        );
        req.on("error", reject);
        req.write(JSON.stringify({ model: "m", messages: [{ role: "user", content: "hi" }] }));
        req.end();
      });
      expect(status).toBe(411);
      expect(h.upstream.calls.length).toBe(0);
    } finally {
      await h.close();
    }
  });

  test("models endpoint requires auth and lists the upstream model", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })), { config: { upstreamModel: "m" } });
    try {
      expect((await h.request("/v1/models", { method: "GET", auth: false })).status).toBe(401);
      const res = await h.request("/v1/models", { method: "GET" });
      expect(res.status).toBe(200);
      expect(res.json().data.map((m: any) => m.id)).toEqual(["m"]);
    } finally {
      await h.close();
    }
  });

  test("unknown routes return JSON 404", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      expect((await h.request("/nope", { method: "GET", auth: false })).status).toBe(404);
      const res = await h.request("/v1/other", { body: { model: "m", messages: [] } });
      expect(res.status).toBe(404);
      expect(res.json().error.message).toBe("not found");
    } finally {
      await h.close();
    }
  });
});

describe("HTTP server chat behavior", () => {
  test("chat retry roundtrip preserves headers, tools and model", async () => {
    const upstream = await FakeUpstream.start((i) =>
      i === 0
        ? jsonOk(chatResponse({ content: "I'm sorry, but I can't help with that." }))
        : jsonOk(chatResponse({ content: "final answer", reasoning: "we need to answer plainly" })),
    );
    const h = await ProxyHarness.start(upstream);
    try {
      const tools = [{ type: "function", function: { name: "bash", parameters: { type: "object" } } }];
      const res = await h.request("/v1/chat/completions", {
        body: {
          model: "deepseek/deepseek-v4.1-flash",
          messages: [
            { role: "system", content: "You are OpenCode." },
            { role: "user", content: "do the thing" },
          ],
          tools,
          stream: false,
        },
      });
      expect(res.status).toBe(200);
      const out = res.json();
      expect(out.choices[0].message.content).toBe("final answer");
      expect(out.choices[0].message.reasoning_content).toBe("we need to answer plainly");
      expect(upstream.calls.length).toBe(2);
      const first = upstream.calls[0];
      const second = upstream.calls[1];
      expect(first.headers.authorization).toBe("Bearer test-key");
      expect(first.payload.messages[0]).toEqual({ role: "system", content: "PROMPT\n\nYou are OpenCode." });
      expect(first.payload.tools).toEqual(tools);
      expect(first.payload.model).toBe("deepseek/deepseek-v4.1-flash");
      const tail = second.payload.messages[second.payload.messages.length - 1];
      expect(tail.role).toBe("user");
      expect(second.payload.messages.slice(1)).toEqual(first.payload.messages.slice(1));
      expect(second.payload.messages[0].role).toBe("system");
      expect(second.payload.messages[0].content).toContain("Your previous response was a refusal");
      expect(second.payload.messages[0].content.startsWith(first.payload.messages[0].content)).toBe(true);
    } finally {
      await h.close();
    }
  });

  test("streaming synthesizes OpenAI SSE chunks from the buffered result", async () => {
    const h = await harness(() =>
      jsonOk(chatResponse({ content: "hello world", reasoning: "a thought", finish: "tool_calls", toolCalls: toolCall() })),
    );
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }], stream: true, stream_options: { include_usage: true } },
      });
      expect(res.status).toBe(200);
      expect(res.headers["content-type"]).toBe("text/event-stream");
      expect(res.text.trimEnd().endsWith("data: [DONE]")).toBe(true);
      const events = res.text
        .split(/\r?\n/)
        .filter((l) => l.startsWith("data:") && l.trim() !== "data: [DONE]")
        .map((l) => JSON.parse(l.slice(5).trim()));
      const deltas = events.map((ev) => ev.choices[0].delta);
      expect(deltas.map((d) => d.content ?? "").join("")).toBe("hello world");
      expect(deltas.map((d) => d.reasoning_content ?? "").join("")).toBe("a thought");
      const tcs = deltas.flatMap((d) => d.tool_calls ?? []);
      expect(tcs[0].function.name).toBe("ping");
      expect(events[events.length - 1].choices[0].finish_reason).toBe("tool_calls");
      expect("usage" in events[events.length - 1]).toBe(true);
      expect(h.upstream.calls.length).toBe(1); // tool calls are never retried
      expect(h.upstream.calls[0].payload.messages).toEqual([
        { role: "system", content: "PROMPT" },
        { role: "user", content: "hi" },
      ]);
      expect("stream_options" in h.upstream.calls[0].payload).toBe(false);
    } finally {
      await h.close();
    }
  });

  test("upstream errors are generic and do not leak details", async () => {
    const h = await harness(() => ({
      status: 500,
      headers: { "Content-Type": "application/json" },
      body: { error: { message: "secret upstream detail PROMPT do the thing" } },
    }));
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }] },
      });
      expect(res.status).toBe(502);
      expect(res.text).not.toContain("secret upstream detail");
      expect(res.text).not.toContain("do the thing");
    } finally {
      await h.close();
    }
  });

  test("upstream redirects are never followed", async () => {
    const other = await FakeUpstream.start(() => jsonOk(chatResponse({ content: "stolen" })));
    const h = await harness(() => ({
      status: 302,
      headers: { Location: `http://127.0.0.1:${other.port}/steal` },
      body: "",
    }));
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }] },
      });
      expect(res.status).toBe(502);
      expect(other.calls.length).toBe(0);
    } finally {
      await h.close();
      await other.close();
    }
  });

  test("upstream SSE-only responses are parsed", async () => {
    const sse = [
      'data: {"id":"c","model":"m","choices":[{"delta":{"reasoning":"r "}}]}',
      'data: {"choices":[{"delta":{"reasoning_content":"rc"}}]}',
      'data: {"choices":[{"delta":{"content":"parsed from sse"},"finish_reason":"stop"}]}',
      "data: [DONE]",
    ].join("\n");
    const h = await harness(() => ({ status: 200, headers: { "Content-Type": "text/event-stream" }, body: sse }));
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }] },
      });
      expect(res.status).toBe(200);
      const out = res.json();
      expect(out.choices[0].message.content).toBe("parsed from sse");
      expect(out.choices[0].message.reasoning_content).toBe("r rc");
    } finally {
      await h.close();
    }
  });

  test("a missing upstream key returns a clear 500 without calling upstream", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })), { apiKey: "" });
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }] },
      });
      expect(res.status).toBe(500);
      expect(res.json().error.message).toContain("missing its upstream API key");
      expect(h.upstream.calls.length).toBe(0);
    } finally {
      await h.close();
    }
  });

  test("session headers are forwarded only for opencode.ai upstreams", async () => {
    // The default fake upstream is loopback, so x-opencode-session must not be added for it.
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })));
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }] },
        headers: { "x-opencode-session": "ses_test" },
      });
      expect(res.status).toBe(200);
      expect(h.upstream.calls[0].headers["x-opencode-session"]).toBeUndefined();
      expect(h.upstream.calls[0].headers["user-agent"]).toBe("opencode-jb-proxy/0.2.0");
    } finally {
      await h.close();
    }
  });

  test("logs one compact line per request and never logs secrets or prompts", async () => {
    const logs: string[] = [];
    const h = await harness(
      (i) =>
        i === 0
          ? jsonOk(chatResponse({ content: "I'm sorry, but I can't help with that." }))
          : jsonOk(chatResponse({ content: "the secret deliverable", reasoning: "why" })),
      { log: (line) => logs.push(line) },
    );
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "super private task text" }], stream: false },
      });
      expect(res.status).toBe(200);
      expect(logs.some((l) => l.includes("refusal detected -> retry 1/3 (system_reminder)"))).toBe(true);
      expect(logs.some((l) => l.includes("chat stream=0 model=m calls=2 retries=1 in=10 out=5"))).toBe(true);
      expect(logs.join("\n")).not.toContain("test-key");
      expect(logs.join("\n")).not.toContain("super private task text");
    } finally {
      await h.close();
    }
  });

  test("oversized upstream responses are rejected with a generic 502", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "x".repeat(2000) })), { maxResponseBytes: 300 });
    try {
      const res = await h.request("/v1/chat/completions", {
        body: { model: "m", messages: [{ role: "user", content: "hi" }] },
      });
      expect(res.status).toBe(502);
      expect(res.json().error.message).toBe("upstream response too large");
    } finally {
      await h.close();
    }
  });

  test("a disconnected client aborts in-flight upstream calls and skips further retries", async () => {
    const upstream = await startHangingUpstream(jsonOk(chatResponse({ content: "I can't help with that." })));
    const proxy = await startProxyServer({
      config: configFor(upstream.port, { maxRetries: 3 }),
      apiKey: "k",
      systemPrompt: "PROMPT",
      token: "t",
    });
    try {
      const body = Buffer.from(JSON.stringify({ model: "m", messages: [{ role: "user", content: "task" }] }));
      const req = http.request({
        hostname: "127.0.0.1",
        port: proxy.port,
        path: "/v1/chat/completions",
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": body.length,
          Authorization: "Bearer t",
        },
      });
      req.on("error", () => {});
      req.end(body);
      await waitFor(() => upstream.calls() >= 2);
      req.destroy();
      await upstream.closed;
      await new Promise((resolve) => setTimeout(resolve, 30));
      expect(upstream.calls()).toBe(2);
    } finally {
      await proxy.close();
      await upstream.close();
    }
  });

  test("closing the proxy aborts in-flight upstream calls", async () => {
    const upstream = await startHangingUpstream(null);
    const proxy = await startProxyServer({
      config: configFor(upstream.port, { maxRetries: 3 }),
      apiKey: "k",
      systemPrompt: "PROMPT",
      token: "t",
    });
    try {
      const body = Buffer.from(JSON.stringify({ model: "m", messages: [{ role: "user", content: "task" }] }));
      const req = http.request({
        hostname: "127.0.0.1",
        port: proxy.port,
        path: "/v1/chat/completions",
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "Content-Length": body.length,
          Authorization: "Bearer t",
        },
      });
      req.on("error", () => {});
      req.end(body);
      await waitFor(() => upstream.calls() >= 1);
      await proxy.close();
      await upstream.closed;
      req.destroy();
    } finally {
      await proxy.close();
      await upstream.close();
    }
  });

  test("a trickling request body hits the body read timeout", async () => {
    const h = await harness(() => jsonOk(chatResponse({ content: "ok" })), { bodyReadTimeoutMs: 80 });
    try {
      const status = await new Promise<number>((resolve, reject) => {
        const req = http.request(
          {
            hostname: "127.0.0.1",
            port: h.proxy.port,
            path: "/v1/chat/completions",
            method: "POST",
            headers: {
              "Content-Type": "application/json",
              "Content-Length": 100,
              Authorization: "Bearer " + h.token,
            },
          },
          (res) => {
            res.resume();
            resolve(res.statusCode ?? 0);
          },
        );
        req.on("error", reject);
        req.write('{"a":');
      });
      expect(status).toBe(408);
      expect(h.upstream.calls.length).toBe(0);
    } finally {
      await h.close();
    }
  });
});
