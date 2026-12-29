import http from "node:http";
import { normalizeOptions, toProxyConfig, type ProxyConfig, type PluginOptions } from "../src/config.js";
import type { ChatResponse } from "../src/heuristics.js";
import { startProxyServer, type Logger, type ProxyServer } from "../src/proxy.js";

export function chatResponse(
  opts: {
    content?: string | null;
    reasoning?: string | null;
    toolCalls?: unknown[];
    finish?: string;
    usage?: Record<string, unknown>;
    model?: string;
    extra?: Record<string, unknown>;
  } = {},
): ChatResponse {
  const msg: Record<string, unknown> = { role: "assistant", content: opts.content ?? null };
  if (opts.reasoning != null) msg.reasoning_content = opts.reasoning;
  if (opts.toolCalls != null) msg.tool_calls = opts.toolCalls;
  if (opts.extra) Object.assign(msg, opts.extra);
  return {
    id: "chatcmpl-test",
    object: "chat.completion",
    created: 1,
    model: opts.model ?? "upstream-model",
    choices: [{ index: 0, message: msg, finish_reason: opts.finish ?? "stop" }],
    usage: opts.usage ?? { prompt_tokens: 10, completion_tokens: 5, total_tokens: 15 },
  };
}

export function toolCall(name = "ping", args = '{"value":"hi"}', callId = "call_1") {
  return [{ id: callId, type: "function", function: { name, arguments: args } }];
}

export interface UpstreamReply {
  status: number;
  headers?: Record<string, string>;
  body: unknown;
}

export interface UpstreamCall {
  payload: any;
  headers: http.IncomingHttpHeaders;
}

export type Responder = (index: number, payload: any, headers: http.IncomingHttpHeaders) => UpstreamReply;

export function jsonOk(obj: unknown): UpstreamReply {
  return { status: 200, headers: { "Content-Type": "application/json" }, body: obj };
}

/** Tiny OpenAI-shaped upstream HTTP server. */
export class FakeUpstream {
  calls: UpstreamCall[] = [];
  readonly port: number;
  private server: http.Server;
  private responder: Responder;

  private constructor(server: http.Server, port: number, responder: Responder) {
    this.server = server;
    this.port = port;
    this.responder = responder;
  }

  static async start(responder: Responder): Promise<FakeUpstream> {
    let instance: FakeUpstream | null = null;
    const server = http.createServer((req, res) => {
      const chunks: Buffer[] = [];
      req.on("data", (c: Buffer) => chunks.push(c));
      req.on("end", () => {
        let payload: any = {};
        try {
          payload = JSON.parse(Buffer.concat(chunks).toString("utf8") || "{}");
        } catch {
          payload = {};
        }
        instance!.calls.push({ payload, headers: req.headers });
        const reply = instance!.responder(instance!.calls.length - 1, payload, req.headers);
        const body = Buffer.isBuffer(reply.body)
          ? reply.body
          : typeof reply.body === "string"
            ? Buffer.from(reply.body)
            : Buffer.from(JSON.stringify(reply.body));
        res.writeHead(reply.status, { ...(reply.headers ?? {}), "Content-Length": body.length });
        res.end(body);
      });
    });
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const address = server.address();
    const port = typeof address === "object" && address ? address.port : 0;
    instance = new FakeUpstream(server, port, responder);
    return instance;
  }

  async close(): Promise<void> {
    await new Promise<void>((resolve) => {
      this.server.close(() => resolve());
      const closer = (this.server as unknown as { closeAllConnections?: () => void }).closeAllConnections;
      if (typeof closer === "function") closer.call(this.server);
    });
  }
}

export function configFor(upstreamPort: number, overrides: Partial<ProxyConfig> = {}): ProxyConfig {
  const resp = normalizeOptions({ baseURL: `http://127.0.0.1:${upstreamPort}/v1`, model: null } satisfies PluginOptions);
  return { ...toProxyConfig(resp), ...overrides };
}

export interface HangingUpstream {
  port: number;
  calls: () => number;
  /** Resolves when the client (proxy) disconnects from an unanswered request. */
  closed: Promise<void>;
  close(): Promise<void>;
}

/**
 * Upstream that replies to the first request with `firstReply` (when provided) and then accepts
 * requests without answering, keeping the response open until the client disconnects.
 */
export async function startHangingUpstream(firstReply: UpstreamReply | null): Promise<HangingUpstream> {
  let calls = 0;
  let closedOnce = false;
  let markClosed!: () => void;
  const closed = new Promise<void>((resolve) => {
    markClosed = () => {
      if (closedOnce) return;
      closedOnce = true;
      resolve();
    };
  });
  const server = http.createServer((req, res) => {
    calls++;
    req.resume();
    if (calls === 1 && firstReply) {
      const body = Buffer.isBuffer(firstReply.body)
        ? firstReply.body
        : typeof firstReply.body === "string"
          ? Buffer.from(firstReply.body)
          : Buffer.from(JSON.stringify(firstReply.body));
      res.writeHead(firstReply.status, { ...(firstReply.headers ?? {}), "Content-Length": body.length });
      res.end(body);
      return;
    }
    res.on("close", markClosed);
    req.on("aborted", markClosed);
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const address = server.address();
  const port = typeof address === "object" && address ? address.port : 0;
  return {
    port,
    calls: () => calls,
    closed,
    close: async () => {
      await new Promise<void>((resolve) => {
        server.close(() => resolve());
        const closer = (server as unknown as { closeAllConnections?: () => void }).closeAllConnections;
        if (typeof closer === "function") closer.call(server);
      });
    },
  };
}

export async function waitFor(condition: () => boolean, timeoutMs = 2000): Promise<void> {
  const deadline = Date.now() + timeoutMs;
  while (!condition()) {
    if (Date.now() > deadline) throw new Error("waitFor timed out");
    await new Promise((resolve) => setTimeout(resolve, 5));
  }
}

export interface HttpResult {
  status: number;
  body: Buffer;
  text: string;
  headers: http.IncomingHttpHeaders;
  json(): any;
}

export interface HarnessOptions {
  systemPrompt?: string;
  config?: Partial<ProxyConfig>;
  apiKey?: string;
  maxBodyBytes?: number;
  token?: string;
  log?: Logger;
  bodyReadTimeoutMs?: number;
  maxResponseBytes?: number;
}

/** Local proxy server wired to a FakeUpstream. */
export class ProxyHarness {
  readonly proxy: ProxyServer;
  readonly upstream: FakeUpstream;
  readonly cfg: ProxyConfig;
  readonly token: string;

  private constructor(proxy: ProxyServer, upstream: FakeUpstream, cfg: ProxyConfig, token: string) {
    this.proxy = proxy;
    this.upstream = upstream;
    this.cfg = cfg;
    this.token = token;
  }

  static async start(
    responderOrUpstream: Responder | FakeUpstream,
    options: HarnessOptions = {},
  ): Promise<ProxyHarness> {
    const upstream =
      responderOrUpstream instanceof FakeUpstream ? responderOrUpstream : await FakeUpstream.start(responderOrUpstream);
    const cfg = configFor(upstream.port, { ...(options.config ?? {}) });
    if (options.maxBodyBytes !== undefined) cfg.maxBodyBytes = options.maxBodyBytes;
    const token = options.token ?? "test-token";
    const proxy = await startProxyServer({
      config: cfg,
      apiKey: options.apiKey ?? "test-key",
      systemPrompt: options.systemPrompt ?? "PROMPT",
      token,
      log: options.log,
      bodyReadTimeoutMs: options.bodyReadTimeoutMs,
      maxResponseBytes: options.maxResponseBytes,
    });
    return new ProxyHarness(proxy, upstream, cfg, token);
  }

  async close(): Promise<void> {
    await this.proxy.close();
    await this.upstream.close();
  }

  request(
    path = "/v1/chat/completions",
    options: {
      body?: unknown;
      headers?: Record<string, string | undefined>;
      method?: string;
      auth?: boolean;
    } = {},
  ): Promise<HttpResult> {
    const method = options.method ?? (options.body === undefined ? "GET" : "POST");
    const data =
      options.body === undefined
        ? undefined
        : Buffer.isBuffer(options.body)
          ? options.body
          : Buffer.from(typeof options.body === "string" ? options.body : JSON.stringify(options.body));
    const headers: Record<string, string | number> = {};
    if (data !== undefined) headers["Content-Type"] = "application/json";
    if (options.auth !== false) headers.Authorization = "Bearer " + this.token;
    for (const [k, v] of Object.entries(options.headers ?? {})) {
      if (v === undefined) delete headers[k];
      else headers[k] = v;
    }
    const hasLength =
      data === undefined ||
      Object.keys(headers).some((k) => k.toLowerCase() === "content-length" || k.toLowerCase() === "transfer-encoding");
    if (data !== undefined && !hasLength) headers["Content-Length"] = data.length;

    return new Promise<HttpResult>((resolve, reject) => {
      const req = http.request(
        {
          hostname: "127.0.0.1",
          port: this.proxy.port,
          path,
          method,
          headers,
        },
        (res) => {
          const chunks: Buffer[] = [];
          res.on("data", (c: Buffer) => chunks.push(c));
          res.on("end", () => {
            const body = Buffer.concat(chunks);
            const text = body.toString("utf8");
            resolve({
              status: res.statusCode ?? 0,
              body,
              text,
              headers: res.headers,
              json: () => JSON.parse(text),
            });
          });
        },
      );
      req.on("error", reject);
      if (data !== undefined) req.write(data);
      req.end();
    });
  }
}
