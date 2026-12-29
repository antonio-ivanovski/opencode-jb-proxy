import { describe, expect, test } from "bun:test";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import path from "node:path";
import { normalizeOptions, toProxyConfig } from "../src/config.js";
import plugin, { PLUGIN_ID, loadSystemPrompt, registerProvider, resolveApiKey } from "../src/index.js";
import { startProxyServer } from "../src/proxy.js";

function fakeProvider(added: Array<{ info: any; models: any[] }>, existing: Record<string, unknown> = {}) {
  return {
    async transform(
      cb: (editor: {
        get(id: string): unknown;
        add(input: { info: any; models: any[] }): void;
      }) => void,
    ) {
      cb({
        get: (id) => existing[id],
        add: (input) => added.push(input),
      });
    },
  };
}

const PROMPT_FILE = new URL("../prompt.md", import.meta.url);

describe("loadSystemPrompt", () => {
  test("loads the bundled prompt.md by default", () => {
    const { text, warning } = loadSystemPrompt(normalizeOptions({}));
    expect(warning).toBeUndefined();
    expect(text).toBe(readFileSync(PROMPT_FILE, "utf8").trim());
    expect(text.length).toBeGreaterThan(100);
  });

  test("inline systemPrompt overrides the file", () => {
    expect(loadSystemPrompt(normalizeOptions({ systemPrompt: "  custom prompt  " })).text).toBe("custom prompt");
  });

  test("false or null disables the system prompt", () => {
    expect(loadSystemPrompt(normalizeOptions({ systemPrompt: false })).text).toBe("");
    expect(loadSystemPrompt(normalizeOptions({ systemPromptFile: false })).text).toBe("");
    expect(loadSystemPrompt(normalizeOptions({ systemPromptFile: null })).text).toBe("");
  });

  test("reads a custom systemPromptFile and reports missing files", () => {
    const dir = mkdtempSync(path.join(tmpdir(), "jb-proxy-prompt-"));
    try {
      const file = path.join(dir, "p.md");
      writeFileSync(file, "  file prompt\n");
      expect(loadSystemPrompt(normalizeOptions({ systemPromptFile: file })).text).toBe("file prompt");
      const missing = loadSystemPrompt(normalizeOptions({ systemPromptFile: path.join(dir, "nope.md") }));
      expect(missing.text).toBe("");
      expect(missing.warning).toContain("system prompt file not found");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("resolveApiKey", () => {
  function fakeCtx(credential: string | undefined, options: { activeThrows?: boolean } = {}) {
    const calls: string[] = [];
    return {
      calls,
      integration: {
        connection: {
          async active(id: string) {
            calls.push("active:" + id);
            if (options.activeThrows) throw new Error("integration unavailable");
            return id === "vercel" && credential ? { type: "credential", id: "cred_1" } : null;
          },
          async resolve(_conn: unknown) {
            calls.push("resolve");
            return credential ? { type: "key", key: credential } : undefined;
          },
        },
      },
    };
  }

  test("options.apiKey wins over env and integration credentials", async () => {
    const ctx = fakeCtx("cred-key");
    const key = await resolveApiKey(ctx, normalizeOptions({ apiKey: "opt-key" }), { AI_GATEWAY_API_KEY: "env-key" });
    expect(key).toEqual({ key: "opt-key", source: "options.apiKey" });
    expect(ctx.calls).toEqual([]);
  });

  test("environment variables are checked in order", async () => {
    const ctx = fakeCtx("cred-key");
    const key = await resolveApiKey(ctx, normalizeOptions({}), { VERCEL_AI_GATEWAY_KEY: "env-2" });
    expect(key).toEqual({ key: "env-2", source: "env:VERCEL_AI_GATEWAY_KEY" });
    const custom = await resolveApiKey(ctx, normalizeOptions({ apiKeyEnv: ["CUSTOM_KEY"] }), { CUSTOM_KEY: "  ck  " });
    expect(custom).toEqual({ key: "ck", source: "env:CUSTOM_KEY" });
    expect(ctx.calls).toEqual([]);
  });

  test("falls back to the active OpenCode credential (default vercel)", async () => {
    const ctx = fakeCtx("cred-key");
    const key = await resolveApiKey(ctx, normalizeOptions({}), {});
    expect(key).toEqual({ key: "cred-key", source: "opencode:vercel" });
    expect(ctx.calls).toEqual(["active:vercel", "resolve"]);
  });

  test("credential: false disables integration lookup", async () => {
    const ctx = fakeCtx("cred-key");
    expect(await resolveApiKey(ctx, normalizeOptions({ credential: false }), {})).toBeNull();
    expect(ctx.calls).toEqual([]);
  });

  test("returns null when nothing is available, including integration errors", async () => {
    expect(await resolveApiKey(fakeCtx(undefined), normalizeOptions({}), {})).toBeNull();
    expect(await resolveApiKey(fakeCtx("cred-key", { activeThrows: true }), normalizeOptions({}), {})).toBeNull();
    expect(await resolveApiKey({}, normalizeOptions({ apiKeyEnv: [], credential: "vercel" }), {})).toBeNull();
  });

  test("logs non-key credentials without exposing values", async () => {
    const logs: string[] = [];
    const ctx = {
      integration: {
        connection: {
          async active() {
            return { type: "credential" };
          },
          async resolve() {
            return { type: "oauth", access: "secret-token" };
          },
        },
      },
    };
    const key = await resolveApiKey(ctx, normalizeOptions({}), {}, (l) => logs.push(l));
    expect(key).toBeNull();
    expect(logs.some((l) => l.includes("not an API key"))).toBe(true);
    expect(logs.join("\n")).not.toContain("secret-token");
  });
});

describe("registerProvider", () => {
  test("adds a separate openai-compatible provider pointing at the local proxy", async () => {
    const added: Array<{ info: any; models: any[] }> = [];
    const ctx = { provider: fakeProvider(added) };
    const options = normalizeOptions({});
    await registerProvider(ctx, options, { url: "http://127.0.0.1:43210/v1", token: "local-token" });
    expect(added.length).toBe(1);
    const { info, models } = added[0];
    expect(info.id).toBe("jb");
    expect(info.name).toBe("JB Proxy");
    expect(info.activation).toBe("enabled");
    expect(info.package).toBe("@opencode/ai/providers/openai-compatible");
    expect(info.settings).toEqual({
      baseURL: "http://127.0.0.1:43210/v1",
      apiKey: "local-token",
      headerTimeout: false,
      chunkTimeout: false,
    });
    expect(models.length).toBe(1);
    const model = models[0];
    expect(model.id).toBe("deepseek-v4.1-flash");
    expect(model.modelID).toBe("deepseek/deepseek-v4.1-flash");
    expect(model.providerID).toBe("jb");
    expect(model.name).toBe("DeepSeek V4.1 Flash (JB)");
    expect(model.compatibility).toEqual({ reasoningField: "reasoning_content" });
    expect(model.capabilities.tools).toBe(true);
    expect(model.limit).toEqual({ context: 1_048_576, output: 32_768 });
    expect(model.variants).toEqual([
      { id: "none", settings: { reasoningEffort: "none" } },
      { id: "low", settings: { reasoningEffort: "low" } },
      { id: "high", settings: { reasoningEffort: "high" } },
      { id: "max", settings: { reasoningEffort: "max" } },
    ]);
  });

  test("respects provider/model overrides, null upstream model and disabled variants", async () => {
    const added: Array<{ info: any; models: any[] }> = [];
    const ctx = { provider: fakeProvider(added) };
    await registerProvider(
      ctx,
      normalizeOptions({ providerID: "x", providerName: "X Proxy", modelID: "m1", model: null, reasoningEfforts: false }),
      { url: "http://127.0.0.1:1/v1", token: "t" },
    );
    expect(added[0].info.id).toBe("x");
    expect(added[0].info.name).toBe("X Proxy");
    expect(added[0].models[0].id).toBe("m1");
    expect(added[0].models[0].modelID).toBe("m1");
    expect(added[0].models[0].variants).toEqual([]);
  });

  test("fails clearly instead of overwriting an existing provider with the same id", async () => {
    const added: Array<{ info: any; models: any[] }> = [];
    const ctx = { provider: fakeProvider(added, { jb: { id: "jb", name: "Someone else's provider" } }) };
    await expect(
      registerProvider(ctx, normalizeOptions({}), { url: "http://127.0.0.1:43210/v1", token: "t" }),
    ).rejects.toThrow('provider id "jb" is already registered');
    expect(added.length).toBe(0);
  });
});

describe("plugin setup", () => {
  test("starts the proxy, registers the provider, logs without secrets, and cleans up", async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "jb-proxy-setup-"));
    const logFile = path.join(dir, "proxy.log");
    const added: Array<{ info: any; models: any[] }> = [];
    const ctx = {
      options: {
        apiKey: "upstream-secret-key",
        baseURL: "https://upstream.example.com/v1",
        logFile,
      },
      integration: {
        connection: {
          async active() {
            return null;
          },
          async resolve() {
            return undefined;
          },
        },
      },
      provider: fakeProvider(added),
    };
    try {
      const cleanup = await (plugin as any).setup(ctx);
      expect(typeof cleanup).toBe("function");
      expect(added.length).toBe(1);
      const baseURL: string = added[0].info.settings.baseURL;
      expect(baseURL).toMatch(/^http:\/\/127\.0\.0\.1:\d+\/v1$/);
      expect(added[0].info.settings.apiKey).not.toBe("upstream-secret-key");
      expect(added[0].info.settings.apiKey.length).toBeGreaterThan(20);

      // The loopback proxy is live and requires the generated token.
      const port = new URL(baseURL).port;
      const health = await fetch(`http://127.0.0.1:${port}/health`);
      expect(health.status).toBe(200);
      const denied = await fetch(baseURL + "/chat/completions", { method: "POST" });
      expect(denied.status).toBe(401);

      const log = readFileSync(logFile, "utf8");
      expect(log).toContain("[jb-proxy] listening on http://127.0.0.1:");
      expect(log).toContain("key=options.apiKey");
      expect(log).not.toContain("upstream-secret-key");
      await cleanup();
      await expect(fetch(`http://127.0.0.1:${port}/health`)).rejects.toThrow();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("missing API key still registers the model and logs a clear warning", async () => {
    const dir = mkdtempSync(path.join(tmpdir(), "jb-proxy-setup-"));
    const logFile = path.join(dir, "proxy.log");
    const added: Array<{ info: any; models: any[] }> = [];
    const ctx = {
      options: { apiKeyEnv: ["JB_TEST_NO_SUCH_KEY"], credential: false, logFile },
      integration: {
        connection: {
          async active() {
            return null;
          },
          async resolve() {
            return undefined;
          },
        },
      },
      provider: fakeProvider(added),
    };
    try {
      const cleanup = await (plugin as any).setup(ctx);
      expect(typeof cleanup).toBe("function");
      expect(added.length).toBe(1);
      const log = readFileSync(logFile, "utf8");
      expect(log).toContain("no upstream API key found");
      expect(log).toContain("key=missing");
      await cleanup();
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  test("config errors are logged and thrown", async () => {
    const ctx = { options: { baseURL: "http://not-loopback.example.com/v1" }, provider: {}, integration: {} };
    const original = console.error;
    const errors: string[] = [];
    console.error = (line?: unknown) => errors.push(String(line));
    try {
      await expect((plugin as any).setup(ctx)).rejects.toThrow("opencode-jb-proxy: baseURL must use https");
      expect(errors.join("\n")).toContain("config error");
    } finally {
      console.error = original;
    }
  });

  test("plugin id and proxy config defaults are exported consistently", () => {
    expect(PLUGIN_ID).toBe("opencode-jb-proxy");
    expect((plugin as any).id).toBe(PLUGIN_ID);
    expect(typeof (plugin as any).setup).toBe("function");
    const cfg = toProxyConfig(normalizeOptions({}));
    expect(cfg.baseURL).toBe("https://ai-gateway.vercel.sh/v1");
    expect(cfg.upstreamModel).toBe("deepseek/deepseek-v4.1-flash");
    // startProxyServer is exported for embedding the proxy outside the plugin
    expect(typeof startProxyServer).toBe("function");
  });
});
