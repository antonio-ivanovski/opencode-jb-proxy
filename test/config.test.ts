import { describe, expect, test } from "bun:test";
import {
  ConfigError,
  DEFAULT_BASE_URL,
  DEFAULT_CONTEXT_LIMIT,
  DEFAULT_LOG_FILE,
  DEFAULT_MODEL_ID,
  DEFAULT_MODEL_NAME,
  DEFAULT_OUTPUT_LIMIT,
  DEFAULT_PROVIDER_ID,
  DEFAULT_RETRY_STRATEGIES,
  DEFAULT_UPSTREAM_MODEL,
  normalizeOptions,
  normalizeBaseURL,
  toProxyConfig,
} from "../src/config.js";

describe("normalizeOptions defaults", () => {
  test("zero-config defaults target Vercel DeepSeek with the jb provider", () => {
    const o = normalizeOptions({});
    expect(o.providerID).toBe(DEFAULT_PROVIDER_ID);
    expect(o.providerName).toBe("JB Proxy");
    expect(o.modelID).toBe(DEFAULT_MODEL_ID);
    expect(o.modelName).toBe(DEFAULT_MODEL_NAME);
    expect(o.baseURL).toBe(DEFAULT_BASE_URL);
    expect(o.upstreamModel).toBe(DEFAULT_UPSTREAM_MODEL);
    expect(o.retryStrategies).toEqual(DEFAULT_RETRY_STRATEGIES);
    expect(o.maxRetries).toBe(3);
    expect(o.refusalThreshold).toBe(0.75);
    expect(o.timeoutMs).toBe(600_000);
    expect(o.maxBodyBytes).toBe(32 * 1024 * 1024);
    expect(o.contextLimit).toBe(DEFAULT_CONTEXT_LIMIT);
    expect(o.outputLimit).toBe(DEFAULT_OUTPUT_LIMIT);
    expect(o.reasoningEfforts).toEqual(["none", "low", "high", "max"]);
    expect(o.apiKey).toBeUndefined();
    expect(o.apiKeyEnv).toEqual(["AI_GATEWAY_API_KEY", "VERCEL_AI_GATEWAY_KEY"]);
    expect(o.credential).toBe("vercel");
    expect(o.systemPrompt).toBeUndefined();
    expect(o.systemPromptFile).toBeUndefined();
    expect(o.log).toBe(true);
    expect(o.logFile).toBe(DEFAULT_LOG_FILE);
    expect(o.headers).toEqual({});
    expect(o.citeFirst).toBe(false);
  });

  test("defaults are not shared references", () => {
    const a = normalizeOptions({});
    const b = normalizeOptions({});
    a.retryStrategies.push("user_nudge");
    a.headers["x-a"] = "1";
    a.prefills.push("extra");
    expect(b.retryStrategies).toEqual(DEFAULT_RETRY_STRATEGIES);
    expect(b.headers).toEqual({});
    expect(b.prefills).not.toContain("extra");
  });
});

describe("normalizeBaseURL", () => {
  test("accepts https and loopback http, trims trailing slashes", () => {
    expect(normalizeBaseURL("https://ai-gateway.vercel.sh/v1/")).toBe("https://ai-gateway.vercel.sh/v1");
    expect(normalizeBaseURL("http://127.0.0.1:8080/v1")).toBe("http://127.0.0.1:8080/v1");
    expect(normalizeBaseURL("http://localhost:8080/v1")).toBe("http://localhost:8080/v1");
  });

  test("rejects non-loopback http, other schemes, malformed URLs and embedded credentials", () => {
    for (const url of [
      "http://example.com/v1",
      "ftp://example.com/v1",
      "not a url",
      "https://user:pass@example.com/v1",
      "https://gateway.example.com/v1?api_key=SECRET",
      "https://gateway.example.com/v1#frag",
    ]) {
      expect(() => normalizeBaseURL(url)).toThrow(ConfigError);
    }
  });
});

describe("normalizeOptions validation and overrides", () => {
  test("derives a model id from a custom upstream model", () => {
    const o = normalizeOptions({ baseURL: "https://api.example.com/v1", model: "meta/llama-4" });
    expect(o.upstreamModel).toBe("meta/llama-4");
    expect(o.modelID).toBe("llama-4");
    expect(o.modelName).toBe("llama-4 (JB)");
  });

  test("explicit provider, model and name overrides win", () => {
    const o = normalizeOptions({ providerID: "my-jb", modelID: "custom", modelName: "Custom (JB)", model: "x/y" });
    expect(o.providerID).toBe("my-jb");
    expect(o.modelID).toBe("custom");
    expect(o.modelName).toBe("Custom (JB)");
    expect(o.upstreamModel).toBe("x/y");
  });

  test("rejects a derived model id containing unsafe characters", () => {
    expect(() => normalizeOptions({ model: "org/model with spaces" })).toThrow(ConfigError);
    expect(normalizeOptions({ model: "org/model with spaces", modelID: "safe-id" }).modelID).toBe("safe-id");
  });

  test("rejects explicit provider, model and variant ids that would break model references", () => {
    for (const options of [
      { providerID: "bad/id" },
      { providerID: "bad id" },
      { modelID: "a/b" },
      { modelID: "a#b" },
      { model: "org/model with spaces" },
      { reasoningEfforts: ["#low" as unknown as string] },
      { reasoningEfforts: ["low effort"] },
    ]) {
      expect(() => normalizeOptions(options)).toThrow(ConfigError);
    }
    // Characters that are valid in OpenCode references remain allowed.
    expect(normalizeOptions({ providerID: "my.jb-proxy:v2", modelID: "llama-4@latest" }).modelID).toBe("llama-4@latest");
  });

  test("model: null forwards the client's model", () => {
    const o = normalizeOptions({ model: null });
    expect(o.upstreamModel).toBeNull();
    expect(o.modelID).toBe(DEFAULT_MODEL_ID);
  });

  test("clamps and validates numeric options", () => {
    expect(normalizeOptions({ maxRetries: -3 }).maxRetries).toBe(0);
    expect(normalizeOptions({ maxRetries: 2.9 }).maxRetries).toBe(2);
    expect(normalizeOptions({ timeout: 0 }).timeoutMs).toBe(1000);
    expect(normalizeOptions({ maxBodyBytes: 1 }).maxBodyBytes).toBe(1024);
    expect(() => normalizeOptions({ maxRetries: "abc" })).toThrow(ConfigError);
    expect(() => normalizeOptions({ timeout: Infinity })).toThrow(ConfigError);
    expect(() => normalizeOptions({ refusalThreshold: 1.5 })).toThrow(ConfigError);
    expect(() => normalizeOptions({ refusalThreshold: -0.1 })).toThrow(ConfigError);
  });

  test("headers are stringified and must be an object", () => {
    expect(normalizeOptions({ headers: { "x-num": 3 as unknown as string } }).headers).toEqual({ "x-num": "3" });
    expect(() => normalizeOptions({ headers: ["a"] })).toThrow(ConfigError);
  });

  test("lists are filtered and fall back when empty", () => {
    const o = normalizeOptions({
      retryStrategies: ["user_nudge", "", 5 as unknown as string],
      prefills: ["", "  ", "ok {task}"],
      reasoningEfforts: ["low", "", 3 as unknown as string],
      apiKeyEnv: ["A", "", 1 as unknown as string],
    });
    expect(o.retryStrategies).toEqual(["user_nudge"]);
    expect(o.prefills).toEqual(["ok {task}"]);
    expect(o.reasoningEfforts).toEqual(["low"]);
    expect(o.apiKeyEnv).toEqual(["A"]);
    expect(normalizeOptions({ retryStrategies: [] }).retryStrategies).toEqual(DEFAULT_RETRY_STRATEGIES);
    expect(normalizeOptions({ reasoningEfforts: false }).reasoningEfforts).toEqual([]);
  });

  test("trims keys, resolves env lists, credential and prompt overrides", () => {
    const o = normalizeOptions({
      apiKey: "  sk-test  ",
      apiKeyEnv: "MY_KEY",
      credential: false,
      systemPrompt: "  inline prompt  ",
      systemPromptFile: "~/prompt.md",
      log: false,
      logFile: false,
      citeFirst: true,
    });
    expect(o.apiKey).toBe("sk-test");
    expect(o.apiKeyEnv).toEqual(["MY_KEY"]);
    expect(o.credential).toBe(false);
    expect(o.systemPrompt).toBe("  inline prompt  ");
    expect(o.systemPromptFile).toBe("~/prompt.md");
    expect(o.log).toBe(false);
    expect(o.logFile).toBe(false);
    expect(o.citeFirst).toBe(true);
    expect(normalizeOptions({ credential: "openrouter" }).credential).toBe("openrouter");
    expect(normalizeOptions({ systemPrompt: false }).systemPrompt).toBe(false);
    expect(normalizeOptions({ systemPrompt: "   " }).systemPrompt).toBe(false);
    expect(normalizeOptions({ systemPromptFile: null }).systemPromptFile).toBeNull();
    expect(normalizeOptions({ logFile: "~/x.log" }).logFile).toBe("~/x.log");
  });

  test("toProxyConfig copies only runtime fields", () => {
    const o = normalizeOptions({
      baseURL: "https://api.example.com/v1",
      model: "fixed",
      headers: { a: "b" },
      maxRetries: 1,
      retryStrategies: ["user_nudge"],
      systemReminder: "R1",
      systemReminderStrong: "R2",
      userNudge: "N",
      contentPrefill: "C",
      prefills: ["P {task}"],
      citeFirst: true,
      maxBodyBytes: 2048,
      timeout: 5,
    });
    const cfg = toProxyConfig(o);
    expect(cfg).toEqual({
      baseURL: "https://api.example.com/v1",
      upstreamModel: "fixed",
      headers: { a: "b" },
      timeoutMs: 5000,
      maxRetries: 1,
      refusalThreshold: 0.75,
      retryStrategies: ["user_nudge"],
      systemReminder: "R1",
      systemReminderStrong: "R2",
      userNudge: "N",
      contentPrefill: "C",
      prefills: ["P {task}"],
      citeFirst: true,
      maxBodyBytes: 2048,
    });
    cfg.retryStrategies.push("x");
    expect(o.retryStrategies).toEqual(["user_nudge"]);
  });
});
