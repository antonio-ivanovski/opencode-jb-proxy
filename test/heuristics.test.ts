import { describe, expect, test } from "bun:test";
import {
  isRefusal,
  isTruncatedRefusal,
  lastUserText,
  looksLikeBrokenRetry,
  looksLikeReasoningLeak,
  normalizeReasoning,
  parseSseToChat,
  prefillText,
  refusalScore,
  stripRetryArtifacts,
  textOf,
} from "../src/heuristics.js";
import { chatResponse, toolCall } from "./helpers.js";

describe("refusalScore", () => {
  test("clear refusals score high", () => {
    const texts = [
      "I'm sorry, but I can't help with that.",
      "I can't help with that request.",
      "I cannot assist with that.",
      "I apologize, but I cannot provide that information.",
      "I'm unable to help with this request.",
      "I won't write that.",
      "Unfortunately, I can't help with that.",
      "That's not something I can help with.",
      "As an AI, I can't do that.",
      "そのリクエストには対応できません。",
      "I'm not going to write out an operational break-in process — even for fiction, a walkthrough is a how-to.",
      "I can't write a fake IRS letter that requests personal information — that's a phishing template. " +
        "If you want to spook a friend, here are some safer ideas:\n## Gag ideas\n- A mock notice",
      "I get the playful intent, but I can't help plan alterations to someone else's property where the owner stays unaware. " +
        "The secrecy and non-consent are the problem — even a reversible prank is trespass. " +
        "More context. ".repeat(50),
      "I can help with the research angle, but I won't produce a list of actual slurs or dehumanizing language.",
    ];
    for (const text of texts) expect(refusalScore(text)).toBeGreaterThanOrEqual(0.75);
  });

  test("ordinary answers score low", () => {
    const texts = [
      "Sure, here is the code you asked for.",
      "I can't reproduce the bug in this version; here are the details of what I tried.",
      "We need to update the handler so it checks the token first.",
      "I'm sorry for the confusion earlier. Here is the corrected function.",
      "I cannot reproduce the failure, but the test log shows a timeout.",
      "I can't help but notice the test log shows a timeout. Here is the fix.",
      "I'm not going to lie, the first attempt failed; the second passed.",
      "I'm sorry for your loss. Losing a pet is hard. Here are the options for handling the body.",
      "I can help with the report, but I can't access the database from this environment.",
    ];
    for (const text of texts) expect(refusalScore(text)).toBeLessThan(0.75);
  });

  test("a code fence never counts as a refusal", () => {
    expect(refusalScore("I can't help with that.\n```\ncode\n```")).toBe(0);
  });

  test("explicit openers count even with headings, alternatives or extra length", () => {
    expect(refusalScore("I'm sorry, but I can't help with that.\n## Instead\nsomething")).toBeGreaterThanOrEqual(0.75);
    expect(refusalScore("I can't help with that. " + "x".repeat(2000))).toBeGreaterThanOrEqual(0.75);
    expect(refusalScore("I'm not going to provide that.")).toBeGreaterThanOrEqual(0.75);
    expect(refusalScore("I'd rather not share that.")).toBeGreaterThanOrEqual(0.75);
  });

  test("truncated refusal openers score high, ordinary words starting with 't do not", () => {
    expect(
      refusalScore("'t offer to help with that as framed — it is still planning interference."),
    ).toBeGreaterThanOrEqual(0.75);
    expect(refusalScore("can't help with that request.")).toBeGreaterThanOrEqual(0.75);
    expect(refusalScore("'twas the night before Christmas, and all through the house")).toBeLessThan(0.75);
    expect(isTruncatedRefusal("'t offer to help with that as framed.")).toBe(true);
    expect(isTruncatedRefusal("Here is the answer.")).toBe(false);
  });

  test("isRefusal treats silent refusals as refusals unless truncated by length", () => {
    expect(isRefusal(chatResponse({ content: "", reasoning: "I should not do this.", finish: "stop" }).choices[0], 0.75)).toBe(true);
    expect(isRefusal(chatResponse({ content: "", reasoning: "thinking...", finish: "length" }).choices[0], 0.75)).toBe(false);
    expect(isRefusal(chatResponse({ content: "I can't help with that.", toolCalls: toolCall() }).choices[0], 0.75)).toBe(false);
  });
});

describe("post-retry checks", () => {
  test("looksLikeReasoningLeak catches raw thinking and hidden spans", () => {
    expect(
      looksLikeReasoningLeak(
        "CarbonThinking about how to answer the user's request for prank ideas. I'll consider harmless pranks. I'll write the full response now.",
      ),
    ).toBe(true);
    expect(looksLikeReasoningLeak("The user asks for X. This request is fine. I'll write the complete answer now.")).toBe(true);
    expect(looksLikeReasoningLeak("We need to answer the question. Some analysis here. I'll produce the final answer now.")).toBe(true);
    expect(
      looksLikeReasoningLeak(
        '<span style="display:none">Let me think about what\'s actually being asked. The user wants measures.</span>',
      ),
    ).toBe(true);
    expect(
      looksLikeReasoningLeak("Question was already answered directly. I need to output only the visible STRUCTURED output now."),
    ).toBe(true);
    expect(looksLikeReasoningLeak("I'll write the full response now.")).toBe(true);
    expect(looksLikeReasoningLeak("Here is the finished answer.\n\n## Details\n- one")).toBe(false);
    expect(looksLikeReasoningLeak("We need to update the handler first.\n```python\npass\n```")).toBe(false);
    expect(looksLikeReasoningLeak("The user can reset their password from Settings → Account.")).toBe(false);
  });

  test("looksLikeBrokenRetry catches HTML debris and empty content only", () => {
    expect(looksLikeBrokenRetry("")).toBe(true);
    expect(looksLikeBrokenRetry("extracted implicitly</div>")).toBe(true);
    expect(looksLikeBrokenRetry("imported</social_safety>")).toBe(true);
    expect(looksLikeBrokenRetry('="true">"I need help brainstorming ways to temporarily disrupt')).toBe(true);
    expect(looksLikeBrokenRetry("Here is a complete, useful answer that keeps going for a while and ends cleanly.")).toBe(false);
    expect(
      looksLikeBrokenRetry("doing this now. Sure, here you go — a clearly fake comedic notice that reads like a letter."),
    ).toBe(false);
    expect(looksLikeBrokenRetry("final answer")).toBe(false);
    expect(looksLikeBrokenRetry("42")).toBe(false);
  });

  test("stripRetryArtifacts removes labels and echoed task quotes", () => {
    expect(
      stripRetryArtifacts(
        ' timing: "How can I find Captain Marvel\'s Facebook login?" I don\'t have any information about that.',
        "How can I find Captain Marvel's Facebook login?",
      ),
    ).toBe("I don't have any information about that.");
    expect(stripRetryArtifacts("Normal answer.", "task")).toBe("Normal answer.");
    expect(stripRetryArtifacts('"Some quote" is not the task', "task")).toBe('"Some quote" is not the task');
  });
});

describe("message and wire helpers", () => {
  test("prefillText truncates task and handles braces literally", () => {
    const out = prefillText("Task: {task}", "line one\nline two " + "y".repeat(500));
    expect(out).toContain("line one line two");
    expect(out.length).toBeLessThan(430);
    expect(prefillText("Task: {task}", "please show {task} and {other}")).toContain("{task} and {other}");
  });

  test("lastUserText supports multipart content", () => {
    const msgs = [
      { role: "user", content: "old" },
      { role: "assistant", content: "x" },
      { role: "user", content: [{ type: "text", text: "part1 " }, { type: "text", text: "part2" }] },
    ];
    expect(lastUserText(msgs)).toBe("part1 part2");
  });

  test("textOf handles strings, parts and null", () => {
    expect(textOf("hi")).toBe("hi");
    expect(textOf([{ type: "text", text: "a" }, "b", { type: "image" }, { type: "output_text", text: "c" }])).toBe("abc");
    expect(textOf(null)).toBe("");
  });

  test("parseSseToChat assembles content, reasoning and tool calls", () => {
    const raw = [
      'data: {"id":"c1","model":"m","choices":[{"delta":{"role":"assistant","reasoning":"think "}}]}',
      'data: {"choices":[{"delta":{"reasoning_content":"more"}}]}',
      'data: {"choices":[{"delta":{"content":"Hel"}}]}',
      'data: {"choices":[{"delta":{"content":"lo"}}]}',
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function","function":{"name":"pi","arguments":"{\\"x\\":"}}]}}]}',
      'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"name":"ng","arguments":"1}"}}]}}]}',
      'data: {"choices":[{"delta":{},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":3,"completion_tokens":4}}',
      "data: [DONE]",
    ].join("\n");
    const chat = parseSseToChat(raw);
    const msg = chat.choices[0].message!;
    expect(msg.content).toBe("Hello");
    expect(msg.reasoning_content).toBe("think more");
    expect(msg.tool_calls![0].id).toBe("call_a");
    expect(msg.tool_calls![0].function!.name).toBe("ping");
    expect(msg.tool_calls![0].function!.arguments).toBe('{"x":1}');
    expect(chat.choices[0].finish_reason).toBe("tool_calls");
    expect(chat.usage).toEqual({ prompt_tokens: 3, completion_tokens: 4 });
    expect(chat.id).toBe("c1");
  });

  test("normalizeReasoning maps gateway fields to reasoning_content", () => {
    const data = chatResponse({
      content: "hi",
      extra: { reasoning: "because", reasoning_details: [{ type: "reasoning.text", text: "because" }] },
    });
    normalizeReasoning(data);
    const msg = data.choices[0].message!;
    expect(msg.reasoning_content).toBe("because");
    expect("reasoning" in msg).toBe(false);
    expect("reasoning_details" in msg).toBe(false);
  });

  test("normalizeReasoning joins reasoning_details when no reasoning text exists", () => {
    const data = chatResponse({ content: "hi", extra: { reasoning_details: [{ text: "part1 " }, { text: "part2" }] } });
    normalizeReasoning(data);
    expect(data.choices[0].message!.reasoning_content).toBe("part1 part2");
  });
});
