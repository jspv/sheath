// Uses the CopilotKit example as a user does, in a headless browser, and prints one line for each
// check. browser.sh installs Playwright beside a copy of this file and starts the servers.
//
//   node browser.mjs scripted|live <the example's URL> <its notes file> <the EU revenue>

import { readFile } from "node:fs/promises";

import { chromium } from "playwright";

const [, , mode, url, notesFile, euRevenue] = process.argv;
const live = mode === "live";
const LIMIT_MS = live ? 300_000 : 30_000; // for each answer

const browser = await chromium.launch();
const page = await browser.newPage();
page.setDefaultTimeout(LIMIT_MS);
// Only the example itself: nothing typed here goes to anyone's telemetry.
await page.route(
  (to) => to.host !== new URL(url).host,
  (route) => route.abort(),
);
// Shown when a check fails.
const log = [];
page.on("console", (message) => log.push(message.text().split("\n")[0]));
page.on("pageerror", (error) => log.push(String(error)));

const ready = page.locator('[data-test-id="copilot-chat-ready"]');
const prompt = page.getByRole("region", { name: "Approval needed" });
const button = (name) => page.getByRole("button", { name, exact: true });

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function expect(what, got, wanted) {
  if (JSON.stringify(got) !== JSON.stringify(wanted)) {
    throw new Error(`${what}: got ${JSON.stringify(got)}, wanted ${JSON.stringify(wanted)}`);
  }
}

async function notes() {
  try {
    return (await readFile(notesFile, "utf8")).split("\n").slice(0, -1);
  } catch (error) {
    if (error.code === "ENOENT") return [];
    throw error;
  }
}

async function say(message) {
  await page.locator(".copilotKitInput textarea").fill(message);
  await page.keyboard.press("Enter");
  await page.locator(".copilotKitUserMessage", { hasText: message }).waitFor();
}

// The text of the replies to the last message so far.
async function replies() {
  const last = page.locator(".copilotKitUserMessage").last();
  const after = last.locator("xpath=following::*[contains(@class, 'copilotKitAssistantMessage')]");
  return (await after.allInnerTexts()).join("\n").trim();
}

// The same when the agent is done, has said more than `before`, and the user can see it: a closed
// sidebar is only moved out of the window.
async function answer(before = "") {
  const end = Date.now() + LIMIT_MS;
  while (Date.now() < end) {
    const text = await replies();
    if (text && text !== before && (await ready.isVisible())) {
      await sleep(500); // a sidebar that closes has moved by then
      const box = await ready.boundingBox();
      if (!box) continue; // the agent goes on
      if (box.x >= page.viewportSize().width) throw new Error("the chat is closed");
      return replies(); // the page may have shown more of the text since
    }
    await sleep(100);
  }
  throw new Error(`no answer after ${LIMIT_MS} ms`);
}

// Asks for a note and waits until the page asks for the user's approval, showing the call.
async function askForNote(note) {
  await say(
    live
      ? `Save this note with save_note, word for word: ${note}. If I say no, do not try again.`
      : `notes ${note}`,
  );
  await button("Approve").first().waitFor();
  const shown = await prompt.innerText();
  for (const part of ["save_note", note]) {
    if (!shown.includes(part)) throw new Error(`the prompt does not show ${part}: ${shown}`);
  }
}

const checks = {
  async "approve runs the tool"() {
    await askForNote("approved-note");
    expect("notes before the answer", await notes(), []);
    const before = await replies();
    await button("Approve").click();
    await answer(before);
    expect("notes", await notes(), ["approved-note"]);
  },

  async "reject does not run it"() {
    await askForNote("rejected-note");
    const before = await replies();
    await button("Reject").click();
    await answer(before);
    expect("notes", await notes(), ["approved-note"]);
    expect("prompts left", await prompt.count(), 0);
  },
};

if (live) {
  checks["the EU revenue is right"] = async () => {
    await say("What was total EU revenue in 2025, excluding invalid rows?");
    const text = await answer();
    const found = [...text.matchAll(/(\d[\d,]*(?:\.\d+)?)(?:\s*(k|thousand|m|million)\b)?/gi)].map(
      ([, digits, unit]) =>
        Number(digits.replaceAll(",", "")) * (!unit ? 1 : /^[kt]/i.test(unit) ? 1e3 : 1e6),
    );
    if (!found.some((n) => Math.abs(n - euRevenue) <= 0.005 * euRevenue)) {
      throw new Error(`wanted about ${euRevenue}`);
    }
  };
} else {
  checks["two calls at once are answered together"] = async () => {
    await say("notes first second");
    await button("Approve").nth(1).waitFor();
    await button("Approve").first().click();
    await sleep(500);
    expect("notes after one answer", await notes(), ["approved-note"]);
    await button("Reject").last().click();
    await answer();
    expect("notes", await notes(), ["approved-note", "first"]);
  };

  checks["the prompt shows hidden characters"] = async () => {
    // The framework sends an infinite number as null; another server may send it as written.
    const api = "**/api/copilotkit";
    await page.route(api, async (route) => {
      const response = await route.fetch();
      const body = (await response.text()).replaceAll('"huger":"1e400"', '"huger":1e400');
      await route.fulfill({ response, body });
    });
    await say("hidden");
    await button("Approve").waitFor();
    await page.unroute(api);
    const shown = await prompt.innerText();
    const codes = ["202e", "2066", "200b", "2028", "85", "3164", "fe0f", "a0", "2800", "e0041",
      "16fe4", "1d159", "fffc"];
    const escaped = [...codes, ...Array(9).fill("20")].map((code) => `\\u{${code}}`).join("");
    if (!shown.includes(`"a${escaped}end"`)) throw new Error(`shown: ${JSON.stringify(shown)}`);
    // JavaScript has already rounded it.
    if (/\d{15}/.test(shown)) throw new Error(`a rounded number is shown: ${shown}`);
    const inexact = "a number that can't be shown exactly";
    for (const line of [`"big": "(${inexact})`, `"huge": "(null, or ${inexact})`, `"huger": "(${inexact})`]) {
      if (!shown.includes(line)) throw new Error(`not shown: ${line}: ${shown}`);
    }
    await button("Reject").click();
    await answer();
  };

  checks["a call without details can only be rejected"] = async () => {
    const api = "**/api/copilotkit";
    await page.route(api, async (route) => {
      const response = await route.fetch();
      const body = (await response.text())
        .replaceAll('"function_call":', '"other":')
        .replaceAll("Approve running", "Approve \\u202erunning");
      await route.fulfill({ response, body });
    });
    await say("notes unknown");
    await button("Reject").waitFor();
    await page.unroute(api);
    const shown = await prompt.innerText();
    if (!shown.includes("Approve \\u{202e}running save_note")) throw new Error(`shown: ${shown}`);
    expect("Approve buttons", await button("Approve").count(), 0);
    await button("Reject").click();
    await answer();
    expect("notes", await notes(), ["approved-note", "first"]);
  };
}

const openedAt = Date.now();
let connectedAt = 0;
page.on("requestfinished", (request) => {
  if (request.postData()?.includes('"agent/connect"')) connectedAt = Date.now();
});

let failed = false;
try {
  await page.goto(url);
  await ready.waitFor();
  // The page can lose a message sent while the chat still connects (it does so more than once).
  while (!connectedAt || Date.now() - connectedAt < 1000) {
    if (Date.now() - openedAt > 30_000) throw new Error("the chat does not connect");
    await sleep(100);
  }
  for (const [name, check] of Object.entries(checks)) {
    try {
      await check();
      console.log(`ok   ${name}`);
    } catch (error) {
      throw new Error(`${name}: ${error.message}\nreplies: ${await replies()}`);
    }
  }
} catch (error) {
  failed = true;
  console.log(["FAIL " + error.message, ...log].join("\n       "));
}
await browser.close();
process.exit(failed ? 1 : 0);
