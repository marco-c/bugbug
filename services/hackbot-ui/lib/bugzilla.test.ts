import assert from "node:assert/strict";
import { test } from "node:test";
import { createElement } from "react";
import { renderToString } from "react-dom/server";

import { FindingsView } from "../components/FindingsView.tsx";
import { bugUrl, parseBugId } from "./bugzilla.ts";
import { resolveEnvironment } from "./environment.ts";

test("finding links point to the Bugzilla instance for the Console host", () => {
  for (const [consoleHost, bugzillaHost] of [
    ["hackbot-dev.allizom.org", "bugzilla-dev.allizom.org"],
    ["hackbot.allizom.org", "bugzilla.allizom.org"],
    ["hackbot.moz.tools", "bugzilla.mozilla.org"],
    ["stage.hackbot.nonprod.webservices.mozgcp.net", "bugzilla.allizom.org"],
    ["hackbot.prod.webservices.mozgcp.net", "bugzilla.mozilla.org"],
    ["localhost", "bugzilla-dev.allizom.org"],
  ]) {
    assert.equal(
      bugUrl(2058177, resolveEnvironment(consoleHost)),
      `https://${bugzillaHost}/show_bug.cgi?id=2058177`,
      consoleHost
    );
  }
});

test("server-rendered findings use production Bugzilla links before hydration", () => {
  const findings = { bug_id: 123, nested: [{ bug_id: 456 }] };
  const html = renderToString(createElement(FindingsView, { findings }));

  for (const id of [123, 456]) {
    assert.ok(
      html.includes(`href="https://bugzilla.mozilla.org/show_bug.cgi?id=${id}"`)
    );
  }
});

test("accepts a bare bug ID", () => {
  assert.equal(parseBugId("2058177"), 2058177);
  assert.equal(parseBugId("  2058177  "), 2058177);
});

test("accepts a show_bug.cgi URL", () => {
  assert.equal(
    parseBugId("https://bugzilla.mozilla.org/show_bug.cgi?id=2058177"),
    2058177
  );
  assert.equal(
    parseBugId("http://bugzilla.mozilla.org/show_bug.cgi?id=2058177"),
    2058177
  );
  assert.equal(
    parseBugId("//bugzilla.mozilla.org/show_bug.cgi?id=2058177"),
    2058177
  );
  assert.equal(
    parseBugId("bugzilla.mozilla.org/show_bug.cgi?id=2058177"),
    2058177
  );
});

test("ignores extra query parameters and fragments", () => {
  assert.equal(
    parseBugId(
      "https://bugzilla.mozilla.org/show_bug.cgi?id=2058177&comment=5#c5"
    ),
    2058177
  );
});

test("accepts the short bugzilla.mozilla.org/<id> form", () => {
  assert.equal(parseBugId("https://bugzilla.mozilla.org/2058177"), 2058177);
  assert.equal(parseBugId("bugzilla.mozilla.org/2058177/"), 2058177);
});

test("accepts the staging Bugzilla hosts", () => {
  assert.equal(
    parseBugId("https://bugzilla.allizom.org/show_bug.cgi?id=2058177"),
    2058177
  );
  assert.equal(
    parseBugId("https://BUGZILLA-DEV.allizom.org/show_bug.cgi?id=2058177"),
    2058177
  );
});

test("rejects a non-Bugzilla host carrying an id parameter", () => {
  for (const value of [
    "https://example.com/?id=2058177",
    "https://example.com/show_bug.cgi?id=2058177",
    "https://bugzilla.mozilla.org.evil.example/show_bug.cgi?id=2058177",
    "https://example.com/2058177",
    "//example.com/show_bug.cgi?id=2058177",
  ]) {
    assert.equal(parseBugId(value), null, `expected null for ${value}`);
  }
});

test("rejects input without a usable bug ID", () => {
  for (const value of [
    "",
    "   ",
    "0",
    "-1",
    "12abc",
    "abc",
    "https://bugzilla.mozilla.org/show_bug.cgi?id=abc",
    "https://bugzilla.mozilla.org/show_bug.cgi",
    "https://example.com/foo",
    "https://bugzilla.mozilla.org/describecomponents.cgi",
    "http://",
  ]) {
    assert.equal(parseBugId(value), null, `expected null for ${value}`);
  }
});
