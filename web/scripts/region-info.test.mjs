import fs from "node:fs";
import { expect, test } from "vitest";
import { buildInfo, quoteIn } from "./region-info.mjs";

const passage = "The pre-central gyrus contains the primary motor cortex, which is important for voluntary movement of the body.";
const quote = "contains the primary motor cortex, which is important for voluntary movement";
const sources = { s1: { url: "https://example.org/a", title: "T", authors: "A", year: "2020", license: "cc by", passage } };
const legacy = { name: "Motor area", does: "Moves.", source: "https://example.org/old" };
const claim = { text: "Helps with movement.", side: "both", source: "s1", quote, status: "approved" };
const run = (info, claims) => buildInfo(info, claims, sources, ["Precentral_L", "Precentral_R"]);

test("shared quote cases (same fixture as the Python check)", () => {
  for (const c of JSON.parse(fs.readFileSync(new URL("../../tests/fixtures/quotes.json", import.meta.url), "utf8")))
    expect(quoteIn(c.quote, c.passage), c.why).toBe(c.ok);
});
test("an old entry ships unchanged", () => {
  expect(run({ Precentral: legacy }, {}).Precentral.legacy).toEqual({ does: "Moves.", source: legacy.source });
});
test("pending claims never ship, and do not fail the build", () => {
  expect(run({ Precentral: { name: "Motor area" } }, { Precentral: [{ ...claim, status: "pending" }] }).Precentral.claims).toEqual([]);
});
test("an approved claim ships with its source", () => {
  expect(run({ Precentral: legacy }, { Precentral: [claim] }).Precentral.claims).toEqual([{ text: claim.text, side: "both", source: { url: "https://example.org/a", title: "T", authors: "A", year: "2020", license: "cc by" } }]);
});
test("an approved claim whose quote is not in its passage fails", () => {
  expect(() => run({ Precentral: legacy }, { Precentral: [{ ...claim, quote: "this sentence was never written by any of the paper authors" }] })).toThrow(/quote/);
});
test("an approved claim with an unknown source or side fails", () => {
  expect(() => run({ Precentral: legacy }, { Precentral: [{ ...claim, source: "nope" }] })).toThrow(/source/);
  expect(() => run({ Precentral: legacy }, { Precentral: [{ ...claim, side: "up" }] })).toThrow(/side/);
});
test("a hand-written claim may cite a link-only source, without a quote", () => {
  const link = { s2: { kind: "link", url: "https://doi.org/10.1/x", title: "T", authors: "A", year: "1996" } };
  const c = { text: "May help with speech.", side: "both", source: "s2", status: "approved" };
  expect(buildInfo({ Precentral: legacy }, { Precentral: [c] }, link, ["Precentral_L"]).Precentral.claims[0].source.license).toBe("linked only");
  expect(() => run({ Precentral: legacy }, { Precentral: [{ ...c, source: "s1" }] })).toThrow(/quote/);
});
test("unsourced with an approved claim fails", () => {
  expect(() => run({ Precentral: { name: "Motor area", unsourced: true } }, { Precentral: [claim] })).toThrow(/unsourced/);
});
test("a missing area or a broken old entry fails", () => {
  expect(() => run({}, {})).toThrow(/Precentral/);
  expect(() => run({ Precentral: { name: "Motor area", does: "Moves." } }, {})).toThrow(/Precentral/);
});
