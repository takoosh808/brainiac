// What the site may say about each brain area (ADR 0012). Only approved claims ship, and each one's quote must be in its source passage.
// The same normalisation is in pipeline/area_text.py; tests/fixtures/quotes.json runs against both.
const norm = (s) => s.normalize("NFKC").replace(/[\u2010-\u2015\u2212]/g, "-").replace(/[\u2018\u2019]/g, "'").replace(/[\u201c\u201d]/g, '"').replace(/\s+/g, " ").trim();
export const quoteIn = (quote, passage) => norm(quote).split(" ").length >= 8 && norm(passage).includes(norm(quote));

export function buildInfo(info, claims, sources, regions) {
  const out = {};
  for (const key of new Set(regions.map((r) => r.replace(/_[LR]$/, "")))) {
    const e = info?.[key], fail = (why) => { throw new Error(`${key}: ${why}`); };
    if (!e?.name) fail("region_info.yaml needs a name");
    if ((e.does || e.source) && !(e.does && e.source?.startsWith("https://"))) fail("an old entry needs both does and an https source");
    const approved = (claims[key] ?? []).filter((c) => c.status === "approved");
    if (e.unsourced && approved.length) fail("marked unsourced but has an approved claim");
    out[key] = {
      name: e.name, unsourced: Boolean(e.unsourced),
      claims: approved.map((c) => {
        const s = sources[c.source];
        const link = s?.kind === "link"; // a paper we cite but may not reproduce: the owner writes the sentence, and no text is stored
        if (!s || !s.url?.startsWith("https://") || !s.title || !s.authors || !s.year || !(link || s.license)) fail(`unknown or incomplete source "${c.source}"`);
        if (!["both", "L", "R"].includes(c.side)) fail(`side must be both, L or R, not "${c.side}"`);
        if (!c.text || (!link && (!c.quote || !quoteIn(c.quote, s.passage ?? "")))) fail(`quote is not in the passage of ${c.source}, or is under 8 words: ${c.quote}`);
        const { url, title, authors, year, doi } = s, license = link ? "linked only" : s.license;
        return { text: c.text, side: c.side, source: { url, title, authors, year, license, ...(doi && { doi }) } };
      }),
      // shortcut: legacy region_info shape, remove when B-24 closes
      ...(e.does && { legacy: { does: e.does, source: e.source } }),
    };
  }
  return out;
}
