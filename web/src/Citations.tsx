import type { Citation, PresetFull, PresetsFile, ProbeTable, RegionInfo } from "./data";

const Cite = ({ c }: { c: Citation }) => (
  <li>
    <span className="tagk">{c.kind}</span>{c.text}
    {c.doi && <> <a href={`https://doi.org/${c.doi}`} target="_blank" rel="noreferrer">doi:{c.doi}</a></>}
    {c.note && <span className="note">{c.note}</span>}
  </li>
);
const List = ({ items }: { items: string[] }) => <ul>{items.map((s, i) => <li key={i}>{s}</li>)}</ul>;

/** The science text comes from content/presets.yaml and content/region_info.yaml. */
export default function Citations({ presets, preset, info, table }: { presets: PresetsFile; preset: PresetFull; info: RegionInfo; table: ProbeTable | null }) {
  const tms = preset.stimulation?.tms;
  const cells = table?.steps.flatMap((s) => Object.values(s)) ?? [], count = (k: string) => cells.filter((c) => c.status === k).length;
  return (
    <main className="page">
      <h1>Sources and simplifications</h1>
      <p>Every result on this site comes from a simulation. This page lists what it is built from, what we simplified, and what it leaves out.</p>
      <h2>The brain model</h2>
      <ul>{(presets.baseline.citations ?? []).map((c, i) => <Cite key={i} c={c} />)}</ul>
      <h2>{preset.name}</h2>
      <p>{preset.description}</p>
      <ul>{preset.citations.map((c, i) => <Cite key={i} c={c} />)}</ul>
      <h2>Magnetic pulses</h2>
      {tms && <><ul>{tms.citations.map((c, i) => <Cite key={i} c={c} />)}</ul><h2>What we simplified in the pulses</h2><List items={tms.simplifications} /></>}
      {table && <>
        <h2>The magnetic probe on other areas</h2>
        <p>We ran the same pulses in all 80 areas at all 6 severity settings, with a pass or fail test written down before the runs. Of {cells.length} combinations of area and setting, {count("responds")} showed a response that held up on fresh runs, {count("no_reliable_response")} showed no reliable response and {count("unstable")} did not behave reliably.</p>
        <p><b>A simulation, not a person.</b> It does not diagnose, predict what happens to anyone, or give medical advice.</p>
        <p>Most areas respond because the pulse puts current directly into them. This count says nothing about which brain areas respond to real magnetic stimulation. The ones that did not pass are scattered and change from one severity setting to the next, so some are probably chance failures of the test.</p>
      </>}
      <h2>What we simplified in ALS</h2>
      <List items={preset.simplifications} />
      <h2>What the model leaves out</h2>
      <p>{preset.caveat}</p>
      <h2>What we expect the model to show</h2>
      <p>{preset.expected_signature.text}</p>
      <h2>What each brain area does</h2>
      <p>The short descriptions you see when you select an area are our plain-language summaries of these pages. Most areas do more than one thing, and for some the function is still unknown.</p>
      <ul>
        {[...new Map(Object.values(info).flatMap((x) => x.claims.map((c) => [c.source.url, c.source] as const))).values()].map((s) => <li key={s.url}>{s.authors} ({s.year}). <a href={s.url} target="_blank" rel="noreferrer">{s.title}</a>{s.doi ? ` doi:${s.doi}.` : ""} License: {s.license}.</li>)}
        {[...new Set(Object.values(info).flatMap((x) => (x.legacy && !["L", "R"].every((h) => x.claims.some((c) => c.side === "both" || c.side === h)) ? [x.legacy.source] : [])))].map((u) => <li key={u}><a href={u} target="_blank" rel="noreferrer">{decodeURIComponent(u.replace("https://", ""))}</a></li>)}
      </ul>
      <h2>Brain shapes and software</h2>
      <ul>
        <li>The 3D shapes are drawn from the AAL2 atlas: Rolls ET, Joliot M, Tzourio-Mazoyer N. NeuroImage 2015 (<a href="https://doi.org/10.1016/j.neuroimage.2015.07.075" target="_blank" rel="noreferrer">doi:10.1016/j.neuroimage.2015.07.075</a>), under the GNU General Public License. Each area is a smoothed outline of the atlas voxels. It shows where the area is, not how a real brain folds.</li>
        <li>3D drawing: three.js (MIT licence). Font: Geist (SIL Open Font License).</li>
        <li>Brainiac is free software under the GNU GPL, version 3. <a href="https://github.com/takoosh808/brainiac" target="_blank" rel="noreferrer">Source code</a>.</li>
      </ul>
    </main>
  );
}
