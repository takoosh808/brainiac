import { Component, lazy, Suspense, useEffect, useMemo, useState, type ReactNode } from "react";
import { loadAtlas, loadCore, loadProbe, type AreaInfo, type Atlas, type ProbeTable, type PresetFull, type PresetsFile, type RegionInfo } from "./data";
import { activityClaimShown, litGroups, pointId, probeSide, probeText, pulseWindowSec, regionEffect, severities, summary, targetName, type Shard, type Side, type Stim } from "./model";
import { Chart, Connectivity, Spectrum } from "./Results";
import Citations from "./Citations";
import About from "./About";
import type { BrainView, Glow } from "./Brain3D";
import Logo from "./Logo";
import Tip from "./Tip";

// Loaded on demand: the 3D code is the heaviest part and the text and numbers do not need it.
const Brain3D = lazy(() => import("./Brain3D"));

const COL: Record<string, number> = { drive: 0xc8f31d, I: 0xffe600, II: 0x2cff4a, III: 0x00ffd0 };
const baseOf = (n: string) => n.replace(/_[LR]$/, "");
const nameIn = (info: RegionInfo) => (n: string) => `${info[baseOf(n)].name}, ${n.endsWith("_L") ? "left" : "right"}`;
const QUICK: [string, number][] = [["Healthy", 0], ["Mild", 2], ["Moderate", 3], ["Severe", 5]];
const f1 = (x: number) => x.toFixed(1);
const reducedMotion = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

// A 3D chunk that fails to download must not take the text, numbers and disclaimer down with it.
class Boundary extends Component<{ fallback: ReactNode; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };
  static getDerivedStateFromError() { return { failed: true }; }
  render() { return this.state.failed ? this.props.fallback : this.props.children; }
}
const noBrain = <div className="loading" role="alert">The 3D brain could not be loaded. The controls and results still work. Reload the page to try again.</div>;

function useRoute() {
  const [h, setH] = useState(location.hash);
  useEffect(() => { const on = () => setH(location.hash); addEventListener("hashchange", on); return () => removeEventListener("hashchange", on); }, []);
  return [h.startsWith("#/citations") ? "citations" : h.startsWith("#/about") ? "about" : "sim", h] as const;
}

/** Shareable state: ?s=3&stim=tms&side=R&gap=40. Anything out of range is ignored. */
function fromUrl() {
  const q = new URLSearchParams(location.search), n = (k: string, lo: number, hi: number, d: number) => { const v = Number(q.get(k)); return q.has(k) && Number.isInteger(v) && v >= lo && v <= hi ? v : d; };
  return { step: n("s", 0, 5, 0), gap: n("gap", 0, 100, 0), stim: (q.get("stim") === "tms" ? "tms" : "none") as Stim, side: (q.get("side") === "R" ? "R" : "L") as Side };
}

function AreaText({ about, region }: { about: AreaInfo; region: string }) {
  const link = (url: string) => <a href={url} target="_blank" rel="noreferrer">Source</a>;
  const claims = about.claims.filter((c) => c.side === "both" || region.endsWith(`_${c.side}`));
  if (claims.length) return <>{claims.map((c) => <p key={c.text}>{c.text} {link(c.source.url)}</p>)}</>;
  if (about.legacy) return <p>{about.legacy.does} {link(about.legacy.source)}</p>;
  return <p>{about.unsourced ? "We did not find a good source for what this area does." : "Not written yet."}</p>;
}

function Inspect({ atlas, region, name, about, onClose }: { atlas: Atlas; region: string; name: string; about: RegionInfo[string]; onClose: () => void }) {
  const solo = useMemo(() => ({ ...atlas, regions: atlas.regions.filter((r) => r.name === region) }), [atlas, region]);
  const view = useMemo<BrainView>(() => ({ glow: new Map(), pulse: null, selected: region, gap: 0, yaw: region.endsWith("_L") ? 1.0 : -1.0 }), [region]);
  return (
    <dialog className="inspect" aria-labelledby="inspecth" ref={(d) => { if (d && !d.open) d.showModal(); }} onClose={onClose}>
      <div className="areahead"><h2 id="inspecth">{name}</h2><form method="dialog"><button className="btn">Close</button></form></div>
      <div className="inspectbody">
        <div><Brain3D solo atlas={solo} view={view} label={`3D wireframe of one brain area: ${name}.`} reduced={reducedMotion()} nameOf={() => name} onSelect={() => {}} probing={false} /></div>
        <div className="inspecttext">
          <AreaText about={about} region={region} />
          <p>The simulation models this area's activity, not what it does.</p>
          <p><b>A simulation, not a person.</b> It does not diagnose, predict what happens to anyone, or give medical advice.</p>
        </div>
      </div>
    </dialog>
  );
}

export default function App() {
  const [route, hash] = useRoute();
  const [core, setCore] = useState<{ preset: PresetFull; presets: PresetsFile; shards: Shard[]; info: RegionInfo } | null>(null);
  const [picked, setPicked] = useState<string | null>(null);
  const [inspecting, setInspecting] = useState<string | null>(null);
  useEffect(() => {
    if (!picked || inspecting) return;
    document.getElementById("area")?.scrollIntoView({ block: "nearest" });
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") setPicked(null); };
    addEventListener("keydown", esc);
    return () => removeEventListener("keydown", esc);
  }, [picked, inspecting]);
  const [atlas, setAtlas] = useState<Atlas | null>(null);
  const [atlasFailed, setAtlasFailed] = useState(false);
  const [probeData, setProbeData] = useState<ProbeTable | "loading" | "failed">("loading");
  const table = typeof probeData === "string" ? null : probeData;
  const [error, setError] = useState<string | null>(null);
  const [init] = useState(fromUrl);
  const [step, setStep] = useState(init.step), [gap, setGap] = useState(init.gap);
  const [probing, setProbing] = useState(init.stim === "tms"), [probe, setProbe] = useState<string | null>(init.stim === "tms" ? targetName(init.side) : null);
  // The motor area the readout and chart show. It follows the probe when the probe is on a motor area.
  const [side, setSide] = useState<Side>(init.side);
  const stim: Stim = probing && probeSide(probe) ? "tms" : "none";
  const place = (region: string | null) => { setProbe(region); const s = probeSide(region); if (s) setSide(s); };
  // Selecting a motor area also points the readout and chart at it, probe on or off.
  const select = (region: string | null) => { setPicked(region); const s = probeSide(region); if (s) setSide(s); if (probing && region) place(region); };

  useEffect(() => {
    loadCore().then(setCore, (e) => setError(String(e)));
  }, []);
  const ready = core !== null;
  useEffect(() => {
    // The 3D code and shapes are the heaviest downloads, so they start only once the text and numbers are on screen.
    if (!ready) return;
    const t = setTimeout(() => {
      void import("./Brain3D");
      loadAtlas().then(setAtlas, () => setAtlasFailed(true));
      loadProbe().then(setProbeData, () => setProbeData("failed"));
    }, 300);
    return () => clearTimeout(t);
  }, [ready]);
  useEffect(() => { if (hash === "#/results") document.getElementById("results")?.scrollIntoView(); }, [hash, core]);

  const view: BrainView | null = useMemo(() => {
    if (!core) return null;
    const lit = litGroups(core.preset, step), glow = new Map<string, Glow>();
    lit.stages.forEach((s) => s.regions.forEach((r) => glow.set(r, { color: COL[s.id], level: 1 })));
    lit.drive?.regions.forEach((r) => glow.set(r, { color: COL.drive, level: lit.drive!.level }));
    const pulse = stim === "tms" ? targetName(side) : probing && probe && table?.steps[step][probe]?.status === "responds" ? probe : null;
    if (pulse && !glow.has(pulse)) glow.set(pulse, { color: COL.drive, level: 1 });
    return { glow, pulse, selected: picked, gap, yaw: init.side === "L" ? 1.0 : -1.0 };
  }, [core, step, stim, side, gap, picked, init, probing, probe, table]);

  if (error) return <p className="page">The data could not be loaded ({error}). Reload the page to try again.</p>;
  // The disclaimer is the largest text on a phone, so it is on screen while the results load.
  if (!core || !view) return <div className="page"><p>Loading the model results…</p><p><b>A simulation, not a person.</b> It does not diagnose, predict what happens to anyone, or give medical advice. The pull-apart control is a viewing aid and is not part of the model.</p></div>;
  const { preset, presets, shards, info } = core;
  const nameOf = nameIn(info);

  const sev = severities(preset)[step], idx = shards[0].regions.indexOf(targetName(side)), i01 = side === "L" ? 0 : 1;
  const P = (s: number, st: Stim) => shards[s].points[pointId(severities(preset)[s], st, side)];
  const act = (s: number) => P(s, "none").metrics.region_activity[idx];
  const evoked = (s: number) => P(s, "tms").metrics.evoked_window_rate_hz![idx] - P(s, "none").metrics.evoked_window_rate_hz![idx];
  const area = side === "L" ? "left" : "right", claim = activityClaimShown(preset, step);
  const lit = litGroups(preset, step), tms = preset.stimulation?.tms;
  // Motor areas keep their ADR 0008 results; the table answers for the other 78.
  const cell = probing && probe && !probeSide(probe) ? table?.steps[step][probe] : undefined;
  const text = summary({ preset, step, stim, side, healthy: act(0), als: act(step), pulse: evoked(step) });
  const label = `3D wireframe brain. ${step === 0 ? "Nothing is highlighted: healthy baseline." : claim ? "The motor areas are highlighted as more active." : "Groups of areas with weakened connections are highlighted."}${view.pulse ? ` Pulsing: ${nameOf(view.pulse)}.` : ""}`;
  const keys: [string, string, string, boolean][] = [
    ["drive", "Motor areas", "more active", lit.drive !== null],
    ...preset.mechanism.stages.map((g, k): [string, string, string, boolean] => [g.id, `Group ${k + 1}`, "links weakened", lit.stages.some((s) => s.id === g.id)]),
    ["stim", "Pulsing white", "pulse target", view.pulse !== null],
  ];
  const colour = (k: string) => (k === "stim" ? "#fff" : `#${COL[k].toString(16).padStart(6, "0")}`);

  return (
    <>
      {route === "sim" && <a className="skip" href="#controls">Skip to the controls</a>}
      <header>
        <a className="brand" href="#/"><Logo size={52} />Brainiac<span className="tag">preview</span></a>
        <nav aria-label="Main">
          <a href="#/" aria-current={route === "sim" ? "page" : undefined}>Simulator</a>
          <a href="#/results" onClick={() => document.getElementById("results")?.scrollIntoView() /* no hashchange if already there */}>Results</a>
          <a href="#/citations" aria-current={route === "citations" ? "page" : undefined}>Citations</a>
          <a href="#/about" aria-current={route === "about" ? "page" : undefined}>About</a>
        </nav>
      </header>

      {route === "about" ? <About /> : route === "citations" ? <Citations presets={presets} preset={preset} info={info} table={table} /> : (
        <>
          <main id="top">
            <Boundary fallback={noBrain}><Suspense fallback={<div className="loading">Loading the 3D brain…</div>}>
              {atlas ? <Brain3D atlas={atlas} view={view} label={label} reduced={reducedMotion()} nameOf={nameOf} onSelect={select} onInspect={setInspecting} probing={probing} /> : atlasFailed ? noBrain : <div className="loading">Loading the 3D brain…</div>}
            </Suspense></Boundary>

            <div aria-live="polite" className="area-slot">
              {picked && (() => {
                const at = shards[0].regions.indexOf(picked), val = (s: number) => P(s, "none").metrics.region_activity[at], about = info[baseOf(picked)];
                return (
                  <section className="areacard" id="area" aria-labelledby="areah">
                    <div className="areahead"><h2 id="areah">{nameOf(picked)}</h2><button className="btn" onClick={() => setPicked(null)}>Close</button></div>
                    <h3>What it does</h3>
                    <AreaText about={about} region={picked} />
                    <h3>Right now</h3>
                    {probing && picked === probe && !probeSide(probe) && (cell ? probeText(cell, preset, step) : [probeData === "loading" ? "Magnetic probe: loading the result for this area…" : "Magnetic probe: the result for this area could not be loaded. Reload the page to try again."]).map((t) => <p key={t}>{t}</p>)}
                    {regionEffect({ preset, region: picked, step, stim, side, healthy: val(0), als: val(step), pulse: evoked(step) }).map((t) => <p key={t}>{t}</p>)}
                    <button className="btn inspectbtn" onClick={() => setInspecting(picked)}>Inspect this area</button>
                  </section>
                );
              })()}
            </div>

            {inspecting && atlas && <Boundary fallback={null}><Suspense fallback={null}><Inspect atlas={atlas} region={inspecting} name={nameOf(inspecting)} about={info[baseOf(inspecting)]} onClose={() => setInspecting(null)} /></Suspense></Boundary>}

            <aside className="rail" id="controls" aria-label="Controls">
              <div>
                <h1>Pull a brain apart.<br /><em>See what ALS changes.</em></h1>
                <p className="lede">Set how severe it is. Drag the brain to turn it.</p>
              </div>
              <fieldset>
                <legend>Disorder</legend>
                <div className="chips">
                  <button className="btn" aria-pressed="true">ALS</button>
                  <button className="btn" disabled>Stroke <small>soon</small></button>
                  <button className="btn" disabled>MS <small>soon</small></button>
                </div>
              </fieldset>
              <fieldset>
                <legend>How severe</legend>
                <div className="seg" id="quick">
                  {QUICK.map(([n, s]) => <button key={n} className="btn" aria-pressed={step === s} onClick={() => setStep(s)}>{n}</button>)}
                </div>
                <input type="range" min={0} max={5} step={1} value={step} onChange={(e) => setStep(+e.target.value)} aria-label="Severity setting, 0 is healthy, 5 is the strongest" />
                <div className="ticks" aria-hidden="true">{[0, 1, 2, 3, 4, 5].map((n) => <span key={n}>{n}</span>)}</div>
              </fieldset>
              <div>
                <p className="lab">What the colours mean</p>
                <div className="keys" aria-live="polite">
                  {keys.map(([k, t, s, on]) => <div key={k} className={on ? "live" : ""}><i style={{ color: colour(k) }} /><p>{t}<span>{s}</span></p></div>)}
                </div>
                <p className="note">A colour is bright when it is lit at this setting. Dim areas are not highlighted, but the model may still change their links. Click one to see.</p>
              </div>
              <fieldset>
                <legend>Stimulate</legend>
                <div className="seg">
                  <button className="btn" aria-pressed={probing} onClick={() => { setProbing(!probing); setProbe(probing ? null : picked); }}>{probing ? "Magnetic probe: on" : "Magnetic probe: off"}</button>
                </div>
                {probing && <p className="probe" role="status">{probe ? `Probing: ${nameOf(probe)}${probeSide(probe) || cell ? "" : probeData === "loading" ? " (loading)" : " (could not be loaded)"}` : "Click a spot on the brain to place the probe, or choose an area below."}</p>}
              </fieldset>
              <div>
                <label className="lab" htmlFor="pick">{probing ? "Place the probe" : "Learn about an area"}</label>
                <select id="pick" value={(probing ? probe : picked) ?? ""} onChange={(e) => select(e.target.value || null)}>
                  <option value="">Click the brain, or choose here</option>
                  {shards[0].regions.map((r) => <option key={r} value={r}>{nameOf(r)}</option>)}
                </select>
              </div>
            </aside>

            <div className="hud"><div className="card">
              <span className="area">{side === "L" ? "Left" : "Right"} motor area</span>
              <b><Tip end text="How often the model's neurons in this area fire, on average. Hz means times a second. Higher means more active in the model. It is not a measurement from a person.">{f1(act(step))} Hz</Tip></b>
              <span>{step === 0 ? <Tip end text="The model with no ALS changes. Other settings are compared with this.">healthy baseline</Tip>
                : claim ? <Tip end text="The difference from the healthy simulation, in times a second. The model adds this extra drive on purpose, to copy overactivity reported in ALS.">{`${act(step) >= act(0) ? "+" : ""}${f1(act(step) - act(0))} against healthy`}</Tip>
                : <Tip end text="The model was not built or tested to say how activity changes here, so do not compare this number with healthy.">no claim about activity at this setting</Tip>}</span>
              {stim === "tms" && <span><Tip end text="Extra firing just after each burst of magnetic pulses, compared with no pulses. Its size comes from the model's settings.">pulse response +{f1(evoked(step))} Hz</Tip></span>}
            </div></div>
            <p className="hint">Drag to turn. Scroll to zoom. Click an area to learn about it. Hold and drag an area to inspect it.</p>
            <p className="disc"><b>A simulation, not a person.</b> It does not diagnose, predict what happens to anyone, or give medical advice. The pull-apart control is a viewing aid and is not part of the model.</p>
            <div className="bar">
              <label htmlFor="gap">Pull apart<small>Brain halves and areas</small></label>
              <div>
                <input id="gap" type="range" min={0} max={100} step={1} value={gap} onChange={(e) => setGap(+e.target.value)} aria-label="Pull the brain apart: 0 is together, 100 is fully apart" />
                <div className="ticks" aria-hidden="true"><span>Together</span><span>Apart</span></div>
              </div>
            </div>
          </main>

          <section className="res" id="results" aria-labelledby="rh">
            <h2 id="rh">What changed</h2>
            <div className="box chartbox">
              <h3><Tip text="How the area's firing goes up and down during one simulated run. Small wiggles are chance.">Activity in the {area} motor area over 8 seconds</Tip></h3>
              <Chart healthy={shards[0].points[pointId(0, stim, side)].timeseries.values[i01]} als={P(step, stim).timeseries.values[i01]} step={step} area={area} compare={stim === "none" || step === 0} window={stim === "tms" && tms ? pulseWindowSec(tms) : null} />
              <details><summary>Show the numbers</summary>
                <table><tbody>
                  <tr><th /><th>Healthy</th><th>ALS setting {step}</th></tr>
                  <tr><td><Tip text="Average firing over the run, in times a second.">{side === "L" ? "Left" : "Right"} motor area (Hz)</Tip></td><td>{f1(act(0))}</td><td>{f1(act(step))}</td></tr>
                  {stim === "tms" && <tr><td><Tip text="Extra firing just after each pulse burst, compared with no pulses.">Response to pulses (Hz)</Tip></td><td>{step === 0 ? f1(evoked(0)) : "not compared"}</td><td>{f1(evoked(step))}</td></tr>}
                </tbody></table>
              </details>
            </div>
            {(stim === "none" || step === 0) && <div className="box"><h3><Tip text="How much of the activity is slow and how much is fast. We make no claim about differences here.">Rhythms in the {area} motor area</Tip></h3>
              <details><summary>Advanced: show the frequency chart</summary>
                <Spectrum freqs={P(step, "none").psd.freqs_hz} healthy={P(0, "none").psd.values[i01]} als={P(step, "none").psd.values[i01]} step={step} area={area} />
              </details>
            </div>}
            {stim === "none" && P(0, "none").metrics.fc_summary && <div className="box"><h3><Tip text="Whether the left and right motor areas rise and fall at the same times in the model.">Do the two motor areas work together?</Tip></h3>
              <details><summary>Advanced: show the connectivity scores</summary>
                <Connectivity steps={shards.map((_, s) => P(s, "none").metrics.fc_summary)} step={step} />
              </details>
            </div>}
            <div className="box"><h3>In plain words</h3>
              {text.map((t, k) => <p key={k} className="sum">{t}</p>)}
              <p className="based">Based on the sources and simplifications listed on the <a href="#/citations">Citations page</a>. Severity setting {step} is {sev === 0 ? "the healthy baseline" : `${Math.round(sev * 100)}% on the model's severity scale`}.</p>
            </div>
            <div className="box" id="limits"><h3>What this model leaves out</h3><p className="sum">{preset.caveat}</p>
              <ul className="no">
                <li>Time. Each step is a separate simulation, so the model does not show damage developing from one area to the next.</li>
                <li>Brain tissue. The 3D shapes are drawn from an atlas of 80 areas. They show where the areas are, not how a real brain folds.</li>
              </ul>
            </div>
          </section>
          <footer>Brainiac preview · free, no sign-up · for learning only · <a href="#/citations">Sources and simplifications</a> · <a href="#/about">About and disclaimer</a></footer>
        </>
      )}
    </>
  );
}
