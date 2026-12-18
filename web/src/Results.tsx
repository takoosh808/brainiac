import Tip from "./Tip";
import { blockMean, pulseWindowSec, spectrumPoints, type FcSummary } from "./model";

interface ChartProps { healthy: number[]; als: number[]; step: number; area: string; compare: boolean; window: [number, number] | null }
const fmt = (x: number) => x.toFixed(1);

/** Activity of one motor area over 8 seconds. Each point averages 100 ms of the model's output. */
export function Chart({ healthy, als, step, area, compare, window: win }: ChartProps) {
  const hv = blockMean(healthy, 20), av = blockMean(als, 20);
  const max = Math.max(20, Math.ceil(Math.max(...(compare ? hv : []), ...av) / 10) * 10);
  const X = (i: number) => 60 + i * (720 / (hv.length - 1)), Y = (v: number) => 230 - (v / max) * 200;
  const pts = (a: number[]) => a.map((v, i) => `${X(i).toFixed(1)},${Y(v).toFixed(1)}`).join(" ");
  const mean = (a: number[]) => a.reduce((s, v) => s + v, 0) / a.length;
  const label = `Line chart of activity in the ${area} motor area over 8 seconds. ${!compare ? `The ALS setting with magnetic pulses.` : step > 0 ? `The ALS setting averages ${fmt(mean(als))} Hz against ${fmt(mean(healthy))} Hz when healthy.` : "Healthy baseline."} The numbers are in the table below the chart.`;
  return (
    <>
      <svg className="chart" viewBox="0 0 800 270" role="img" aria-label={label}>
        {[0, 1, 2, 3, 4].map((k) => <g key={k}><line className="grid" x1="60" x2="780" y1={Y((max / 4) * k)} y2={Y((max / 4) * k)} /><text x="50" y={Y((max / 4) * k) + 4} textAnchor="end">{Math.round((max / 4) * k)}</text></g>)}
        {[0, 2, 4, 6, 8].map((s) => <text key={s} x={60 + s * 90} y="252" textAnchor="middle">{s} s</text>)}
        {win && <><rect className="band" x={60 + win[0] * 90} y="20" width={(win[1] - win[0]) * 90} height="210" /><text x={60 + ((win[0] + win[1]) / 2) * 90} y="34" textAnchor="middle" style={{ fill: "var(--accent)" }}>pulses</text></>}
        {compare && <polyline className="h" points={pts(hv)} />}
        {step > 0 && <polyline className="a" points={pts(av)} />}
        <text x="14" y="14">Hz</text>
      </svg>
      <div className="key">{compare && <span><i style={{ background: "#8d9482" }} />Healthy</span>}<span><i style={{ background: "var(--accent)" }} />{step === 0 ? "ALS (move the setting)" : `ALS, setting ${step}`}</span></div>
      <p className="note">One simulation run per setting, so small wiggles are chance. Only the shaded window is a measured response to pulses.{!compare && " This preview does not compare the response to pulses with a healthy brain."}</p>
    </>
  );
}

const MAX_HZ = 40;

/** Frequency content of one motor area, healthy against ALS. The curve only: no peak number and no claim (doc 05, B-2; FR-2.3). */
export function Spectrum({ freqs, healthy, als, step, area }: { freqs: number[]; healthy: number[]; als: number[]; step: number; area: string }) {
  const [h, a] = spectrumPoints(freqs, [healthy, als], MAX_HZ);
  const pts = (c: [number, number][]) => c.map(([x, y]) => `${(60 + x * 720).toFixed(1)},${(230 - y * 200).toFixed(1)}`).join(" ");
  return (
    <>
      <svg className="chart" viewBox="0 0 800 270" role="img" aria-label={`Line chart of how strong each rhythm is in the ${area} motor area, from 0 to ${MAX_HZ} cycles a second${step > 0 ? `, with one line for a healthy brain and one for ALS setting ${step}` : ", for a healthy brain"}. It shows the shape of the curves only and makes no claim about a difference.`}>
        {[0, 10, 20, 30, 40].map((f) => <g key={f}><line className="grid" x1={60 + f * 18} x2={60 + f * 18} y1="30" y2="230" /><text x={60 + f * 18} y="252" textAnchor="middle">{f} Hz</text></g>)}
        <text x="14" y="14">Stronger</text>
        <polyline className="h" points={pts(h)} />
        {step > 0 && <polyline className="a" points={pts(a)} />}
      </svg>
      <div className="key"><span><i style={{ background: "#8d9482" }} />Healthy</span>{step > 0 && <span><i style={{ background: "var(--accent)" }} />ALS, setting {step}</span>}</div>
      <p className="note">Brain activity rises and falls in rhythms. Left is slow, right is fast, and higher means more of that rhythm (on a logarithmic scale). This is one simulation run per setting, and we make no claim about the differences.</p>
    </>
  );
}

/** How closely the two motor areas rise and fall together, at every setting, with the spread between runs (FR-2.4). */
export function Connectivity({ steps, step }: { steps: (FcSummary | undefined)[]; step: number }) {
  return (
    <>
      <p>Functional connectivity is how closely two brain areas' simulated activity rises and falls together over time. Here it is measured on a slow, blood-flow-like signal similar to an fMRI scan. A score near 1 means the left and right motor areas rise and fall together. Near 0 means no clear pattern. Below 0 means one tends to rise when the other falls.</p>
      <div className="tablewrap"><table>
        <thead><tr><th scope="col">Setting</th><th scope="col"><Tip text="Near 1: the two areas rise and fall together. Near 0: no clear pattern.">Average score</Tip></th><th scope="col"><Tip end text="How far the score moved between 6 repeat runs. If two ranges overlap, the difference may be chance.">Lowest to highest of 6 runs</Tip></th></tr></thead>
        <tbody>{steps.map((s, i) => s?.motor_network_mean !== undefined && s.motor_network_range && (
          <tr key={i} aria-current={i === step || undefined} className={i === step ? "now" : undefined}>
            <th scope="row">{i === 0 ? "Healthy" : `ALS, setting ${i}`}{i === step && " (now)"}</th>
            <td>{s.motor_network_mean.toFixed(2)}</td>
            <td>{s.motor_network_range[0].toFixed(2)} to {s.motor_network_range[1].toFixed(2)}</td>
          </tr>))}</tbody>
      </table></div>
      <p className="note">From setting 3 on, the model weakens the motor areas' connections, so the lower scores there are built into the model. No setting is evidence about people with ALS. Runs differ by chance: where two ranges overlap, do not read anything into the difference. Only the drop at setting 5 was tested with a rule we wrote down in advance, as a check that the model does what it was built to do. The other rows are for exploring. Each run simulates 5 minutes of rest with no magnetic pulses.</p>
    </>
  );
}

export { pulseWindowSec };
