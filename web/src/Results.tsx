import { blockMean, pulseWindowSec } from "./model";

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

export { pulseWindowSec };
