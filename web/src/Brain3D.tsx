import { useEffect, useRef, useState } from "react";
import { BufferAttribute, BufferGeometry, Color, Group, LineBasicMaterial, LineSegments, Mesh, MeshBasicMaterial, PerspectiveCamera, Raycaster, Scene, Vector2, Vector3, WebGLRenderer } from "three";
import type { Atlas } from "./data";

export interface Glow { color: number; level: number }
export interface BrainView { glow: Map<string, Glow>; pulse: string | null; selected: string | null; gap: number; yaw: number }
interface Props { atlas: Atlas; view: BrainView; label: string; reduced: boolean; nameOf: (region: string) => string; onSelect: (region: string | null) => void; probing: boolean; onInspect?: (region: string) => void; solo?: boolean }

const DIM = 0x2e3d1b;
const PULSE = new Color(0xffffff);
interface R { name: string; grp: Group; fill: Mesh; lines: LineSegments; c: Vector3; side: number }

export default function Brain3D({ atlas, view, label, reduced, nameOf, onSelect, probing, onInspect, solo }: Props) {
  const host = useRef<HTMLDivElement>(null), tip = useRef<HTMLDivElement>(null);
  // Frequently changing values live in a ref so the draw loop reads them without re-running effects.
  const live = useRef({ view, reduced, nameOf, onSelect, onInspect });
  const [spin, setSpin] = useState(!reduced), [ok, setOk] = useState(true);
  live.current = { view, reduced, nameOf, onSelect, onInspect };
  const spinning = useRef(spin);
  spinning.current = spin;
  const api = useRef<{ setYaw: (y: number) => void; refit: () => void; dirty: () => void; turn: (by: number) => void; wake: () => void; zoomBy: (f: number) => void } | null>(null);

  useEffect(() => {
    const el = host.current!;
    let renderer: WebGLRenderer;
    try { renderer = new WebGLRenderer({ antialias: true }); } catch { el.dataset.nogl = "1"; setOk(false); return; }
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setClearColor(0x050605, 1);
    el.appendChild(renderer.domElement);
    const scene = new Scene(), camera = new PerspectiveCamera(32, 1, 10, 2000), world = new Group();
    scene.add(world);

    const all = atlas.regions;
    const mean = [0, 1, 2].map((k) => all.reduce((s, r) => s + r.centroid_mm[k], 0) / all.length);
    const regions: R[] = all.map((r) => {
      const v = new Int16Array(atlas.buf, r.v_offset, r.n_verts * 3), f = new Uint16Array(atlas.buf, r.f_offset, r.n_faces * 3);
      const pos = new Float32Array(v.length);
      for (let i = 0; i < v.length; i += 3) { const x = v[i] / 10 - mean[0], y = v[i + 1] / 10 - mean[1], z = v[i + 2] / 10 - mean[2]; pos[i] = x; pos[i + 1] = z; pos[i + 2] = -y; }
      const g = new BufferGeometry(); g.setAttribute("position", new BufferAttribute(pos, 3)); g.setIndex(new BufferAttribute(f, 1));
      const seen = new Set<number>(), e: number[] = [];
      for (let i = 0; i < f.length; i += 3) for (let k = 0; k < 3; k++) {
        const a = f[i + k], b = f[i + (k + 1) % 3], lo = Math.min(a, b), hi = Math.max(a, b), key = lo * 65536 + hi;
        if (!seen.has(key)) { seen.add(key); e.push(lo, hi); }
      }
      const eg = new BufferGeometry(); eg.setAttribute("position", g.getAttribute("position")); eg.setIndex(new BufferAttribute(new Uint16Array(e), 1));
      const fill = new Mesh(g, new MeshBasicMaterial({ color: 0x040503, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 }));
      const lines = new LineSegments(eg, new LineBasicMaterial({ color: DIM }));
      const grp = new Group(); grp.add(fill, lines); world.add(grp);
      const c = new Vector3(r.centroid_mm[0] - mean[0], r.centroid_mm[2] - mean[2], -(r.centroid_mm[1] - mean[1]));
      return { name: r.name, grp, fill, lines, c, side: r.name.endsWith("_L") ? -1 : 1 };
    });

    let yaw = live.current.view.yaw, pitch = 0.14, zoom = 1, dirty = true, drag: { x: number; y: number } | null = null, lastTouch = -1e9, raf = 0;
    let radius = 0; // one area on its own is framed by its own size
    if (solo) for (const r of regions) { const p = r.fill.geometry.getAttribute("position"); for (let i = 0; i < p.count; i++) radius = Math.max(radius, Math.hypot(p.getX(i), p.getY(i), p.getZ(i))); }
    const fit = () => {
      const w = el.clientWidth, h = Math.max(el.clientHeight, 1);
      renderer.setSize(w, h, false); camera.aspect = w / h;
      // Distance that keeps the brain (about 105 mm from the centre to the edge) inside the width on tall screens.
      const t16 = Math.tan((16 * Math.PI) / 180), base = solo ? (radius * 1.25) / (t16 * Math.min(camera.aspect, 1)) : Math.max(330, 105 / (t16 * camera.aspect));
      camera.position.set(0, 0, base * zoom * (1 + (live.current.view.gap / 100) * 0.9)); camera.lookAt(0, 0, 0);
      if (!solo && innerWidth > 980) camera.setViewOffset(w, h, -170, 0, w, h); else camera.clearViewOffset();
      camera.updateProjectionMatrix(); dirty = true;
    };
    const rotate = () => { world.rotation.set(pitch, yaw, 0); dirty = true; };
    const zoomBy = (f: number) => { zoom = Math.max(0.45, Math.min(1.6, zoom * f)); fit(); };
    api.current = { setYaw: (y) => { yaw = y; rotate(); }, refit: fit, dirty: () => { dirty = true; }, turn: (by) => { yaw += by; lastTouch = performance.now(); rotate(); }, wake: () => { lastTouch = -1e9; }, zoomBy };
    const ro = new ResizeObserver(fit); ro.observe(el); fit(); rotate();

    const cv = renderer.domElement, ray = new Raycaster(), m = new Vector2();
    let press: { x: number; y: number } | null = null; // where the pointer went down; a release close by is a click, not a turn
    const pick = (e: PointerEvent) => {
      const b = cv.getBoundingClientRect(); m.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
      ray.setFromCamera(m, camera);
      const hit = ray.intersectObjects(regions.map((r) => r.fill), false)[0];
      return hit ? regions.find((x) => x.fill === hit.object)!.name : null;
    };
    // press and hold an area, then drag: it opens on its own. A drag without the hold still rotates.
    let hold = 0, held: string | null = null;
    const down = (e: PointerEvent) => {
      const name = live.current.onInspect && e.button === 0 ? pick(e) : null;
      clearTimeout(hold); held = null;
      if (name) hold = window.setTimeout(() => {
        held = name; drag = null;
        const t = tip.current!, b = cv.getBoundingClientRect();
        t.textContent = `Drag to inspect: ${live.current.nameOf(name)}`; t.style.display = "block"; t.style.left = `${e.clientX - b.left + 14}px`; t.style.top = `${e.clientY - b.top + 14}px`;
      }, 450);
      press = { x: e.clientX, y: e.clientY }; drag = { x: e.clientX, y: e.clientY }; cv.setPointerCapture(e.pointerId); lastTouch = performance.now(); };
    const move = (e: PointerEvent) => {
      const t = tip.current!, far = press ? Math.hypot(e.clientX - press.x, e.clientY - press.y) : 0;
      if (held) { if (far >= 40) { const name = held; held = null; press = null; t.style.display = "none"; live.current.onInspect?.(name); } return; }
      if (far >= 6) clearTimeout(hold);
      if (drag) { yaw += (e.clientX - drag.x) * 0.006; pitch = Math.max(-1.2, Math.min(1.2, pitch + (e.clientY - drag.y) * 0.006)); drag = { x: e.clientX, y: e.clientY }; rotate(); t.style.display = "none"; return; }
      const b = cv.getBoundingClientRect(), name = pick(e);
      if (name) { t.textContent = live.current.nameOf(name); t.style.display = "block"; t.style.left = `${e.clientX - b.left + 14}px`; t.style.top = `${e.clientY - b.top + 14}px`; }
      else t.style.display = "none";
    };
    const up = (e: PointerEvent) => {
      if (e.type === "pointerup" && e.button === 0 && press && Math.hypot(e.clientX - press.x, e.clientY - press.y) < 6) live.current.onSelect(pick(e));
      clearTimeout(hold); held = null;
      press = null; drag = null; lastTouch = performance.now();
    };
    const leave = () => { tip.current!.style.display = "none"; };
    const wheel = (e: WheelEvent) => { e.preventDefault(); zoomBy(1 + e.deltaY * 0.001); };
    cv.addEventListener("pointerdown", down); cv.addEventListener("pointermove", move); cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up); cv.addEventListener("pointerleave", leave);
    cv.addEventListener("wheel", wheel, { passive: false });

    const tmp = new Color(), o = new Vector3();
    const frame = (t: number) => {
      raf = requestAnimationFrame(frame);
      const { view: v, reduced: rm } = live.current;
      // a selected area holds the brain still, so it does not turn away while you read
      if (spinning.current && !v.selected && !drag && performance.now() - lastTouch > 5000) { yaw += 0.0016; rotate(); }
      const pulsing = v.pulse !== null && !rm;
      if (!dirty && !pulsing) return;
      const k = v.gap / 100, p = (Math.sin(t / 260) + 1) / 2;
      for (const r of regions) {
        o.copy(r.c).multiplyScalar(0.45 * k); o.x += r.side * 55 * k; r.grp.position.copy(o);
        const g = v.glow.get(r.name);
        if (g) { tmp.setHex(g.color).multiplyScalar(g.level); } else tmp.setHex(DIM);
        if (r.name === v.pulse) tmp.lerp(PULSE, rm ? 0.8 : 0.25 + 0.75 * p);
        (r.lines.material as LineBasicMaterial).color.copy(tmp);
        const sel = r.name === v.selected, lit = g !== undefined || r.name === v.pulse || sel, k2 = sel ? 0.45 : 0.07;
        if (sel) (r.lines.material as LineBasicMaterial).color.copy(PULSE);
        (r.fill.material as MeshBasicMaterial).color.setRGB(lit ? tmp.r * k2 + (sel ? 0.12 : 0) : 0.015, lit ? tmp.g * k2 + (sel ? 0.12 : 0) : 0.02, lit ? tmp.b * k2 + (sel ? 0.12 : 0) : 0.012);
      }
      renderer.render(scene, camera); dirty = false;
    };
    raf = requestAnimationFrame(frame);

    return () => {
      cancelAnimationFrame(raf); clearTimeout(hold); ro.disconnect(); api.current = null;
      cv.removeEventListener("pointerdown", down); cv.removeEventListener("pointermove", move); cv.removeEventListener("pointerup", up); cv.removeEventListener("pointercancel", up); cv.removeEventListener("pointerleave", leave); cv.removeEventListener("wheel", wheel);
      for (const r of regions) { r.fill.geometry.dispose(); r.lines.geometry.dispose(); (r.fill.material as MeshBasicMaterial).dispose(); (r.lines.material as LineBasicMaterial).dispose(); }
      renderer.dispose(); renderer.forceContextLoss(); cv.remove();
    };
  }, [atlas, solo]);

  useEffect(() => { api.current?.dirty(); }, [view.glow, view.pulse, view.selected]);
  useEffect(() => { api.current?.refit(); }, [view.gap]);
  useEffect(() => { api.current?.setYaw(view.yaw); }, [view.yaw]);

  if (!ok) return <Flat atlas={atlas} view={view} label={label} nameOf={nameOf} onSelect={onSelect} solo={solo} />;

  return (
    <>
      <div id={solo ? undefined : "stage"} className={solo ? "solo-stage" : probing ? "probing" : undefined} ref={host} role="img" aria-label={label}>
        <div className="tip" ref={tip} />
      </div>
      {<div className="viewctl" role="group" aria-label="3D view">
        <button className="btn" onClick={() => api.current?.turn(-0.4)}>Turn left</button>
        <button className="btn" onClick={() => api.current?.turn(0.4)}>Turn right</button>
        <button className="btn" onClick={() => api.current?.zoomBy(0.85)}>Zoom in</button>
        <button className="btn" onClick={() => api.current?.zoomBy(1 / 0.85)}>Zoom out</button>
        <button className="btn" onClick={() => { if (!spin) api.current?.wake(); setSpin(!spin); }}>{spin ? "Stop spinning" : "Spin"}</button>
      </div>}
    </>
  );
}

const hex = (g: Glow) => `#${new Color(g.color).multiplyScalar(g.level).getHexString()}`;

/** Without WebGL: the areas as dots seen from above, front at the top, with the same colours and click as the 3D view (FR-2.1). */
function Flat({ atlas, view, label, nameOf, onSelect, solo }: Pick<Props, "atlas" | "view" | "label" | "nameOf" | "onSelect" | "solo">) {
  return (
    <div id={solo ? undefined : "stage"} className={solo ? "solo-stage flat" : "flat"}>
      {solo ? <p>Your browser could not start the 3D view of this area.</p> : <>
        <svg viewBox="-85 -90 170 205" role="img" aria-label={`${label.replace("3D wireframe brain", "Flat map of the brain, seen from above")} Choose an area from the list to read about it.`}>
          {atlas.regions.map((r) => {
            const g = view.glow.get(r.name), on = r.name === view.selected || r.name === view.pulse;
            return <circle key={r.name} cx={r.centroid_mm[0]} cy={-r.centroid_mm[1]} r="4.5" fill={on ? "#fff" : g ? hex(g) : "#2e3d1b"} stroke="#6f8a12" strokeWidth="0.6" onClick={() => onSelect(r.name)}><title>{nameOf(r.name)}</title></circle>;
          })}
        </svg>
        <p>Your browser could not start the 3D view, so this is a flat map seen from above. Each dot is one brain area.</p>
      </>}
    </div>
  );
}
