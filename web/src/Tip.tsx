import { useEffect, useId, useState, type ReactNode } from "react";

/** A reading with a short meaning on hover, focus or tap. Escape hides it, even when only hovered (WCAG 1.4.13). */
export default function Tip({ text, end, children }: { text: string; end?: boolean; children: ReactNode }) {
  const id = useId();
  const [hover, setHover] = useState(false), [focus, setFocus] = useState(false), [off, setOff] = useState(false);
  const active = (hover || focus) && !off;
  useEffect(() => {
    if (!active) return;
    // Stopped here so the same key press does not also close the area card (a window listener).
    const esc = (e: KeyboardEvent) => { if (e.key === "Escape") { e.stopPropagation(); setOff(true); } };
    document.addEventListener("keydown", esc);
    return () => document.removeEventListener("keydown", esc);
  }, [active]);
  return (
    <span className={off ? "tipwrap off" : "tipwrap"} tabIndex={0} aria-describedby={id}
      onMouseEnter={() => { setHover(true); setOff(false); }} onMouseLeave={() => setHover(false)}
      onFocus={() => { setFocus(true); setOff(false); }} onBlur={() => setFocus(false)}>
      {children}
      <span className={end ? "tiptext end" : "tiptext"} role="tooltip" id={id}>{text}</span>
    </span>
  );
}
