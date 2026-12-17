import { describe, expect, it } from "vitest";
import { activityClaimShown, probeText, probeSide, regionEffect, blockMean, pulseWindowSec, litGroups, pointId, summary, type PresetLite } from "./model";

const preset: PresetLite = {
  axes: [{ id: "sev", values: [0, 0.2, 0.4, 0.6, 0.8, 1] }],
  mechanism: {
    drive_regions: ["Precentral_L", "Precentral_R"],
    stages: [
      { id: "I", regions: ["Precentral_L", "Precentral_R", "Frontal_Sup_2_L"] },
      { id: "II", regions: ["Frontal_Mid_2_L"] },
      { id: "III", regions: ["Rectus_L"] },
    ],
    steps: [
      { drive_k: 0, weakened_stages: [] }, { drive_k: 0.5, weakened_stages: [] }, { drive_k: 1, weakened_stages: [] },
      { drive_k: 1, weakened_stages: ["I"] }, { drive_k: 1, weakened_stages: ["I", "II"] }, { drive_k: 1, weakened_stages: ["I", "II", "III"] },
    ],
  },
};
const BANNED = /\b(spread(s|ing)?|cascade|then|leads? to|led to|cause[sd]?|causing)\b/i;

describe("pointId", () => {
  it("matches the doc 05 grid ids", () => {
    expect(pointId(0.6, "none", "L")).toBe("als/sev=0.6/stim=none");
    expect(pointId(1, "tms", "R")).toBe("als/sev=1/stim=tms/target=Precentral_R");
    expect(pointId(0, "tms", "L")).toBe("als/sev=0/stim=tms/target=Precentral_L");
  });
});

describe("litGroups", () => {
  it("lights nothing at the healthy step", () => expect(litGroups(preset, 0)).toEqual({ drive: null, stages: [] }));
  it("lights the motor areas at the two overactive steps, dimmer at the first", () => {
    expect(litGroups(preset, 1)).toEqual({ drive: { regions: preset.mechanism.drive_regions, level: 0.6 }, stages: [] });
    expect(litGroups(preset, 2).drive?.level).toBe(1);
  });
  it("lights the weakened groups cumulatively and drops the activity claim", () => {
    expect(litGroups(preset, 3).stages.map((s) => s.id)).toEqual(["I"]);
    expect(litGroups(preset, 5).stages.map((s) => s.id)).toEqual(["I", "II", "III"]);
    expect(litGroups(preset, 5).drive).toBeNull();
  });
});

describe("activityClaimShown", () => {
  it("is true only where the pre-registered signature makes a claim", () => {
    expect([0, 1, 2, 3, 4, 5].map((s) => activityClaimShown(preset, s))).toEqual([false, true, true, false, false, false]);
  });
});

describe("summary", () => {
  const args = { preset, side: "L" as const, healthy: 2.2, als: 3.8, pulse: 5.4 };
  it("never uses the words banned for the severity walkthrough (ADR 0009)", () => {
    for (let step = 0; step <= 5; step++) for (const stim of ["none", "tms"] as const)
      for (const text of summary({ ...args, step, stim })) expect(text).not.toMatch(BANNED);
  });
  it("states the numbers at the claimed steps and makes no activity claim after", () => {
    expect(summary({ ...args, step: 2, stim: "none" })[0]).toContain("3.8 against 2.2");
    expect(summary({ ...args, step: 4, stim: "none" }).join(" ")).toContain("makes no claim about activity");
    expect(summary({ ...args, step: 4, stim: "none" }).join(" ")).not.toContain("3.8");
  });
  it("adds the pulse sentence only when stimulating, with the settings caveat in ALS", () => {
    expect(summary({ ...args, step: 0, stim: "none" }).join(" ")).not.toContain("pulses");
    const t = summary({ ...args, step: 2, stim: "tms" }).join(" ");
    expect(t).toContain("5.4");
    expect(t).toContain("does not confirm what happens in patients");
  });
});

describe("blockMean", () => {
  it("averages fixed blocks and drops a short tail", () => expect(blockMean([1, 3, 5, 7, 9], 2)).toEqual([2, 6]));
});

describe("pulseWindowSec", () => {
  it("places the pulse train on the trimmed chart axis (run starts 2 s before the chart)", () =>
    expect(pulseWindowSec({ start_ms: 4000, bursts: 10, burst_every_ms: 200 })).toEqual([2, 4]));
});

describe("probeSide", () => {
  it("has results only for the two simulated targets, and none for any other area or no probe", () => {
    expect(probeSide("Precentral_L")).toBe("L");
    expect(probeSide("Precentral_R")).toBe("R");
    expect(probeSide("Cuneus_L")).toBeNull();
    expect(probeSide(null)).toBeNull();
  });
});

describe("probeText", () => {
  const say = (c: Parameters<typeof probeText>[0], step = 3) => probeText(c, preset, step).join(" ");
  it("mentions weakened connections only at settings that weaken some", () => {
    const c = { status: "responds", d: 3 } as const;
    expect(say(c, 0)).not.toContain("ALS");
    expect(say(c, 2)).toContain("changes only the motor areas");
    expect(say(c, 2)).not.toContain("weakened");
    expect(say(c, 3)).toContain("weakened connections");
  });
  it("gives the number with the by-construction, calibration and severity caveats", () => {
    const t = say({ status: "responds", d: 3.46 });
    expect(t).toContain("rose by 3.5 times a second");
    expect(t).toContain("goes up almost anywhere you place the probe");
    expect(t).toContain("has been checked against experiments on people");
    expect(t).toContain("were not tested and may be noise");
  });
  it("gives no number for any other status", () => {
    expect(probeText({ status: "no_reliable_response" }, preset, 0)).toEqual(["Magnetic pulses: the model showed no reliable response here."]);
    expect(probeText({ status: "unstable" }, preset, 0)).toEqual(["Magnetic pulses: the model did not behave reliably with pulses here, so we show no result."]);
  });
  it("never uses the words banned by ADR 0009", () => {
    for (const c of [{ status: "responds", d: 1 }, { status: "no_reliable_response" }, { status: "unstable" }] as const) for (let step = 0; step <= 5; step++) expect(say(c, step)).not.toMatch(BANNED);
  });
});

describe("regionEffect", () => {
  const base = { preset, stim: "none" as const, side: "L" as const, healthy: 2.2, als: 3.8, pulse: 5.4 };
  const say = (region: string, step: number, o: object = {}) => regionEffect({ ...base, region, step, ...o }).join(" ");
  it("says nothing is changed at the healthy step", () => {
    expect(say("Precentral_L", 0)).toContain("healthy baseline");
  });
  it("gives activity numbers for a motor area only where the signature claims them", () => {
    expect(say("Precentral_L", 2)).toContain("3.8 times a second, against 2.2");
    expect(say("Precentral_L", 3)).not.toContain("3.8");
    expect(say("Frontal_Mid_2_L", 2)).not.toContain("3.8");
  });
  it("says how much calming input is removed: half at setting 1, all from setting 2", () => {
    expect(say("Precentral_L", 1)).toContain("removes half of its background calming input");
    expect(say("Precentral_L", 2)).toContain("removes all of its background calming input");
    expect(say("Precentral_L", 5)).toContain("removes all of its background calming input");
  });
  it("describes an untargeted area's connections as weaker only once something is weakened", () => {
    expect(say("Cuneus_L", 2)).toContain("does not change this area at this setting");
    expect(say("Cuneus_L", 2)).not.toContain("halved");
    expect(say("Cuneus_L", 3)).toContain("connections to the lit areas are halved");
  });
  it("describes both changes where a motor area is overactive and weakened", () => {
    const t = say("Precentral_L", 3);
    expect(t).toContain("background excitatory input");
    expect(t).toContain("halves");
  });
  it("says when a later group's connections will be weakened", () => {
    expect(say("Rectus_L", 2)).toContain("It has not done that at this setting");
    expect(say("Rectus_L", 3)).toContain("connections to the lit areas are already halved");
    expect(say("Rectus_L", 3)).not.toContain("has not done that");
    expect(say("Rectus_L", 3)).toContain("from severity setting 5");
    expect(say("Rectus_L", 5)).toContain("halves");
  });
  it("does not call an area unaffected when the model never targets it", () => {
    const t = say("Cuneus_L", 5);
    expect(t).toContain("does not target this area");
    expect(t).toContain("does not mean ALS leaves it alone");
  });
  it("reports the pulse response for the stimulated area only", () => {
    expect(say("Precentral_L", 0, { stim: "tms" })).toContain("5.4");
    const other = say("Precentral_R", 0, { stim: "tms" });
    expect(other).not.toContain("5.4");
    expect(other).toContain("left motor area");
    expect(say("Precentral_L", 0)).not.toContain("pulses");
  });
  it("keeps the settings caveat on the pulse response in ALS", () => {
    expect(say("Precentral_L", 2, { stim: "tms" })).toContain("does not confirm what happens in patients");
  });
  it("never uses the words banned by ADR 0009", () => {
    for (const region of ["Precentral_L", "Precentral_R", "Frontal_Mid_2_L", "Rectus_L", "Cuneus_L"])
      for (let step = 0; step <= 5; step++) for (const stim of ["none", "tms"] as const)
        expect(say(region, step, { stim })).not.toMatch(BANNED);
  });
});

import { spectrumPoints } from "./model";
import { expect as expectS, test as testS } from "vitest";
testS("spectrum curve: log height against the shared range, cut at maxHz", () => {
  const [a, b] = spectrumPoints([0, 10, 20, 50], [[1, 10, 100, 999], [10, 10, 10, 999]], 40);
  expectS(a).toEqual([[0, 0], [0.25, 0.5], [0.5, 1]]);
  expectS(b).toEqual([[0, 0.5], [0.25, 0.5], [0.5, 0.5]]);
});
testS("spectrum curve: zero power and a flat curve stay finite", () => {
  expectS(spectrumPoints([0, 10], [[0, 0]], 40)[0].flat().every(Number.isFinite)).toBe(true);
});
