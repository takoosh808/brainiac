import { describe, expect, it } from "vitest";
import { activityClaimShown, blockMean, pulseWindowSec, litGroups, pointId, summary, type PresetLite } from "./model";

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
