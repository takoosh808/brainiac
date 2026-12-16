<img src="docs/brand/logo-mark.svg" alt="" width="96">

# Brainiac

A free educational website where you change a simulated brain and see what happens. Pick how severe ALS is, send magnetic pulses into the motor area, turn a 3D brain around and pull it apart.

> **Status:** early preview. ALS is the only disorder so far.
>
> **Disclaimer:** Brainiac is for education only. It does not diagnose, make predictions about any person or give medical advice.

## What's in the preview

- A 3D wireframe brain that highlights the areas each setting changes
- Click any brain area to read what it does, with a source, and what the model does to it
- Six severity settings for ALS, from a healthy baseline upward
- Simulated TMS (magnetic pulses) over the left or right motor area
- Activity charts with a plain-language summary
- A citations page listing the sources and every simplification

## How it works

- **The model.** An 80-region whole-brain model built on [neurolib](https://github.com/neurolib-dev/neurolib). Disorder settings and their citations live in [`content/presets.yaml`](content/presets.yaml).
- **The results are precomputed.** Simulations run ahead of time and the site plays them back, so it is a static site with no server.
- **The science is tested.** Where the model's behaviour is uncertain, the pass rules are written down before the test is run. The scripts and logs are in [`spike/`](spike/) and [`tests/`](tests/).

## What it does not show

- Damage developing over time. Each severity setting is a separate simulation.
- The brainstem and spinal cord, where much of the damage in ALS happens. The model covers the cortex only.
- Clinical stages or years. Severity settings are model settings.
- Anything about whether a treatment works.

## Run it locally

You need Python 3.11+ and Node.js. On macOS or Linux, use `.venv/bin/python` in place of `.venv/Scripts/python`.

```sh
# simulator
cd spike
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -e ../engine
cd ..
spike/.venv/Scripts/python pipeline/precompute.py

# website
cd web
npm ci
npm run dev
```

To run the checks: `npm ci` in `packages/learning` and in `web`, then `spike/.venv/Scripts/python check.py` from the root.

## Roadmap

More disorders (stroke, MS, Alzheimer's), predict-then-check learning activities, classroom tools for teachers, and an AI tutor that explains results using only the computed numbers.

## License

Code: [GPL-3.0](LICENSE). The 3D brain shapes are derived from the AAL2 atlas ([Rolls et al. 2015](https://doi.org/10.1016/j.neuroimage.2015.07.075), GNU GPL). three.js is MIT licensed and the Geist font is under the SIL Open Font License.
