# equation-graph-rca

**Model-based root cause analysis for physical wear faults in batch Modelica processes.**

> Your sensors disagree with your simulation. *Which physical parameter drifted, and by how much?*
> This tool answers that — using **only your existing simulation model**, with no historical
> fault data, no labelled examples, and no separate fault model.

---

## The problem

A batch process (tanks, pipes, pumps, valves) runs and you record its sensors. You also have a
first-principles **Modelica** model of the same process. The two disagree — something has worn:
a pipe roughened, a port eroded, a valve loss-coefficient drifted. You want the **cause**, not
just an alarm.

The method treats the simulation model as the *forward operator* and inverts it:

```
        ΔV(t)      ≈        S(t)        ·     ΔP
   ┌───────────┐      ┌──────────────┐    ┌────────┐
   │ measured  │      │ sensitivity  │    │ unknown│
   │  minus    │   =  │  ∂sensors/   │ ·  │ param  │
   │ simulated │      │  ∂parameters │    │ drifts │
   └───────────┘      └──────────────┘    └────────┘
```

`S(t)` is computed by perturbing each candidate parameter in the model and measuring the sensor
response along the nominal trajectory. Inverting `ΔV ≈ S·ΔP` for a **sparse** `ΔP` yields a
ranked list of likely root causes — with uncertainty and an honest "these two are
indistinguishable" report.

The Three_Tanks test case: three tanks drain through pipes under gravity until they equalise.

![Nominal trajectory](docs/figures/trajectory.png)

---

## Why it's worth your attention

| Advantage | What it means in practice |
|---|---|
| 🧩 **No data required** | Works in the data-sparse regime where ML diagnosis can't: no fault history, no labels. The physics *is* the training set. |
| 🎯 **Pinpoints parameters, not just "anomaly"** | Output is `pipe2.roughness drifted +18%`, ranked against every other candidate — not a binary alarm. |
| 📊 **Honest uncertainty** | A residual bootstrap reports *selection frequency* (how noise-stable each pick is) and a STABLE / AMBIGUOUS / UNEXPLAINED confidence flag. |
| 🔍 **Identifiability-aware** | When two parameters are physically indistinguishable by your sensors, it says so (equivalence classes) instead of guessing — and tells you where an extra sensor would help. |
| 📏 **Validated against baselines** | Every number is reported with 95% confidence intervals and compared to a random-chance baseline and a Ridge baseline — no cherry-picking. |
| 🔄 **Model-agnostic** | Swap the YAML config to point at another Modelica model; the maths (Stages 2–9) is unchanged. |
| ⚡ **Cheap** | A handful of extra OMC simulations (cached). No GPU, no training loop. |

---

## Results on Three_Tanks

We benchmark on **75 stratified fault cases** (1, 2, 5, and 7 simultaneous faults), each a fresh
simulation of the model with a *known* parameter drift injected and **realistic measurement noise
added** to the sensors. The method ranks **14 candidate parameters** (3 tank cross-areas, 3 port
diameters, 3 inflow + 3 outflow loss coefficients, 2 pipe roughnesses) — narrowed automatically
from 239 model parameters by structural and magnitude screening.

![Ranking performance](docs/figures/method_comparison.png)

**How often is the true cause near the top of the ranking (out of 14 candidates):**

| Ranking method | Hit@1 | Hit@3 | Hit@5 | MRR | MAP |
|---|---|---|---|---|---|
| **cosine (this method's primary)** | **75%** | **93%** | **96%** | **0.84** | **0.71** |
| prior-weighted (greedy OMP scoring) | 43% | 75% | 85% | 0.61 | 0.48 |
| Ridge baseline | 44% | 69% | 84% | 0.61 | 0.53 |
| random chance | 17% | 36% | 59% | 0.35 | 0.30 |

### What this says (honestly)

- **The true root cause is the #1 of 14 candidates in 75% of cases, and in the top-3 in 93%** —
  comfortably above the Ridge baseline and roughly **4× the random-chance** Hit@1 of 17%.
- **The scoring rule matters more than anything else.** Ranking columns by *scale-free correlation*
  (cosine) with the deviation nearly **doubles** Hit@1 over the prior-scale-weighted scoring that a
  naïve greedy OMP uses (75% vs 43%). The prior-weighted rule over-favours parameters with a wide
  assumed range; the cosine rule judges each candidate purely on how well its *signature shape*
  matches the data.
- **These numbers already include sensor noise.** They are not a noise-free best case.
- **Multi-fault performance, measured honestly.** Using *Mean Average Precision* (which corrects
  for the fact that hitting *any* of many faults is easier by chance), the method beats random at
  every fault count, but its margin shrinks as faults pile up — the expected, truthful trend:

![Multi-fault MAP](docs/figures/map_degradation.png)

- **It knows what it can't know.** The three tanks are structurally symmetric, so some parameters
  (e.g. a port's diameter vs. its loss coefficient, or the same role across tanks) produce nearly
  identical sensor signatures. The method groups these into **equivalence classes** and reports
  "it's one of these" rather than bluffing a single answer. Exact-parameter Hit@1 is 69%; crediting
  a structurally-indistinguishable sibling raises it to 75%.

### The honest caveat (please read)

The "real" measurements in this benchmark are produced by perturbing **the same model** used for
diagnosis (an *inverse crime*): there is no model-form error, no unmodelled physics. Real-world
performance will be **lower** because real plants deviate from their models in ways this test cannot
capture. We add measurement noise, baselines, and confidence intervals to make the evaluation as
honest as possible *within* that limitation — but treat these figures as an **upper bound**, not a
field guarantee. Validating against true measured data is the natural next step.

---

## How it works (one screen)

```
Structure extraction   — OMC dumpXMLDAE → equation dependency graph → influence table
        ↓                 (auto-screens 239 → 52 candidates structurally, for free)
Sensitivity S(t)       — central finite differences, one ±δ pair per parameter (cached)
        ↓                 (magnitude screen 52 → 14; wear-only filter drops constants like gravity)
Automatic priors       — geometry / degradation / operating classes from parameter names
        ↓
Phase segmentation     — control-event detection + PELT, with transient down-weighting
        ↓
Deviation + alignment  — ΔV = real − nominal; σ estimated ONLY from the clean nominal run
        ↓
Inversion              — sparse greedy OMP (explanation) + full cosine ranking (diagnosis)
        ↓                 + Ridge baseline + optional iterative re-linearization (nonlinearity)
Identifiability        — equivalence classes from sensitivity-column collinearity
        ↓
Bootstrap UQ           — residual bootstrap → selection frequencies, confidence flag
        ↓
Linearity guard        — χ² test: is the leftover residual just noise, or a missed cause?
        ↓
Validation + report    — Hit@k / MAP with 95% CIs vs baselines → single HTML report
```

The engine is the **sensitivity matrix** `S(t)` — each candidate parameter's "fingerprint":
how every sensor responds, over time, when that parameter drifts. Diagnosis is finding which
fingerprint(s) best match the observed deviation. When two fingerprints look alike (rows that
track each other below), the parameters are *equivocal* and get grouped into one honest answer.

![Sensitivity fingerprints](docs/figures/S_heatmap.png)

A deeper, fully-motivated walkthrough of every stage (and *why* each choice was made) is in
**[docs/METHOD.md](docs/METHOD.md)**.

---

## Quick Start

### Prerequisites
- Python 3.10+
- OpenModelica (OMC) installed — set `OPENMODELICAHOME` (e.g. `D:\Modelica`)
- OMC-only backend (FMUs fail on fluid-model IF97 initialisation and hide the equation structure)

### Install
```bash
pip install -e .          # or: make install
```

### Run end-to-end on Three_Tanks
```bash
# 1. Nominal simulation + structure extraction
python -m equation_graph_rca nominal     --config configs/three_tanks.yaml

# 2. Sensitivity matrix S(t)  (cached afterwards)
python -m equation_graph_rca sensitivity --config configs/three_tanks.yaml

# 3. Diagnose an injected fault (cosine + prior rankings, with noise + re-linearization)
python -m equation_graph_rca rca --config configs/three_tanks.yaml \
       --fault-params "pipe2.roughness" --fault-magnitude 0.15

# 4. Full benchmark (Hit@k / MAP vs baselines, with CIs) + HTML report
python -m equation_graph_rca benchmark --config configs/three_tanks.yaml
python -m equation_graph_rca report    --config configs/three_tanks.yaml

# …or everything at once:
make run-all
```

The consolidated report lands at `results/<run_id>/report.html`; benchmark figures and CSVs are
under `results/<run_id>/benchmark/`.

### Tests
```bash
make test        # or: pytest tests/ -v
```
All **79** unit tests pass without OMC installed (pure-Python synthetic fixtures).

---

## When it works — and when it doesn't

| Scenario | Effect | Mitigation |
|---|---|---|
| Wear/fault ≲ 30% of nominal | ✅ Sweet spot — linear approximation holds | — |
| Fault ≫ 30% (e.g. blockage) | Linearity violated, ranking degrades | Linearity guard flags it; iterative re-linearization |
| True cause not in candidate set | High residual → UNEXPLAINED flag | Widen candidates; trust the flag |
| Structurally symmetric system | Indistinguishable parameters | Reported as equivalence classes; add a sensor |
| Model itself is wrong | Systematic bias in S → wrong ranking | **Not handled** — needs real-data validation |
| Smooth/short trajectory | Weak excitation, many ties | Longer or more dynamic batch |

The method is **diagnostic support**, not an oracle: it narrows ~hundreds of parameters to a
short, ranked, uncertainty-tagged shortlist for an engineer — and is candid about its blind spots.

---

## Repo structure

```
src/equation_graph_rca/
├── config/          # Typed dataclasses + YAML loader
├── structure/       # OMC interface, graph builder, parameter classifier
├── simulation/      # OMC backend, measurement-noise injection
├── sensitivity/     # Central FD S(t), two-stage screening
├── priors/          # Scale + sign priors from parameter names
├── phases/          # Event detection + PELT change points
├── deviation/       # σ estimation (nominal-only), alignment
├── inversion/       # greedy OMP, Ridge, cosine/prior ranking, re-linearization
├── identifiability/ # Equivalence classes via collinearity
├── uncertainty/     # Residual bootstrap, confidence indicator
├── validation/      # Test generator, metrics (Hit@k, MAP, Wilson CIs), linearity guard
├── visualization/   # All plots + HTML report
└── pipeline.py      # CLI orchestrator
configs/             # One YAML per model
tests/               # 79 unit tests + E2E smoke test
docs/METHOD.md       # Full methodology, stage by stage, with rationale
```

## Adding a new model
1. Drop the `.mo` file in `Simulation_Models/`
2. Copy `configs/three_tanks.yaml` → `configs/my_model.yaml`
3. Set `model.name`, `model.model_name`, `model.mo_file`, `model.sensors`, `model.sensor_noise`
4. `make run-all CONFIG=configs/my_model.yaml`

Candidates are auto-discovered from the equation graph; the per-class prior patterns and phase
signals can be tuned in the YAML if your model uses different naming.

## Key configuration

| Parameter | Default | Meaning |
|---|---|---|
| `sensitivity.perturbation_frac` | 0.01 | Finite-difference step (1% of nominal) |
| `sensitivity.n_timepoints` | 50 | Sampled trajectory points for S(t) |
| `inversion.explained_share_target` | 0.95 | OMP stop threshold (explanation) |
| `inversion.refine_iterations` | 1 | Iterative re-linearization steps (0 = off) |
| `identifiability.collinearity_threshold` | 0.99 | Cosine sim. above which params are "equivocal" |
| `bootstrap.n_bootstrap` | 200 | Residual-bootstrap replicates |
| `validation.inject_measurement_noise` | true | Add sensor noise to pseudo-real benchmark data |

See `src/equation_graph_rca/config/settings.py` for all documented fields.

## Reused code
The OMC interface, graph builder, and backend abstraction are adapted from the companion project
**Sim2DBN**. The key reused insight: OMC's `dumpXMLDAE` exposes the flat equation system and
adjacency, enabling structural pre-screening of candidates before any expensive simulation.

## License
MIT — see [LICENSE](LICENSE).
