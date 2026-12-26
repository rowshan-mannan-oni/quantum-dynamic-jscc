# Run plan

Which runs to do, in what order, and what each one buys. `RUNS.md` is the cookbook — every
flag and what it does. `Quantum_JSCC_Plan.md` is the research design. **This is the queue.**

Last revised 2026-08-02.

---

## Where things actually stand

| | State |
|---|---|
| Site A — policy | trained, 400 epochs, `--seed 0 --val_size 2000`. **At parity**: rate 0.437→0.256 against classical 0.492→0.254, PSNR within 0.05 dB over 6–14 dB, at 2,141 params against 21,253 |
| Site B — projection | implemented and tested, **not trained** |
| Site C — decoder | implemented and tested, **not trained** |
| Classical reference | **the protocol gap** — see below |
| Matched controls | none trained, at any site |
| Circuit diagnostics | `metrics.csv`, from `site-b-projection` onward |

### The one thing blocking everything

`Checkpoints/C16_L2_1.0_re_0.0015_hard/` is a **converted Kaggle checkpoint** with no `opt.txt`.
The notebook that trained it records the same 400-epoch schedule, learning rates, batch size and
reward weight as this plan, but seed 1234, no validation split and a separate implementation of the
code. The invariants below are `--seed 0 --val_size 2000`, so
§5's "identical dataset, splits, data order and seeds" does not hold against it. Every
comparison made so far, including site A's, is indicative rather than like-for-like.

**Run 1 below fixes this once and is then shared by every site.** Nothing else in the queue is
worth starting first, because everything downstream is measured against it.

---

## Invariants — the same on every run in this plan

```
--seed 0 --val_size 2000 --lambda_reward 1.5e-3 --lambda_L2 1.0 --select hard --C_channel 16
--n_qubits 8 --vqc_layers 2        # quantum arms
--num_workers 4                    # Linux only; must stay 0 on Windows
```

Change any of these and the run is not comparable to the rest, and only some of them appear in
the folder name — `RUNS.md`'s "which flags decide the folder" table is the authority on which.

**Branch matters too.** `site-b-projection` has the projection site and the diagnostics;
`site-c-quantum-link` adds the decoder. A run started from `main` has neither and will fail
site validation, which is the guard working.

---

## The queue

Hours are measured on an **RTX 4070 Laptop** (classical = 30 s/epoch). The RTX 3090 box should
be faster; a Kaggle T4 is slower, roughly 1.5–2.5×, and caps sessions at 12 h.

| # | Run | Flags beyond the invariants | Cost | What it buys |
|---|---|---|---|---|
| **1** | Classical reference | *(none)* | **3.3 h** | Unblocks every comparison. Shared by all sites — train once, never again |
| **2** | Site B quantum | `--quantum_site projection` | **7.3 h** | The headline: transmitted symbols produced by a circuit |
| **3** | Site B matched | `--matched_site projection` | **4.0 h** | Answers "you just shrank the layer" at the site the contribution rests on |
| **4** | Quantum link | `--quantum_site projection,decoder` | **12.7 h** | Both ends of the channel are circuits. The strongest claim available |
| **5** | Site C quantum | `--quantum_site decoder` | 7.2 h | Receive-side alone; completes the §2 map |
| **6** | Site A matched | `--matched_site policy` | 4.0 h | Retrospectively hardens the site A result already in hand |

**Runs 1–3 are the critical path** — 14.6 h, and they produce a defensible three-arm result at
the headline site. Everything after is expansion.

Run 4 does not fit in one Kaggle session at any plausible T4 speed. Attach the previous
`Checkpoints/<run>/` as an input and the notebook resumes automatically.

### Order, and why

1 first because it is shared and blocking. Then 2 before 3, because if site B is catastrophic
the matched control is measuring the wrong question and the queue should be reconsidered rather
than continued. Then 4, because the link is the interesting claim and run 2 tells you whether
it is worth 12.7 h. 5 and 6 fill in the map and can wait.

---

## Gates — read these before starting the next run

After every quantum run, open `metrics.csv` in the run folder. Training already warns on the
two fatal cases, but these are the numbers to look at deliberately.

| Column | Healthy | Act if |
|---|---|---|
| `rate_entropy` | > 0.5, max is 2.32 | **0** — the policy stopped adapting; the run is a fixed-rate codec |
| `*_saturation` | < 0.2 | **> 0.5** — the angle encoder is pinned, as it was at 82% in the first policy run |
| `*_grad_var` | stable, or slowly falling | falling **orders of magnitude** while the loss is still high — barren plateau |
| `*_measure` | 0.2–0.8 | **near 1** — the state sits at the poles and the readout carries little |

Then run section 8 of `Dynamic_JSCC_Kaggle_Projection.ipynb`, or the equivalent locally, for
the rank spectrum.

### What site B's result should look like if the theory is right

Each position emits 16 latent channels from 8 PauliZ expectations, so the transmitted values
span **at most 8 of 16 dimensions**. That is not purely a loss — it is a repetition code, and
the decoder can average noise over the redundant dimensions. So:

> **Predicted:** site B tracks classical at low SNR, where the channel is noise-limited, and
> falls behind at high SNR, where it is dimension-limited.

If the curve does that, it is a result — a concrete, explainable property of an 8-qubit
transmit site, which is exactly the kind of entry §1's map wants. **If it is uniformly poor at
every SNR, the rank story is wrong**, and the readout is worth widening: measuring PauliX and
PauliY alongside Z gives 24 observables from the same 8-qubit state, which is a change to the
readout rather than to the circuit. More qubits is not the escape route — a statevector at
batch 8192 is 17 MB at 8 qubits but 4.3 GB at 16.

### What the link should look like

B constricts the latent to rank 8; C then expands 16→256 through another 8-measurement
circuit. These **do not compound** — composing two rank-8 maps is still rank 8 — so B has
already discarded exactly the dimensions C would.

> **Predicted:** C's marginal cost on top of B is *smaller* than C's cost alone.

Run 5 is what tests that, by giving C's standalone cost to compare against. The real risk at C
is not rank but noise: the classical `Conv3×3` can project onto the signal subspace and
suppress noise in the discarded dimensions, where the circuit has to learn that projection in
its pre-linear.

---

## Seeds

§5 asks for **≥3 seeds** and a reported spread, because one run cannot separate a real effect
from run-to-run noise at these margins. At 38.5 h for one seed across the whole queue, three
seeds of everything is not affordable.

**Do this instead:** run seed 0 across the queue, then add seeds 1 and 2 **only to the arms
carrying a claim** — realistically runs 2 and 3, at 11.3 h per extra seed. State plainly in the
write-up that the remaining arms are single-seed and therefore indicative. A stated limitation
is defensible; an unstated one is the first thing a reviewer finds.

---

## Budget

| | Hours (4070) |
|---|---|
| Critical path, runs 1–3 | 14.6 |
| The link, run 4 | 12.7 |
| Map completion, runs 5–6 | 11.2 |
| **Seed 0, everything** | **38.5** |
| Seeds 1–2 on runs 2 and 3 | +22.6 |

Kaggle's GPU quota is ~30 h/week, so the queue is more than a week of Kaggle alone at T4
speeds. The Linux/3090 box is the horse; use Kaggle for whatever runs in parallel with it.

---

## Deliberately not doing

- **Separate learning rate for circuit angles** (§7). Site A was trained without it, so adding
  it now makes sites incomparable — and the cross-site map is the contribution. Declined
  consciously rather than by drift; revisit only if every site underperforms.
- **Site D (modulation) and F (source encoder).** Not implemented, and both need genuinely
  different module code — D's multiply branch ends in a sigmoid that PauliZ expectations in
  [-1,1] cannot feed, F folds patches rather than positions.
- **Site E (the quantum channel).** Deferred per §2: it changes the task rather than the
  architecture, which muddies the comparison.
- **λ sweep for the rate–distortion curve.** Five points × multi-hour runs per arm. Only worth
  it once one arm is worth characterising in that detail.
