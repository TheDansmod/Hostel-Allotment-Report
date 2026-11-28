# A Reader's Guide to `nn-nuclear-xs`

This guide walks you through the whole codebase (tests excluded). It assumes you know Python
and some machine learning, but no nuclear physics. Read it top to bottom once. After that, use
the file-by-file section (§6) alongside the code.

Contents:

1. [Overview: what this project is and where it stands](#1-overview)
2. [Nuclear physics primer (only what the code needs)](#2-nuclear-physics-primer)
3. [Data-science context: leakage and why the data phase exists](#3-data-science-context)
4. [Structure of the codebase and the reasons for it](#4-structure-of-the-codebase)
5. [Recommended reading order](#5-recommended-reading-order)
6. [File-by-file walkthrough](#6-file-by-file-walkthrough)
7. [The `build` step end to end, and the output tables](#7-the-build-step-end-to-end)
8. [Tooling: uv, ruff, ty, pytest, CI](#8-tooling)
9. [Subtleties, caveats and known limitations](#9-subtleties-and-caveats)
10. [Next steps to complete the project](#10-next-steps)
11. [Glossary](#11-glossary)
12. [Self-check questions](#12-self-check-questions)

---

## 1. Overview

### 1.1 The goal in one paragraph

Fire a high-energy photon (a gamma ray, γ) at an atomic nucleus. Sometimes the nucleus absorbs
it and then throws out one neutron (n). This is the **(γ,n) reaction**. How likely it is
depends on the photon energy E<sub>γ</sub>, and that likelihood, as a function of energy, is
the **cross section** σ(γ,n)(E<sub>γ</sub>). The project wants a neural network that predicts
this curve for **lanthanide** nuclei (elements 57–71, La to Lu), **including isotopes that have
never been measured**. The inputs are nuclear-physics quantities that are known (or can be
computed) for any nucleus. The training targets are the experimental measurements in the
international EXFOR database.

### 1.2 Project history (this explains why the code looks the way it does)

1. **Thesis (on `origin/main`).** A small feed-forward network was trained on about 10
   lanthanide nuclei from hand-built spreadsheets, using RIPL model parameters as inputs. It
   claimed to show that the network "learns" level-density physics, and that one
   level-density model (EGSM) beats the others.
2. **Review (README §"Project Review and Plan (2026-11-23)").** A detailed audit found
   physics errors (level density taken for the wrong nucleus, half of the GDR thrown away),
   **data leakage** (the input GDR parameters had been fitted to the very data being
   predicted), dirty data (points below threshold, partial cross sections mixed with total
   ones, unnormalised experiments), and ML errors (hyper-parameters tuned on *training* loss,
   one test nucleus, no error bars).
3. **BB-NN data phase (README §"BB-NN Data Phase (2026-11-24)", the current commit).** The
   whole **data pipeline** was rebuilt from scratch. It is reproducible, physically checked
   and free of leakage, and it is designed to feed the thesis-style "black-box neural network"
   (BB-NN). **No model is trained in this codebase yet.** That is the next phase (§10).

So what you are reading is, in practice, **a data-engineering codebase**. It turns raw
nuclear databases into one clean, model-ready table: `data/processed/bbnn_points.parquet`.

### 1.3 What the pipeline produces (current numbers)

From the built data (`data/processed/manifest.json`):

| Quantity | Value |
|---|---|
| kept (γ,n) data points | 14,561 |
| data sets (one EXFOR table each) | 333 |
| experiments (EXFOR entries) | 119 |
| target nuclei with data | 107 (Z = 40…83) |
| of which lanthanides | 39 (the thesis used 10) |
| model input features | 67 by default, 87 with the optional fitted level-density parameters |

### 1.4 The pipeline at a glance

```
           ┌──────────── fetch ────────────┐  ┌──────────────────── build ─────────────────────┐  ┌─ validate ─┐
GitHub ───►│ EXFOR json (sparse git clone) │─►│ parse EXFOR → classify → select → check →      │─►│ compare to │
(pinned    │ RIPL-4 files (HTTP)           │  │ normalise  ┐                                   │  │ IAEA's own │
 commits)  │ RIPL-3 files (vendored)       │  │            ├─► add target/residual features ─► │  │ parsing    │
           │ SHA-256 checked vs lock file  │  │ masses, deformations, GDR, level densities ┘   │  │ (exfortables)
           └───────────────────────────────┘  └────────────────────────────────────────────────┘  └────────────┘
                   data/raw/                    data/interim/  →  data/processed/ (+ reports/)
```

---

## 2. Nuclear physics primer

Read this before the `physics/` folder. Each subsection says which code depends on it.

### 2.1 Nuclei, isotopes and notation

- A nucleus contains **Z protons** and **N neutrons**. **A = Z + N** is the mass number.
- Z fixes the **element** (Z = 62 is samarium, Sm). Nuclei with the same Z but different N are
  **isotopes**: Sm-144, Sm-148, Sm-149, …
- Notation: "Sm-149", "¹⁴⁹Sm" or "(Z=62, A=149)" all mean the same thing. In code this is
  `Nuclide(z=62, a=149)` (`physics/nuclide.py`).
- **Lanthanides** are Z = 57–71 (La, Ce, Pr, Nd, Pm, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb, Lu).
  In code: `LANTHANIDES_Z = (57, 71)`.
- **Stable** nuclei occur in nature, and their **natural abundance** (the % share within the
  element) is tabulated. Unstable (radioactive) nuclei cannot easily be made into targets, so
  the "prediction set" is the stable nuclei plus any that have been measured.
- **Even/odd**: nuclei with even Z and even N are more tightly bound (pairing). This is why
  `z_odd` and `n_odd` are features.

### 2.2 Energies, masses and separation energies (thresholds)

- Nuclear energies are measured in **MeV** (mega-electron-volts). The photons here have
  4–30 MeV.
- A nucleus weighs slightly less than its separate protons and neutrons. The difference is
  the binding energy. Mass tables (AME2020) list the **mass excess Δ** of each nucleus in MeV.
- The **neutron separation energy S<sub>n</sub>** is the energy needed to pull one neutron out:

  S<sub>n</sub>(Z,A) = Δ(Z,A−1) + Δ<sub>neutron</sub> − Δ(Z,A)

  Likewise **S<sub>2n</sub>** (remove two neutrons) and **S<sub>p</sub>** (remove a proton).
  For lanthanides, S<sub>n</sub> ≈ 6–9 MeV and S<sub>2n</sub> ≈ 13–17 MeV.
- These are **thresholds**. Below S<sub>n</sub> the photon simply does not have enough energy
  to knock a neutron out, so **σ(γ,n) = 0 exactly**. Above S<sub>2n</sub>, the nucleus can
  instead emit *two* neutrons, (γ,2n), which takes probability away from (γ,n).
- Code: `physics/thresholds.py` computes all three from a mass table. The constants
  Δ<sub>n</sub> and Δ<sub>H</sub> are in `physics/constants.py`.

### 2.3 Cross section

- The cross section σ is an effective "target area" that measures how likely a reaction is.
  Its unit is the **barn** (1 b = 10⁻²⁸ m²). The code always uses **millibarn (mb)**. For
  heavy nuclei the (γ,n) peak is a few hundred mb.
- σ(E) is a curve over energy. One measured point is (E, σ, dσ), where dσ is the uncertainty.

### 2.4 What happens in a (γ,n) reaction: absorption, then decay

Think of it in two steps:

1. **Absorption.** The nucleus absorbs the photon and becomes highly excited, with excitation
   energy E\* = E<sub>γ</sub>. How likely the absorption is is the **photoabsorption cross
   section σ<sub>abs</sub>(E)**.
2. **Decay.** The excited nucleus "boils off" its energy. It can emit a neutron (if
   E > S<sub>n</sub>), a gamma ray, a proton, two neutrons (if E > S<sub>2n</sub>), and so on.
   Which happens is a competition between rates (widths Γ):

```
σ(γ,n)(E) ≈ σ_abs(E) × Γ_n / (Γ_n + Γ_γ + Γ_p + Γ_2n + …)
                         └────── branching ratio P_n(E) ──────┘
```

What this means in practice:
- **Just above S<sub>n</sub>** neutron emission is barely possible, so gamma emission competes
  and P<sub>n</sub> < 1. This "threshold region" is where **level densities** matter most
  (§2.6).
- **From about S<sub>n</sub>+1 MeV up to S<sub>2n</sub>**, neutron emission wins almost
  completely: **σ(γ,n) ≈ σ<sub>abs</sub>**. The code uses this window to judge GDR models
  (`exploration/gdr_source_comparison.py`).
- **Above S<sub>2n</sub>**, (γ,2n) takes over part of the probability.
- For **Z < 40**, proton emission competes more. For **Z > 83** (actinides), the nucleus can
  fission. This is why the scope is 40 ≤ Z ≤ 83 (`config/data.py: Scope`).

### 2.5 The Giant Dipole Resonance (GDR): the big bump

- σ<sub>abs</sub> for heavy nuclei is dominated by one broad peak around 12–16 MeV, the
  **Giant Dipole Resonance**. Picture all the protons sloshing back and forth against all the
  neutrons. The photon's electric field drives this oscillation ("E1", electric dipole).
- The peak is well described by a **Lorentzian** (a resonance curve) with three parameters:
  **energy E<sub>r</sub>** (peak position), **width Γ** (how broad), and **strength σ<sub>r</sub>
  or S** (how tall).
- **SLO** (Standard Lorentzian) has a constant width. **SMLO** (Simplified Modified
  Lorentzian) lets the width grow with energy, Γ(E) = Γ<sub>r</sub>·E/E<sub>r</sub>, which fits
  better. Both are in `physics/gdr.py: photoabsorption_cross_section`.
- **Deformed nuclei have two peaks.** Many lanthanides are not spherical but rugby-ball shaped
  (*prolate*). The oscillation along the long axis has a lower frequency, and the two
  oscillations across the short axes have a higher one. So the GDR splits into **two
  Lorentzians**: the lower one carries 1/3 of the strength and the upper one 2/3 (reversed for
  *oblate*, pancake shapes). The amount of deformation is the number **β<sub>2</sub>**
  (≈ 0 spherical, ≈ 0.3 strongly deformed). The thesis used only the first component and so
  **threw away about 2/3 of the strength** for deformed nuclei. The new code always uses both.
- **TRK sum rule.** Quantum mechanics fixes, roughly, the *area* under the E1 absorption
  curve: ∫σ dE ≈ 60·NZ/A mb·MeV (Thomas–Reiche–Kuhn). Real nuclei reach about 1.2× this.
  The code uses it as (a) the strength normalisation of the systematics, and (b) a sanity
  check: a data set whose integral exceeds 1.5× TRK is physically impossible
  (`datasets/photoneutron.py: _trk_violations`).
- **Photon strength function (PSF), f<sub>E1</sub>(E).** This is the same information as
  σ<sub>abs</sub>, in a different normalisation: σ<sub>abs</sub> = 3(πħc)²·E·f<sub>E1</sub>.
  Code: `physics/gdr.py: psf_to_cross_section` and the constant `PSF_TO_SIGMA_MB_MEV2`.

**Three ways to get GDR parameters for a nucleus**. This distinction is the heart of the
leakage issue:

| Source | How it is obtained | Exists for unmeasured nuclei? | Used here as |
|---|---|---|---|
| **Experimental fits** | Lorentzians fitted to that nucleus's measured photoneutron data | **No** | reference only (leaky) |
| **Systematics** (Plujko 2018) | global formulas in (Z, A, β<sub>2</sub>) calibrated across all nuclei | yes | **primary feature** |
| **Microscopic D1M+QRPA** (Goriely 2019) | computed from a quantum many-body model of the nucleus; tabulated per nucleus in RIPL | yes | complementary feature |

Two different β<sub>2</sub> sources appear: **FRDM2012** (a global mass model that predicts
the shape of every nucleus) and **deflib** (the effective deformation RIPL itself uses with
the systematics, taken from measured quadrupole moments where available). Neither depends on
photonuclear data. Both are used, giving "gdr" (deflib) and "gdrf" (FRDM) feature variants.

### 2.6 Level density: how many states are available

- A nucleus at excitation energy U can sit in many different quantum states. The **level
  density ρ(U)** is the number of states per MeV at that energy, and it grows roughly
  exponentially with U. **N(U)** is the cumulative number of states below U.
- Why it matters for (γ,n): after the neutron leaves, the **residual nucleus (A−1)** is left
  with excitation energy U ≤ E<sub>γ</sub> − S<sub>n</sub>. The more final states it has
  available there, the more likely neutron emission is (more "phase space"). Gamma emission
  competes, and that depends on the level density of the **target/compound nucleus A** near
  E<sub>γ</sub>. **So both A and A−1 matter, in different roles.** The thesis used only the
  target's parameters. The new code has `target_*` and `residual_*` columns everywhere.
- **Models**:
  - **BSFG** (Back-Shifted Fermi Gas), **CT** (Constant Temperature), **EGSM** (Enhanced
    Generalised Superfluid Model) are formulas with a few parameters. Those parameters are
    *fitted* to experimental data: neutron resonance spacings **D<sub>0</sub>** (from neutron
    capture experiments, *not* photonuclear data) and counts of known low-lying levels.
  - **Microscopic tables (BSkG3 + combinatorial)** are computed from theory for every nucleus,
    tabulated in RIPL-4 per element (`z062.tab` etc.). These are the default features here
    because they exist for all nuclei, including unmeasured residuals.
- In RIPL, a fitted-LD table row is keyed by the **compound nucleus** formed by n + (A−1). The
  thesis attached that row to the wrong nucleus. The new code attaches each row to the
  nucleus it describes (`features/nuclides.py: _fitted_ld`).
- Code: `physics/level_density.py` (the tabulated ρ and N with interpolation),
  `sources/ripl.py: load_level_density_tables`.

### 2.7 How (γ,n) is measured, and why the data are messy

This is needed to understand `sources/exfor_json.py` and `datasets/photoneutron.py`, the two
largest files.

**Photon sources** (`source_class` in the code):

| Code class | What it is | Notes |
|---|---|---|
| `LCS` | Laser Compton scattering: laser light bounced off a fast electron beam | nearly single-energy photons, flux measured absolutely; **the reference scale** |
| `ARAD` | Positron annihilation in flight (Livermore, USA; Saclay, France; 1960s–80s) | quasi-monoenergetic; most of the classic data |
| `BREMS` | Bremsstrahlung: electrons stopped in a target emit a *continuous* photon spectrum | σ(E) must be *unfolded* from yields; otherwise only flux averages |
| `TAGGED` | Tagged bremsstrahlung: the photon energy is inferred from the scattered electron | |
| `CAPTURE-GAMMA` | Discrete gamma lines from capture reactions | |

**What quantity was actually measured.** The detectors count neutrons, and a reaction can emit
1, 2, 3… neutrons. Experiments therefore report different combinations:

| EXFOR code | Name in code (`Quantity`) | Meaning |
|---|---|---|
| `(G,N)` | `gn` | exactly one neutron: σ(γ,1n). This is what we want. |
| `(G,N)+(G,N+P)` | `gn+gnp` | one neutron, plus one neutron and a proton. Livermore/Saclay's "(γ,1n)". (γ,np) is negligible for Z ≥ 40, so this is accepted as σ(γ,n). |
| `(G,2N)` | `g2n` | two neutrons. Not a target; used only for consistency checks. |
| `(G,X)0-NN-1` | `xn` | neutron **yield**: σ(γ,1n) + 2σ(γ,2n) + 3σ(γ,3n)… |
| `(G,X)0-NN-1,UNW` or `(G,SN)` | `sn` | σ(γ,1n) + σ(γ,2n) + … (unweighted) |

**Key trick:** below S<sub>2n</sub>, (γ,2n) is impossible, so `xn` = `sn` = `gn`. The pipeline
therefore keeps yield-type data **only below S<sub>2n</sub> − 1 MeV** (the 1 MeV margin allows
for the beam's energy spread).

**Multiplicity-sorting problems.** To separate 1n from 2n, experiments counted how many
neutrons arrived together. This is error-prone, and Livermore and Saclay disagree by about 10%
systematically. Varlamov et al. proposed physical consistency tests using the *transitional
multiplicities*:
- F<sub>1</sub> = σ(γ,1n)/σ(γ,xn) must be ≤ 1
- F<sub>2</sub> = σ(γ,2n)/σ(γ,xn) must be ≤ ½

Points that violate these (beyond 2σ) are physically impossible and are dropped.

**Things that look like (γ,n) but are not total σ(γ,n)** (rejected):
- **Partial cross sections**: the residual left in a specific state, e.g. an **isomer** (a
  long-lived excited state, written `-M`, `-M2`) or the ground state only (`-G`). These are
  only *part* of the total.
- **Natural targets**: a natural element sample, i.e. a mixture of isotopes (A = 0 in EXFOR).
- **Flux-averaged values**: bremsstrahlung yields averaged over a spectrum, given only versus
  the electron's end-point energy. These are not σ(E).
- **Ratios** to other nuclei, **relative** (unnormalised) values.
- **Evaluations** (`SF9=EVAL`): model-assisted "corrected" data (e.g. Varlamov). Training on
  them would teach the network the model, not nature.

### 2.8 The data sources

- **EXFOR** is the IAEA's international database of experimental nuclear reaction data. Its
  hierarchy: **entry** (5 characters, ≈ one experiment/paper; the first letter is the
  compilation "area", e.g. G, K, L, M) → **subentry** (3 digits; `001` holds shared
  bibliography) → **pointer** (when a subentry holds several reactions). A reaction code such
  as `62-SM-148(G,N)62-SM-147,,SIG` has "SF" fields: SF4 = product nucleus, SF5 = branch (e.g.
  partial), SF6 = quantity (`SIG` = cross section), SF8 = modifiers (`BRS`, `BRA`, `AV`, …),
  SF9 = data type (`EVAL`, `DERIV`). Each data table has a DATA block (one row per point) and a
  COMMON block (values shared by all rows). The project uses the JSON version
  (`IAEA-NDS/exfor_json`). In the code, **`dataset_id` = `entry-subentry-pointer`**.
- **RIPL** (Reference Input Parameter Library, IAEA) is a curated library of model inputs:
  masses (AME2020, FRDM2012), abundances, GDR parameters and PSF tables, level densities.
  RIPL-4 is on GitHub. Two RIPL-3 files are vendored (committed) because the IAEA web server
  blocks automated downloads. `riplpy` is the IAEA's Python reader for the fixed-format files.
- **exfortables_py** is the IAEA's own tabulation of EXFOR. It is used only to cross-check the
  parsing.
- **TALYS** is the standard open-source nuclear reaction code. Given a nucleus, it computes
  σ(E) from the physics models above. It is not needed for the data, but it will be the
  baseline to beat.

---

## 3. Data-science context

### 3.1 Target leakage (the most important idea in this repo)

If an input feature was computed **from the target values**, the model can "cheat". The thesis
gave the network experimental GDR parameters, i.e. a Lorentzian fitted to the very σ(E) points
it then predicted. The network only had to learn "evaluate a Lorentzian". It looked accurate
in training, but an **unmeasured** nucleus has no experimental fit, only systematics. So the
test condition differed from deployment. (`llm_discussion/data-leakage.md` explains this at
length, with formulas.)

The fix runs through the code: every feature group in `features/nuclides.py` and
`features/bbnn.py` carries a `data_independent` flag, and only data-independent sources are
used. The cost was measured: the leaky fits match the data with a median RMS log-ratio of
0.16–0.19, against 0.21 for systematics. That is a small loss for honest predictions (README
table under "Which GDR source").

### 3.2 Why per-nucleus features are risky

All points of one nucleus share the same nucleus-level features (Z, A, S<sub>n</sub>,
β<sub>2</sub>, GDR parameters…). The *effective* sample size is the number of **nuclei**
(107), not points (14,561). With many nucleus-level features, the network can treat them as a
fingerprint ("which nucleus is this?") and memorise. Honest evaluation therefore needs
**grouped cross-validation** (leave one nucleus, element or experiment out). This is planned
but not yet implemented (§10).

### 3.3 Mixing experiments: normalisation

Different labs have different overall scale errors (Livermore vs Saclay ≈ 10%). The pipeline
estimates a **multiplicative factor per (institute × photon source)** group by comparing with
LCS data on the same nuclei (§6, `photoneutron.py`), and stores both the raw `sigma_mb` and the
normalised `sigma_norm_mb`.

---

## 4. Structure of the codebase

### 4.1 Tree (tracked files, tests omitted)

```
.
├── main.py                       # thin wrapper → nn_nuclear_xs.cli.main
├── pyproject.toml                # deps, console script, ruff/pytest/coverage/uv settings
├── uv.lock, .python-version      # locked environment (Python ≥ 3.12)
├── .github/workflows/ci.yml      # lint + format + type check + tests (manual trigger)
├── README.md                     # setup, provenance, review, data-phase report
├── llm_discussion/data-leakage.md# background Q&A on leakage, systematics, D1M+QRPA
├── data/
│   ├── sources.lock.json         # SHA-256 of every external file (committed)
│   ├── vendored/ripl3/*.dat      # RIPL-3 BSFG / CT level-density parameters (committed)
│   ├── raw/        (git-ignored) # fetched inputs, never modified
│   ├── interim/    (git-ignored) # parsed tables
│   └── processed/  (git-ignored) # model-ready tables, manifest.json, reports/
├── talys_inputs/   (generated)   # TALYS decks written by `talys-inputs`
└── src/nn_nuclear_xs/
    ├── cli.py                    # argparse sub-commands, exit codes
    ├── pipeline.py               # fetch / build / validate orchestration
    ├── config/                   # frozen dataclasses: every setting has a name
    │   ├── data.py  logs.py  app_config.py
    ├── physics/                  # PURE functions, no I/O
    │   ├── constants.py  nuclide.py  thresholds.py  gdr.py  level_density.py
    ├── sources/                  # talk to the outside world, parse formats
    │   ├── download.py  exfor_json.py  ripl.py  talys.py
    ├── datasets/                 # selection, physical checks, normalisation, schemas
    │   ├── photoneutron.py  schemas.py  validation.py
    ├── features/                 # per-nuclide and per-point feature tables
    │   ├── nuclides.py  bbnn.py
    ├── exploration/              # one-off analyses, not part of the pipeline
    │   ├── gdr_source_comparison.py  exfor_master_crosscheck.py  misc.py
    └── utils/logger_setup.py     # loguru + rich logging
```

### 4.2 Why it is structured like this

**Layers with one-way dependencies.** Each layer imports only from layers above it in this
list:

```
config        (settings only; imports nothing from the project)
  ↓
physics       (pure maths: Z, A, energies → numbers; no files, no network)
  ↓
sources       (download + parse external formats into DataFrames / physics objects)
  ↓
datasets, features   (decisions: what to keep, how to normalise, what to feed the model)
  ↓
pipeline      (wires everything together, writes files)
  ↓
cli / main.py (user entry point)
```

Reasons:

- **Testability.** `physics/` has no I/O, so it can be unit-tested against published numbers
  (AME separation energies, RIPL GDR tables) with no network or data.
- **Separating "reading" from "deciding".** `exfor_json.py` *extracts* every photoneutron point
  together with its metadata. It does not decide what is "good". All selection lives in
  `datasets/photoneutron.py`, and every dropped point keeps a `drop_reason`. This makes data
  decisions auditable (see `reports/drop_reasons.csv`).
- **Every data decision is a named config value** (`config/data.py`): Z range, max energy, the
  S<sub>2n</sub> margin, the n-sigma level, the TRK factor, normalisation thresholds… Changing a
  decision means changing one line, and the value is written into `manifest.json`.
- **Immutable config with no import side effects.** The old code created folders on import.
  Now `cfg = AppConfig()` is a frozen dataclass, and only `setup_logging()` touches the
  filesystem.
- **Reproducibility.** Inputs are pinned to git commits, file hashes are locked, the
  environment is locked (`uv.lock`, with `exclude-newer`), outputs are byte-identical, and a
  manifest records the config, code revision and checksums.
- **Data stages** `raw → interim → processed`: raw is never edited, and everything after it is
  regenerable with one command.
- **`exploration/`** isolates throw-away analyses, so the pipeline stays clean. It is excluded
  from coverage.

---

## 5. Recommended reading order

Read in dependency order: small, pure pieces first, then the parts that use them.

| # | File | Why at this point | Time |
|---|---|---|---|
| 1 | `README.md` §"Setup", §"Files/Folders", §"Data Provenance" | the map | 15 min |
| 2 | `main.py`, `cli.py` | what commands exist | 5 min |
| 3 | `config/data.py`, `config/logs.py`, `config/app_config.py` | every knob, with comments explaining the physics choices | 15 min |
| 4 | `physics/constants.py`, `physics/nuclide.py` | vocabulary | 5 min |
| 5 | `physics/thresholds.py` | S<sub>n</sub>, S<sub>2n</sub>, S<sub>p</sub> (§2.2) | 5 min |
| 6 | `physics/gdr.py` | GDR systematics and Lorentzians (§2.5) | 20 min |
| 7 | `physics/level_density.py` | ρ(U), N(U) (§2.6) | 5 min |
| 8 | `pipeline.py` | **skim only**: the overall flow, so the next files have context | 10 min |
| 9 | `sources/download.py` | pinned downloads, lock file | 10 min |
| 10 | `sources/ripl.py` | reading RIPL into DataFrames | 15 min |
| 11 | `sources/exfor_json.py` | EXFOR parsing and reaction classification (§2.7–2.8) | 40 min |
| 12 | `datasets/photoneutron.py` | **the core**: selection, checks, normalisation | 60 min |
| 13 | `datasets/schemas.py` | invariants on the outputs | 5 min |
| 14 | `features/nuclides.py` | per-nucleus features | 20 min |
| 15 | `features/bbnn.py` | per-point features, the final model table | 20 min |
| 16 | `pipeline.py` | **re-read fully** now that every piece is known | 15 min |
| 17 | `datasets/validation.py` | independent cross-check | 10 min |
| 18 | `sources/talys.py` | baseline decks for later | 5 min |
| 19 | `exploration/gdr_source_comparison.py`, `exfor_master_crosscheck.py` | how the design decisions were justified | 15 min |
| 20 | `utils/logger_setup.py` | logging plumbing; optional | 5 min |
| 21 | README §"Project Review and Plan", §"BB-NN Data Phase"; `llm_discussion/data-leakage.md` | the *why* behind everything | 45 min |

Tip: once the data is built (`uv run nn-nuclear-xs build`), open
`data/processed/bbnn_points.parquet` and `data/processed/reports/*.csv` in a notebook while
reading steps 11–16. Seeing the actual rows helps a lot.

---

## 6. File-by-file walkthrough

### 6.1 `main.py` and `cli.py`

**Purpose.** Entry point. `main.py` just calls `cli.main()`. `pyproject.toml` also registers
the console script `nn-nuclear-xs = "nn_nuclear_xs.cli:main"`.

**`cli.py`.**
- `_parser()` defines the sub-commands `fetch`, `build`, `validate`, `all`, `talys-inputs`
  (`--out`, `--lanthanides-only`) and `misc`.
- `main()` parses the arguments, calls `setup_logging()`, then **lazily imports** `pipeline`
  (so `--help` is fast, because pandas, riplpy etc. are not loaded) and dispatches.
- Any exception is logged with its traceback, and the function **returns 1**, so the shell sees
  a failure. (The old code swallowed exceptions and exited 0.)

### 6.2 `config/`

**`data.py`** is the most informative config file. Its comments contain the physics reasoning.
- *Source pins*: `ExforJsonSource` (repo + commit + EXFOR areas G/K/L/M), `ExfortablesSource`,
  `Ripl4Source` (commit + the exact list of files + the per-Z level-density template
  `densities/total/bskg3-comb/z{z:03d}.tab`), `VendoredSource` (paths of the RIPL-3 files).
- `LANTHANIDES_Z = (57, 71)`.
- `Scope`: `z_min=40` (proton emission suppressed above this), `z_max=83` (no fission below
  this), `e_max_mev=30`.
- `ExforSelection`: what counts as total σ(γ,n). `accepted_sf8=(None, "BRS")` (unfolded
  bremsstrahlung accepted; flux averages rejected); `include_evaluated=False`;
  `accept_n_plus_np_sum=True`; `include_xn_below_s2n=True` with `xn_s2n_margin_mev=1.0`;
  unit conversions to mb.
- `QualityRules`: `n_sigma=2` (how many standard deviations make a violation "significant"),
  `trk_bound_factor=1.5`, `min_overlap_points=3`, `min_reference_fraction_of_peak=0.1`,
  `max_impossible_fraction=0.1`.
- `Normalisation`: reference class `LCS`; at least 2 experiments and ≤ 15% relative
  uncertainty before a group factor is applied.
- `DataPaths`: the `data/raw|interim|processed|reports` layout and the lock file path.
- `DataConfig` bundles all of the above.

Note: some fields (e.g. `accept_n_plus_np_sum`) document a decision but are not read anywhere.
The `(G,N)+(G,N+P)` acceptance is hard-coded in `classify_reaction`.

**`logs.py`**: log directory, file and level. **`app_config.py`**: `AppConfig` combines both,
and `cfg = AppConfig()` is the single global instance (immutable, with no side effects).

### 6.3 `physics/constants.py`

Mass excesses of the neutron and hydrogen atom (for separation energies), ħc, the fm² → mb
factor, `PSF_TO_SIGMA_MB_MEV2 = 3(πħc)²×10` (PSF ↔ cross section), `TRK_MB_MEV = 60`, and
`ALPHA2_PER_BETA2 = √(5/4π)` (converts between two deformation conventions).

### 6.4 `physics/nuclide.py`

- `ELEMENTS`: index = Z → symbol.
- `Nuclide(z, a)`: a `NamedTuple` (hashable, so usable as a dict key) with `.n`, `.symbol`,
  `.label` ("Sm-149") and **`gamma_n_residual()` → `Nuclide(z, a-1)`**. That one method
  encodes the target/residual relationship used everywhere.
- `parse_exfor_nuclide("62-SM-148-M")` → `ExforNuclide(62, 148, "M")`. A = 0 means a natural
  target, and `isomer` marks partial reactions.

### 6.5 `physics/thresholds.py`

`separation_energies(mass_table, nuclide)` returns `SeparationEnergies(s_n, s_2n, s_p)` using
the formulas in the module docstring. A missing mass gives `None` instead of crashing. Context:
§2.2.

### 6.6 `physics/gdr.py`

Context: §2.5. Contents:
- `LorentzianModel.SLO / SMLO` and their **systematics coefficients** (Plujko 2018).
- `trk_sum_rule(z, a) = 60·N·Z/A`.
- `mean_gdr_energy(z, a)`: the global formula for the GDR centroid.
- `gdr_systematics(z, a, beta2)` → `GdrParameters`:
  - |β<sub>2</sub>| < 0.0015 → one component (spherical), strength 1.2 TRK.
  - Otherwise compute the axis ratio from β<sub>2</sub>, split the mean energy into
    E<sub>a</sub> (along the axis) and E<sub>b</sub> (perpendicular), widths Γ = c·E<sup>d</sup>,
    and strengths ⅓ and ⅔ assigned by prolate/oblate.
- `GdrParameters.peak_cross_sections()` converts a strength in TRK units into a peak height in
  mb (2·S·TRK/(πΓ)).
- `photoabsorption_cross_section(E, params, model)` sums the Lorentzians (SMLO: the width
  scales with E).
- `psf_to_cross_section(E, f_E1)`.

Per the README, these formulas reproduce all 8,845 RIPL systematics rows, and the line shape
matches RIPL's tabulated SMLO to 0.6%.

### 6.7 `physics/level_density.py`

Context: §2.6. `LevelDensityTable(u, rho, n_cumulative)` validates the grid
(strictly increasing, equal lengths) and offers:
- `log10_rho(u)`: linear interpolation of log₁₀ρ (values outside the grid are clamped; zeros
  are floored at 1e-10).
- `log10_n_cumulative(u)`: log₁₀N, and 0 (only the ground state, N = 1) below the grid.

The module docstring is a compact statement of *why* the residual's N(E−S<sub>n</sub>) and the
target's ρ(E) are the relevant quantities.

### 6.8 `sources/download.py`

- `sha256sum(path)`.
- `LockFile`: dict of `relative key → sha256`, loaded from and saved to
  `data/sources.lock.json`. `verify_or_record` **records** a new key, **raises
  `ChecksumMismatchError`** if a known key's hash changed. So any upstream change makes fetch
  fail loudly instead of silently changing the data.
- `download_file`: uses the cached file if present (after verifying it), else streams to a
  `.part` file, verifies, then atomically renames.
- `sparse_git_checkout`: fetches only the matching paths of a repository at an exact commit
  (blob-less, depth 1). It is idempotent (skipped if HEAD already equals the commit) and
  passes `safe.directory` per call (needed on NTFS mounts like this one).

### 6.9 `sources/ripl.py`

- **Fetching**: `ripl4_file_list` = the fixed files + one level-density table per Z in scope.
  `fetch_ripl4` downloads them from `raw.githubusercontent.com/<commit>/…`.
  `verify_vendored` checks the two committed RIPL-3 files against the lock.
- **Readers** (each returns a DataFrame keyed by `z, a`, via `_db_to_frame`, which converts
  `riplpy` objects and renames clashing fields such as the LD parameter `a` → `a_value`):
  - `load_ame2020` (mass excesses `Mexp`), `load_frdm2012` (β<sub>2</sub>, β<sub>4</sub>,
    `Emic` = shell + pairing energy), `load_abundances`.
  - `load_gdr_exp_systematics`, `load_gdr_experimental`: **validation/evaluation only**
    (leaky).
  - `load_deflib_deformations`: reads `beta=` from the header of each file inside
    `smlo_E1.zip`.
  - `read_smlo_table`: a tabulated SMLO PSF (used in tests to validate `gdr.py`).
  - `parse_d1m_block_text` / `load_d1m_psf`: D1M+QRPA strength f<sub>E1</sub>(E) at U = 0
    (ground state), from `d1m.zip`.
  - `load_level_density_tables(z)`: BSkG3 tables. Positive and negative parity are **summed**
    into one `LevelDensityTable` per nucleus.
  - `load_egsm_ripl4`, `load_ripl3_bsfg`, `load_ripl3_ct`: fitted LD parameters (optional
    features).

### 6.10 `sources/exfor_json.py` (read slowly)

Context: §2.7–2.8. Why `exfor_json` rather than `exfortables_py`: the latter drops the summed
`(G,N)+(G,N+P)` reactions (much of the Livermore/Saclay data) and about 19% of the entries.

1. **`Quantity`** enum: `gn`, `gn+gnp`, `xn`, `sn`, `g2n`.
2. **`classify_reaction(reaction)` → `ReactionClass(quantity, reason, z, a, sf8, sf9)`.** This
   decides *what a reaction is*:
   - Several different targets → ratio → rejected. A = 0 → natural target → rejected.
   - A single reaction → `_leaf_quantity`: must be photon-induced and `SIG`. For `N`/`2N`, a
     residual isomer or any SF5 branch → "partial" → rejected. `(G,X)` with product
     `0-NN-1` → `xn`, with `UNW` → `sn`. `(G,SN)` → `sn`. `(G,N+P)` alone → rejected.
   - `Add` of `G,N` + `G,N+P` → `gn+gnp` (also `G,2N`+`G,2N+P` → `g2n`), but only if neither
     component is partial.
   - Anything else → rejected with a reason string.
3. **`_Columns`** wraps an EXFOR table block: column names, pointers, units, data
   (column-major). `find(names, pointer)` returns columns that apply to this pointer (or to all
   pointers).
4. **Uncertainties**, `_total_uncertainty`: prefer `ERR-T`, then `DATA-ERR`, then asymmetric
   ±ERR-T (averaged), else partial errors combined in quadrature. Returns `unc_kind`
   (`err-t`, `stat-only`, `partial-sum`, `none`, …) so the pipeline can flag weak
   uncertainties. Percent errors are converted to mb.
5. **Energy**: `energy_heading` says whether the energy is a real photon energy (`EN`), a bin
   (`EN-BIN`), or **only a bremsstrahlung end-point (`EN-MAX`)**, which means a flux-averaged
   value (later dropped). `_energy` and `_energy_error` convert units and read resolution
   columns.
6. **Metadata**: `_entry_metadata` (institute, year, first author, title) and `_conditions`
   (INC-SOURCE, facility, method, status; most specific level first). INC-SOURCE later becomes
   `source_class`.
7. **`iter_entry_points`** yields one dict per data point with all of the above.
   **`read_exfor_photoneutron`** loops over every JSON file into one long DataFrame.
   **`reaction_census`** lists *every* in-scope photonuclear reaction with its rejection
   reason (written to `interim/exfor_reaction_census.parquet`).

### 6.11 `datasets/photoneutron.py` (the core)

Context: §2.4, §2.7, §3.3. The input is the raw points plus `z, a, s_n, s_2n`. Every point
gets a `drop_reason`; `""` means kept. **The first reason assigned wins** (`mark` only fills
empty reasons), so the order of the rules matters.

`build_gamma_n_dataset` steps:

1. **Join thresholds**, derive `source_class` (from INC-SOURCE codes via `source_class()`)
   and `norm_group = institute | source_class`.
2. **`_assign_selection_reasons`**, in order: auxiliary quantity (`g2n`) → flux-averaged SF8 →
   evaluated → non-absolute units → end-point-only energy → missing values → no mass → above
   30 MeV → **below S<sub>n</sub>** → yield data at/above S<sub>2n</sub> − 1 MeV → exact
   duplicates within a data set.
3. **Significantly negative** σ (σ + 2·dσ < 0) → impossible. Missing dσ falls back to 10% of
   σ (`_unc`).
4. **`_multiplicity_violations`** (F1/F2 tests, §2.7): within each experiment and target,
   compare each (γ,1n) point with the same experiment's (γ,xn) (and (γ,2n)) at the same energy.
   It uses points dropped earlier *only* for being auxiliary or above S<sub>2n</sub>, because
   they are still valid measurements for checking.
5. **`_trk_violations`**: integrate each kept direct data set (trapezoid rule); > 1.5×TRK →
   whole data set dropped.
6. **Unreliable data sets**: if > 10% of a data set's points are impossible, drop the *whole*
   data set. Removing only the bad points would leave its upward fluctuations and bias the
   data.
7. **`_redundant_points`**: below S<sub>2n</sub> one experiment often publishes the same
   measurement as (γ,n), (γ,1n), (γ,sn) and (γ,xn). Keep only the most direct one per
   (entry, target, energy): `gn > gn+gnp > sn > xn`.
8. **Flags** (kept, not dropped): `flag_subthreshold_signal` (a data set with a clearly
   significant σ below S<sub>n</sub>, i.e. a probable energy-scale error), `flag_nonpositive`,
   `flag_uncertainty` (`missing` / `statistical-only`).
9. **Normalisation**, `compute_normalisation`:
   - For each target that has LCS data, compare every non-LCS data set with each LCS data set:
     `_dataset_ratio` = exp(median(log(σ<sub>d</sub>/σ<sub>LCS,interp</sub>))) over the overlap,
     ignoring the reference's low tail (< 10% of its peak) and requiring ≥ 3 points.
   - Median over LCS references → per data set. Median of the logs **per experiment (entry)**,
     because all tables of one experiment share one systematic error and would otherwise be
     over-counted. Median over experiments → group ratio. **factor = 1/ratio**.
   - Uncertainty: a robust spread (1.4826·MAD) → standard error of the median
     (1.253·spread/√n). The factor is "usable" only if n ≥ 2 and the relative uncertainty is
     ≤ 15%.
   - `_apply_normalisation`: LCS → `reference` (factor 1); usable group → `group-factor`;
     else `unnormalised` (factor 1). Writes `sigma_norm_mb` and
     `d_sigma_norm_mb = hypot(dσ·f, σ<sub>norm</sub>·rel_unc)`. In the current build: 84%
     group-factor, 8% reference, 8% unnormalised.
10. **`summarise_datasets`**: one row per data set (provenance, kept/total counts, main drop
    reason, ratio to reference) → `reports/datasets.csv`.

Returns `GammaNDataset(all_points, points, datasets, normalisation)`.

### 6.12 `datasets/schemas.py`

`pandera` schemas that **stop the build** if an invariant breaks:
- `gamma_n_points_schema`: Z in scope, a quantity in the target set, 0 ≤ E ≤ 30, |σ| < 10⁴ mb,
  dσ ≥ 0, `drop_reason == ""`, **E ≥ S<sub>n</sub>**, no duplicate points, **yield data only
  below S<sub>2n</sub>**.
- `bbnn_table_schema(cols)`: every feature column is finite (non-NaN), and
  `e_minus_sn >= 0`.

### 6.13 `features/nuclides.py`

Context: §2.5–2.6, §3.1.
- **`FeatureGroup`** (columns, source, `data_independent`, `complete_coverage`, note) and
  **`NUCLIDE_FEATURE_GROUPS`**: identity, thresholds, FRDM deformation, deflib deformation, GDR
  systematics with deflib β (`gdr_*`) and with FRDM β (`gdrf_*`), microscopic LD summaries
  (`ld_log10_rho_sn`, `ld_log10_rho_u5`, `ld_log10_n_u2`), and fitted LD parameters
  (`complete_coverage=False`). This dict is the **feature provenance registry**.
- `mass_table(ame)` → `{Nuclide: mass excess}`.
- `_gdr_columns`: 8 columns per variant (E, Γ, S, σ<sub>peak</sub> for two components). For a
  spherical nucleus the 2nd component is a copy of the 1st with zero strength, so the column
  set is always the same.
- `_ld_columns`: log ρ at S<sub>n</sub>, log ρ at 5 MeV, log N at 2 MeV.
- `_fitted_ld`: merges EGSM, BSFG, CT (outer join) and takes log₁₀D₀. Each row describes the
  nucleus it is keyed by (the compound nucleus), which fixes the thesis error.
- **`build_nuclide_table(nuclides, sources)`**: one row per nuclide (targets **and**
  residuals) with all of the above, plus `abundance_pct`.

### 6.14 `features/bbnn.py`

- **`POINT_FEATURE_GROUPS`**: energy (E, E−S<sub>n</sub>, E−S<sub>2n</sub>, E−S<sub>p</sub>),
  σ<sub>abs</sub> from systematics (two β variants), σ<sub>abs</sub> from D1M+QRPA, and
  energy-dependent LD (`target_log10_rho_e`, `residual_log10_rho_u`, `residual_log10_n_u`).
- **`add_point_features(points, nuclides, sources)`**:
  1. Look up the nuclide row for the target (Z, A) and the residual (Z, A−1); add them with
     `target_` / `residual_` prefixes.
  2. Compute E − thresholds.
  3. Per target nucleus: evaluate the SMLO σ<sub>abs</sub>(E) from its systematics GDR (both β
     variants); interpolate the D1M f<sub>E1</sub> and convert it to σ; evaluate log ρ<sub>A</sub>(E)
     and, at U = E − S<sub>n</sub>, the residual's log ρ and log N.
  - The docstring notes the function works for any points, including **prediction grids**
    without measurements.
- **`feature_columns(include_fitted_ld=False)`**: the ordered list of model inputs (67, or 87
  with fitted LD). The target values (`sigma_norm_mb`, `d_sigma_norm_mb`) and bookkeeping
  columns (`dataset_id`, `entry`, `norm_group`, flags…) are deliberately **not** included.
  They are labels, weights and grouping keys.

### 6.15 `pipeline.py`

Three public functions:
- **`fetch(config)`**: EXFOR sparse checkout, RIPL-4 downloads, vendored check. The lock file
  is saved in a `finally` block, so partial progress is recorded.
- **`build(config)`**: described step by step in §7.
- **`validate(config)`**: reads `gamma_n_points.parquet`, runs `cross_check_exfortables`,
  writes `reports/exfortables_cross_check.csv`, and logs how many data sets differ by
  > 1e-3 relative or have unmatched points.

Helpers: `_write` (CSV or Parquet by suffix), `_git_revision` (for the manifest),
`_level_density_tables` (loads the BSkG3 tables for every Z).

### 6.16 `datasets/validation.py`

An independent check of the EXFOR parsing. It lists the `exfortables_py` repository tree at
the pinned commit via the GitHub API, maps each file to our `dataset_id` (from the file name),
downloads only the matching files (lock-verified), reads them (unit → mb) and, per energy,
checks that each of our values matches one of theirs. Result: 143 common data sets, max
relative difference 3.5×10⁻⁵ (rounding). It validates **parsing** (headings, pointers, units),
not **selection** or physics.

### 6.17 `sources/talys.py`

Writes TALYS input decks for later baseline runs: for each target, a `default` deck plus
`ld1`…`ld6` decks (one per TALYS level-density model, nothing else changed and **no `legacy`
keyword**; the thesis's `legacy y` silently changed other defaults too). It uses an energy grid
from 4 to 30 MeV in 0.25 MeV steps and writes `run_all.sh` (parallel via `xargs -P`) and
`targets.csv`. It does **not** run TALYS or parse its output yet.

### 6.18 `exploration/`

- **`gdr_source_comparison.py`**: the evidence behind "use SMLO systematics + deflib β". In the
  window S<sub>n</sub>+1 ≤ E ≤ S<sub>2n</sub>−0.5 (where σ(γ,n) ≈ σ<sub>abs</sub>), it computes
  per nucleus the median and RMS of ln(model/data) for each σ<sub>abs</sub> source, including
  the leaky experimental fits as a reference.
- **`exfor_master_crosscheck.py`**: a one-off completeness audit. It scans a full EXFOR master
  text file for photoneutron REACTION codes and reports any subentry absent from our census.
  The result was none missing, so the 2.2 GB master file is no longer needed.
- **`misc.py`**: an empty scratchpad, run by `nn-nuclear-xs misc`.

### 6.19 `utils/logger_setup.py`

Logging plumbing, not domain logic. `setup_logging()` removes loguru's default handler, adds a
**rich** console sink (pretty tracebacks, with the function name in each message) and a
file sink at `logs/nn_nuclear_xs.log`, and redirects the standard `logging` module through loguru
(`InterceptHandler`), with third-party libraries set to WARNING.

### 6.20 Non-code files worth knowing

- `pyproject.toml`: runtime deps (numpy, pandas, pandera, pyarrow, requests, loguru, rich,
  `riplpy==0.6.6`). **No ML libraries yet.** Ruff uses `select = ["ALL"]` with a few
  exceptions. `[tool.uv] exclude-newer` freezes dependency resolution to a date.
- `data/sources.lock.json`: path → SHA-256 for every raw, vendored and validation file.
- `.github/workflows/ci.yml`: `uv sync --locked`, ruff lint and format check, `ty` type check,
  pytest. Triggered manually only (to save Actions minutes).
- `llm_discussion/data-leakage.md`: an extended explanation of leakage, experimental vs
  systematic GDR, and D1M+QRPA. Good background reading.

---

## 7. The `build` step end to end

Follow along in `pipeline.build`:

```
read_exfor_photoneutron ──► interim/exfor_photoneutron_points.parquet  (63k raw points, every quantity)
reaction_census ──────────► interim/exfor_reaction_census.parquet      (what was rejected before extraction, and why)

load AME2020 → mass_table;  load abundances
targets  = {nuclei with any extracted point} ∪ {stable nuclei, 40 ≤ Z ≤ 83}
nuclides = targets ∪ {residual (Z, A−1) of each target}
load FRDM2012, deflib β, BSkG3 LD tables, EGSM/BSFG/CT
build_nuclide_table ──────► interim/nuclides.parquet

build_gamma_n_dataset(raw, thresholds) ─► all points + drop_reason ─► interim/gamma_n_all_points_with_reasons.parquet
          │ pandera gamma_n_points_schema
          └──────────────► processed/gamma_n_points.parquet           (14,561 kept points, raw + normalised σ)

load D1M+QRPA
add_point_features ───────► pandera bbnn_table_schema ─► processed/bbnn_points.parquet   (THE model table)
targets + has_gamma_n_data + is_lanthanide ────────────► processed/targets.parquet       (prediction set)
reports/: drop_reasons.csv, datasets.csv, normalisation_groups.csv, normalisation_ratios.csv, target_coverage.csv
processed/manifest.json: time, git revision, full config, source checksums, counts
```

### Key columns of `bbnn_points.parquet` (132 columns)

| Role | Columns |
|---|---|
| **Label** | `sigma_norm_mb` (use this), `sigma_mb` (raw) |
| **Weight / uncertainty** | `d_sigma_norm_mb`, `d_sigma_mb`, `unc_kind`, `norm_factor_rel_unc` |
| **Grouping keys for CV** | `z`, `a` (nucleus), `z` (element), `entry` (experiment), `dataset_id` |
| **Provenance** | `quantity`, `source_class`, `norm_group`, `norm_status`, `institute`, `year`, `first_author`, `reaction_code`, `sf8`, `sf9` |
| **Flags for the modelling phase** | `flag_subthreshold_signal`, `flag_nonpositive`, `flag_uncertainty` |
| **Inputs** | the 67 columns from `feature_columns()` |

---

## 8. Tooling

| Command | What it does |
|---|---|
| `uv sync` | install the exact locked environment |
| `uv run nn-nuclear-xs fetch` | download pinned inputs (~400 MB) into `data/raw/` |
| `uv run nn-nuclear-xs build` | build interim, processed and reports (~10 s) |
| `uv run nn-nuclear-xs validate` | cross-check against exfortables_py (needs network) |
| `uv run nn-nuclear-xs all` | all three |
| `uv run nn-nuclear-xs talys-inputs --lanthanides-only` | write TALYS decks |
| `uv run python -m nn_nuclear_xs.exploration.gdr_source_comparison` | GDR-source study |
| `uv run pytest` | unit tests + integration tests (the latter skip if the data is not built) |
| `uv run ruff check src tests main.py`, `uv run ruff format --check …`, `uvx ty check` | lint, format, types |

---

## 9. Subtleties and caveats

Things that are easy to miss on a first read:

1. **Order of drop rules matters.** Only the first reason is recorded, so a point below
   S<sub>n</sub> that is *also* evaluated is counted as "evaluated". Keep this in mind when you
   read `drop_reasons.csv`.
2. **"Dropped" points are still used for checks.** (γ,2n) and above-S<sub>2n</sub> yield points
   never enter the training table, but they feed the F1/F2 tests.
3. **Repeated energies are allowed.** Two different measurements at the same nominal energy are
   both kept. Only *exact* duplicates (same data set, energy and value) are removed.
4. **Residual GDR columns.** The residual nucleus does not absorb the photon, so
   `residual_gdr_*` / `residual_gdrf_*` (16 columns) have little direct physical meaning. They
   are nearly identical to the target's and add collinearity. They are good candidates to drop
   in an ablation.
5. **Feature count vs nucleus count.** About 57 of the 67 features are constant per nucleus,
   and there are 107 nuclei. The README's warning about identity encoding (§3.2) still applies.
6. **The BSkG3 level densities are unnormalised microscopic tables.** They are not adjusted to
   the measured D<sub>0</sub>.
7. **`BREMS` (unfolded bremsstrahlung) data are kept** because they are the only data for
   several lanthanides (Gd-152…158, Eu-151, Er-166, Yb-170/176). They are noisier, and the
   modelling phase must decide how to weight them.
8. **Some config fields are documentation only** (`accept_n_plus_np_sum`). Changing them has no
   effect.
9. **README §6 "State of this branch today" is historical** (it describes the branch *before*
   the rebuild: Fortran parsers, a failing pytest). The current status is the "Status of the
   checklist" subsection at the end of the README.
10. **`validate` needs the GitHub API** (unauthenticated, rate-limited) and validates parsing
    only.

---

## 10. Next steps

The data phase is complete. What remains, roughly in order, follows README §4, §6.4 and
"Open, for the deep-learning phase":

### 10.1 Before modelling
1. **Decide on the label and weights.** Use `sigma_norm_mb` as the label. Weight by
   `d_sigma_norm_mb` (e.g. χ²-type loss), or use a log-target with relative errors.
2. **Decide on the flags and BREMS data.** Options are to drop
   `flag_subthreshold_signal` data sets, down-weight `BREMS`/`unnormalised`, and impute
   uncertainties for `flag_uncertainty == "missing"`. Treat each as an experiment option, not a
   silent default.
3. **Feature selection.** Start from the data-independent 67. Consider removing residual GDR
   columns and redundant variants (deflib vs FRDM). Keep fitted LD (`include_fitted_ld=True`)
   as a separate, availability-flagged experiment.
4. **Add the ML dependencies** (torch or similar, scikit-learn, optionally optuna) to
   `pyproject.toml`.

### 10.2 Implement the missing packages (suggested layout from README §6.2)
5. **`models/`**:
   - *Baselines*: the analytic SMLO σ<sub>abs</sub> × threshold step (already available as the
     `sigma_abs_*` columns), and later TALYS.
   - *BB-NN*: the thesis-style point-wise network, now on clean data.
   - *Preferred physics-structured models* (README §4.1):
     (a) **residual on a physics baseline**, σ = σ<sub>baseline</sub>·exp(g<sub>θ</sub>(x, E)),
     which makes positivity and the threshold automatic;
     (b) a **parametric-output** network that predicts per-nucleus GDR parameters and assembles
     σ(E) analytically.
   - Enforce **σ = 0 below S<sub>n</sub>** and positivity in the output.
   - Uncertainty: deep ensembles (≥ 5 seeds) or Gaussian processes.
6. **`training/` and `evaluation/`**:
   - Grouped splitters: **leave-one-nucleus-out, leave-one-element-out** (the honest test for
     "unmeasured isotopes"), leave-one-experiment-out.
   - **Nested CV** for hyper-parameters, with the objective on *validation* loss (the thesis
     used training loss).
   - Seeds everywhere, and a `runs/<timestamp>/` folder with config, git hash, data checksums,
     metrics and plots.
   - Metrics: χ²/N with uncertainties, RMS of log(σ<sub>pred</sub>/σ<sub>exp</sub>), reported
     **per energy window** (threshold, rising flank, peak, above S<sub>2n</sub>) and per nucleus.
     Check calibration of the uncertainties.
   - Plots: σ vs E with error bars, model and baseline overlays, and residual maps.
7. **Prediction grid.** Build an energy grid for every row of `targets.parquet` (especially the
   16 stable lanthanides with no data), run `add_point_features` on it, and predict.

### 10.3 TALYS
8. Run the 385 prepared decks (`talys_inputs/run_all.sh /path/to/talys`), or all 178 targets.
9. Write a **TALYS output parser** in `sources/talys.py` (read `xs100000.tot`) and store the
   results as a processed table.
10. Answer "which LD model is best" **directly**: χ²/N of each `ldmodel` against the data, in
    a near-threshold window and in a GDR window (README §4.2). Use TALYS as the baseline for the
    residual model.

### 10.4 Science and write-up
11. **Ablations** under grouped CV with multiple seeds and error bars: with/without LD
    features, PSF features, each LD model. Use grouped permutation importance rather than raw
    SHAP on correlated features. Only then make physics claims.
12. Possibly compare with the IAEA Photonuclear Data Library 2019 as an external *baseline*
    (never as training data).
13. Write up, correcting the thesis errors listed in README §2.3 and §3, and reframing the
    p-process motivation as "constraining the PSF/LD inputs".

### 10.5 Housekeeping
- Tidy `exploration/` before finalising (it is meant to be deletable).
- Wire up the unused config fields, or remove them.
- Optionally add a test for `sources/talys.py` and a small smoke-training test once models
  exist.

---

## 11. Glossary

| Term | Meaning |
|---|---|
| **A, Z, N** | mass number, proton number, neutron number (A = Z + N) |
| **barn / mb** | unit of cross section; 1 mb = 10⁻³ b = 10⁻³¹ m² |
| **β₂, β₄** | quadrupole / hexadecapole deformation (nuclear shape) |
| **BB-NN** | "black-box neural network": the point-wise network of the thesis |
| **BRS / BRA / AV / SPA** (SF8) | unfolded bremsstrahlung σ(E) (accepted) / flux-averaged forms (rejected) |
| **BSFG, CT, EGSM** | phenomenological level-density models with fitted parameters |
| **BSkG3 + combinatorial** | microscopic level-density tables in RIPL-4 |
| **compound nucleus** | the excited nucleus right after absorption |
| **D₀** | average spacing of neutron resonances; used to fit LD parameters |
| **D1M+QRPA** | microscopic (theory-computed) E1 photon strength |
| **deflib** | RIPL's effective deformation used with the GDR systematics |
| **E1** | electric dipole transition (the GDR's mode) |
| **EXFOR** | international experimental nuclear reaction database (entry / subentry / pointer) |
| **F1, F2** | transitional multiplicities; physical bounds 1 and ½ |
| **FRDM2012** | global mass model giving masses and shapes of all nuclei |
| **GDR** | giant dipole resonance: the large E1 absorption peak |
| **isomer** | long-lived excited state; its cross section is "partial" |
| **LCS** | laser Compton scattering photon source; the normalisation reference |
| **level density ρ(U)** | number of nuclear states per MeV at excitation U |
| **PSF, f<sub>E1</sub>** | photon strength function, equivalent to σ<sub>abs</sub> |
| **residual nucleus** | the nucleus left after the reaction (A−1 for (γ,n)) |
| **RIPL** | IAEA library of nuclear-model input parameters |
| **S<sub>n</sub>, S<sub>2n</sub>, S<sub>p</sub>** | one-neutron, two-neutron, proton separation energies (thresholds) |
| **SLO / SMLO** | standard / simplified modified Lorentzian line shapes |
| **systematics** | global formulas that give parameters for any nucleus from (Z, A, β) |
| **TALYS** | nuclear-reaction model code; future baseline |
| **TRK sum rule** | ∫σ<sub>E1</sub>dE ≈ 60NZ/A mb·MeV |
| **(γ,xn), (γ,sn)** | neutron-yield / summed photoneutron cross sections |

---

## 12. Self-check questions

Try to answer each from memory and the code before opening the answer.

**Q1.** Every row of `bbnn_points.parquet` carries both `target_*` and `residual_*` columns.
Which nuclei do these refer to for Sm-149, and which physical process in the (γ,n) reaction
makes each one relevant?

<details><summary>Answer</summary>
The target is Sm-149 (Z=62, A=149) and the residual is Sm-148 (A−1, `Nuclide.gamma_n_residual`).
The target absorbs the photon (σ<sub>abs</sub>, GDR), and its level density near E<sub>γ</sub>
controls γ-decay competition. The residual's level density at U = E − S<sub>n</sub> controls how
much phase space is open for neutron emission. The thesis used only the target, and with
parameters attached to the wrong nucleus.
</details>

**Q2.** An EXFOR point has E = 8.0 MeV on a target whose S<sub>n</sub> = 8.3 MeV. What happens
to it, in which function, and why is that physically correct? What extra thing happens if
σ there is large compared with its uncertainty?

<details><summary>Answer</summary>
`_assign_selection_reasons` marks it `BELOW_SN` (unless an earlier rule already fired), because
the photon cannot supply the energy needed to free a neutron, so σ(γ,n) must be 0. If the value
is significantly non-zero and the energy is clearly below S<sub>n</sub> (beyond the energy
resolution), `_subthreshold_signal` sets `flag_subthreshold_signal` on the *whole data set*,
since it suggests an energy-scale error. The pandera schema also guarantees that no kept point
has E < S<sub>n</sub>.
</details>

**Q3.** Why can neutron-yield data (γ,xn)/(γ,sn) be used as σ(γ,n) at all, why only below
S<sub>2n</sub> − 1 MeV, and what happens when the same experiment also published (γ,n) at those
energies?

<details><summary>Answer</summary>
Below S<sub>2n</sub>, multi-neutron channels are closed, so σ(γ,xn) = σ(γ,sn) = σ(γ,1n). The
1 MeV margin (`xn_s2n_margin_mev`) allows for the photon beam's energy spread. If one experiment
reports several of these quantities at the same energy, `_redundant_points` keeps only the most
direct (gn > gn+gnp > sn > xn) so a measurement is not counted twice.
</details>

**Q4.** The experimental GDR fits match the data better (median RMS ≈ 0.16) than SMLO
systematics (≈ 0.21). Why are they not used as features, and where in the code do they appear?

<details><summary>Answer</summary>
They were fitted to the same photoneutron data the model predicts (target leakage), and an
unmeasured nucleus cannot have them, so training and deployment conditions would differ. They
are loaded by `ripl.load_gdr_experimental` and used only as a leaky reference in
`exploration/gdr_source_comparison.py`.
</details>

**Q5.** For a prolate nucleus with β<sub>2</sub> = 0.3, describe what `gdr_systematics` returns
(number of components, which is lower in energy, how the strength is split). What did the thesis
do wrong here, and how do the feature columns cope with spherical nuclei?

<details><summary>Answer</summary>
Two Lorentzian components. The vibration along the long symmetry axis (E<sub>a</sub>) is lower
and carries ⅓ of the 1.2 TRK strength. The perpendicular one (E<sub>b</sub> = D·E<sub>a</sub>)
is higher and carries ⅔. Widths follow Γ = c·E<sup>d</sup>. The thesis used only the first
component, discarding about 60–65% of the strength. For spherical nuclei (|β<sub>2</sub>| <
0.0015), `_gdr_columns` fills the second component with the first one's energy and width and
zero strength, so the column set is fixed.
</details>

**Q6.** Explain how the Saclay positron-annihilation normalisation factor (≈ 0.917) is
obtained. Why are ratios combined per EXFOR entry before the group median, and what happens to
a group with only one comparable experiment?

<details><summary>Answer</summary>
For each target that has LCS data, every Saclay|ARAD data set is compared with the
interpolated LCS curve over the overlap (≥ 3 points, ignoring < 10% of the LCS peak). The
dataset ratio is exp(median log ratio), then the median over LCS references. Log-ratios are
combined per entry (experiment), then the median over experiments gives ≈ 1.09, and
factor = 1/1.09 ≈ 0.917. Tables of one experiment share a systematic scale error, so treating
them as independent would over-weight that experiment. A group with one experiment (or a
relative standard error > 15%) is not "usable": its points stay `unnormalised` with factor 1.
</details>

**Q7.** Which function decides that `(62-SM-148(G,N)62-SM-147,,SIG)+(…(G,N+P)…)` is accepted
while `63-EU-153(G,N)63-EU-152-M2,,SIG` is rejected? What label does each get, and where can
you see the rejection afterwards?

<details><summary>Answer</summary>
`sources/exfor_json.py: classify_reaction` (with `_leaf_quantity`). The `Add` of G,N + G,N+P
with no partial components → `Quantity.GN_NP` ("gn+gnp"). The Eu reaction has an
isomer-specific residual (-M2) → quantity None, reason "partial: isomer/level-specific
residual". Rejected reactions never become points. They appear in
`interim/exfor_reaction_census.parquet` (`reject_reason`).
</details>

**Q8.** What is the TRK check, why is the bound 1.5× rather than 1.0×, and why are whole data
sets dropped when more than 10% of their points are impossible, rather than only the bad points?

<details><summary>Answer</summary>
∫σ(γ,n)dE over a data set (trapezoid rule) must not exceed 1.5 × 60NZ/A mb·MeV. Real nuclei
already exhaust about 1.2 TRK, and there are uncertainties, so 1.5 allows margin while still
catching absurd data. If a data set has many impossible points (negative, F1/F2 violations), its
sorting or normalisation is unreliable as a whole. Removing only the downward-impossible points
would keep the upward fluctuations and bias the data upward.
</details>

**Q9.** List every mechanism that makes `build` reproducible and tamper-evident, from source
data to output.

<details><summary>Answer</summary>
Commit-pinned sources (`config/data.py`); a sparse git checkout verified to be at the exact
commit; SHA-256 of every file in the committed `sources.lock.json` (a mismatch raises
`ChecksumMismatchError`); vendored RIPL-3 files, also hashed; `uv.lock` plus `exclude-newer`
for dependencies; deterministic processing (byte-identical outputs); `manifest.json` with the
config, git revision, checksums and counts; pandera schemas that fail the build on broken
invariants.
</details>

**Q10.** Why is `cfg` a frozen dataclass with no import side effects, why does `cli.main`
return an int instead of letting exceptions propagate, and why does it import `pipeline` inside
the function?

<details><summary>Answer</summary>
Freezing prevents accidental mutation of settings mid-run and makes the config serialisable
into the manifest. No side effects means importing the package (e.g. in tests) does not create
folders or set global state. Returning 1 on failure gives a correct process exit code for
scripts and CI, while still logging the traceback (the old code exited 0 on failure). The lazy
import keeps `--help` fast by not loading pandas, riplpy, etc.
</details>

**Q11.** You want to add Z = 30–39 to the scope. Which parts of the code and data change, and
what physics concern does the config comment raise?

<details><summary>Answer</summary>
Change `Scope.z_min`. `ripl4_file_list` will then request extra per-Z BSkG3 tables (new
lock-file entries recorded on fetch), `load_d1m_psf` and `_level_density_tables` will loop over
more Z, the EXFOR reader will accept more targets, and the schema's Z range follows the config.
You should re-run the master-file completeness check, since the claim that all relevant
entries are in areas G/K/L/M was verified only for 40 ≤ Z ≤ 83. Physics: below Z ≈ 40 the
(γ,p) channel competes more, and the (G,N)+(G,N+P) ≈ (γ,n) assumption weakens.
</details>

**Q12.** Why does `SF8=BRS` data get accepted when other bremsstrahlung data are rejected? Give
both the EXFOR-level and the code-level criterion.

<details><summary>Answer</summary>
BRS marks cross sections *unfolded* from bremsstrahlung yields and given versus photon energy,
i.e. genuine σ(E). BRA/AV/SPA are flux-averaged and REL is relative. In code:
`accepted_sf8 = (None, "BRS")` in `ExforSelection`, checked in `_assign_selection_reasons`.
Separately, any data set whose only energy column is EN-MAX (the bremsstrahlung end-point,
`energy_heading == "EN-MAX"`) is dropped as `ENDPOINT`, because that is a flux average, not σ(E).
</details>

**Q13.** The table has 14,561 points. Why might a network with 67 inputs still memorise rather
than generalise, and what validation protocol does the project prescribe to detect this?

<details><summary>Answer</summary>
About 57 inputs are constant within a nucleus, and there are only 107 nuclei, so those inputs
can act as a nucleus ID. The effective sample size is the number of nuclei, not points. The
prescription is grouped CV (leave-one-nucleus-out, leave-one-element-out for "unmeasured
isotope" honesty, leave-one-experiment-out), nested CV with validation-loss HPO, multiple seeds
with error bars, and grouped ablation or permutation importance instead of raw SHAP.
</details>

**Q14.** What exactly does `nn-nuclear-xs validate` prove, and what does it *not* prove?

<details><summary>Answer</summary>
It proves that, for the 143 kept data sets also present in IAEA `exfortables_py`, our extracted
energies and cross sections (headings, pointers, unit conversions) match the IAEA's independent
parsing point by point (max relative difference ≈ 3.5×10⁻⁵). It does not check data sets absent
from exfortables_py (e.g. the summed (G,N)+(G,N+P) ones), nor whether our selection, physical
checks, normalisation or features are correct.
</details>

**Q15.** Why do the TALYS decks avoid the `legacy` keyword, what is their role in the project,
and what code is still missing before they are useful?

<details><summary>Answer</summary>
In the thesis, `legacy y` was set only on one run, and it changes other TALYS defaults (e.g.
the PSF), so LD models were not compared cleanly. Here each `ldN` deck differs from `default`
only by `ldmodel N`. TALYS serves as the comparison baseline (default TALYS), as a possible
physics baseline for a residual model, and as a direct test of LD-model sensitivity. Still
missing: actually running them, and a parser for `xs100000.tot` that turns the outputs into a
table.
</details>
