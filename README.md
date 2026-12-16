<div align="center">

<h1>seqrec-latent-dynamics</h1>

<p><strong>Controlled study of latent interest dynamics in sequential recommendation</strong></p>

<p>We model the hidden user state behind event sequences and measure what actually predicts the next item, recovers the latent state, and detects state changes — on controlled synthetic data and three real datasets.</p>

<p>
  <a href="README.md"><strong>English</strong></a> ·
  <a href="README.ru.md">Русский</a>
</p>

<p>
  <a href="https://www.python.org/"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&amp;logo=python&amp;logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.0+" src="https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C?style=for-the-badge&amp;logo=pytorch&amp;logoColor=white"></a>
  <a href="LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-2EA44F?style=for-the-badge"></a>
  <a href="#quality-gates"><img alt="148 test functions" src="https://img.shields.io/badge/Tests-148-0A7EA4?style=for-the-badge&amp;logo=pytest&amp;logoColor=white"></a>
  <a href="#quality-gates"><img alt="Ruff and Black" src="https://img.shields.io/badge/Style-ruff%20%2B%20black-000000?style=for-the-badge"></a>
</p>

<p>
  <a href="docs/benchmarks/final/README.md"><img alt="Six experiments E1-E6" src="https://img.shields.io/badge/Experiments-E1--E6-6F42C1?style=for-the-badge"></a>
  <a href="#model-zoo"><img alt="Nine models" src="https://img.shields.io/badge/Models-9-1F6FEB?style=for-the-badge"></a>
  <a href="#synthetic-data"><img alt="Three synthetic presets" src="https://img.shields.io/badge/Synthetic-3%20presets-8B5CF6?style=for-the-badge"></a>
  <a href="#real-data"><img alt="Three real datasets" src="https://img.shields.io/badge/Real%20data-3%20datasets-D97706?style=for-the-badge"></a>
  <a href="docs/benchmarks/e1/README.md"><img alt="72 full E1 runs" src="https://img.shields.io/badge/E1%20runs-72%20full-0E7490?style=for-the-badge"></a>
  <a href="https://github.com/enott2912-beep/seqrec-latent-dynamics"><img alt="Last commit" src="https://img.shields.io/github/last-commit/enott2912-beep/seqrec-latent-dynamics?style=for-the-badge&amp;logo=github"></a>
</p>

<p>
  <a href="docs/benchmarks/final/README.md"><img alt="Yambda NDCG@10 0.02537 with Mamba4Rec" src="https://img.shields.io/badge/Yambda-Mamba4Rec%200.02537-E11D48?style=for-the-badge"></a>
  <a href="docs/benchmarks/final/README.md"><img alt="RetailRocket NDCG@10 0.37665 with Mamba4Rec" src="https://img.shields.io/badge/RetailRocket-Mamba4Rec%200.37665-F59E0B?style=for-the-badge"></a>
  <a href="docs/benchmarks/final/README.md"><img alt="MBD-mini NDCG@10 0.76368 with GRU4Rec" src="https://img.shields.io/badge/MBD--mini-GRU4Rec%200.76368-10B981?style=for-the-badge"></a>
</p>

</div>

## PredictionSwitch benchmark (E7)

PredictionSwitch reached test NDCG@10 of **0.03722 / 0.38614 / 0.75713** on Yambda, RetailRocket, and MBD-mini, respectively. [E7 report](docs/benchmarks/e7/README.md)

## Contents

- [TL;DR](#tldr)
- [Research question](#research-question)
- [How the study is built](#how-the-study-is-built)
- [Latent-state model](#latent-state-model)
- [Experiments E1–E6](#experiments-e1e6)
- [Results matrix](#results-matrix)
- [What the experiments found](#what-the-experiments-found)
- [Model selection guide](#model-selection-guide)
- [Global temporal split](#global-temporal-split)
- [Model zoo](#model-zoo)
- [Synthetic data](#synthetic-data)
- [Real data](#real-data)
- [Reproduce](#reproduce)
- [Quality gates](#quality-gates)
- [Limitations](#limitations)
- [Documentation map](#documentation-map)
- [License](#license)

## TL;DR

- **Popularity is a hard baseline on synthetic data.** MostPop leads by mean NDCG@10 on `easy` (**0.16888**), `normal` (**0.27722**) and `hard` (**0.49296**). SASRec trails by **0.0384** on `normal` and only **0.0014** on `hard`.
- **Real domains reorder the models.** Mamba4Rec wins Yambda (**0.02537**; **+0.00813** over GRU4Rec, 95% CI **[+0.00498, +0.01124]**), posts the best RetailRocket mean (**0.37665**) with confidence intervals vs SASRec and GRU4Rec crossing zero, while GRU4Rec wins MBD-mini (**0.76368**; **+0.09868** over MostPop).
- **State recovery is not the same as ranking quality.** On `normal`, a linear probe on SASRec reaches **0.804** ARI and HMM **0.798**. On `hard`, HMM reaches **0.144** while the probe collapses to **0.028**.
- **Change detection only works where states are separable.** On `normal`, cosine distance between adjacent SASRec representations reaches **0.674** F1. On `hard`, it drops to **0.544**, below the random control at **0.604**.
- **Ranks do not transfer from synthetic to real data.** Kendall τ-b between synthetic and real datasets spans **−0.488…0.000**; 4 of 9 confidence intervals lie entirely below zero. Validate the ranking model on the target domain.
- **Most neural gains come from repeated targets.** Targets already present in the input history make up **20.3%** of Yambda, **45.9%** of RetailRocket and **95.1%** of MBD-mini evaluation targets.

## Research question

Sequential recommenders are usually judged by next-item ranking. A system that models latent interest should also recover the hidden state and notice when that state changes. This study separates the three tasks and asks which model family is appropriate for each.

| Task | Metric | Main question |
|---|---|---|
| Next-item ranking | NDCG@10, Recall@10, MRR, coverage | Which model ranks the full catalogue best? |
| Latent state recovery | ARI, NMI, accuracy, macro-F1 | Can the hidden state be read from observations or representations? |
| Change-point detection | Precision, recall, F1 with ±3 event tolerance | Do representation changes align with true state changes? |

A second question is external validity: do conclusions from controlled synthetic data survive on real music, e-commerce and banking event streams?

## How the study is built

```mermaid
flowchart LR
  G["Synthetic generator<br/>hidden states, A, B, noise"] --> P["Preprocessing<br/>dedup · k-core · length L"]
  R["Real datasets<br/>Yambda · RetailRocket · MBD-mini"] --> P
  P --> S["Global temporal split<br/>train → gap → val → test"]
  S --> M["Models<br/>popularity · kNN · Markov · HMM<br/>GRU4Rec · SASRec · Mamba4Rec"]
  M --> H["Hyperparameter search on validation"]
  H --> E["Evaluation<br/>NDCG@10 · Recall@10 · ARI/NMI · F1 ±3"]
  E --> X["E1–E6<br/>ranking · history · features · states · transfer"]
```

Every model family shares one interface: `fit`, `predict_scores`, `predict_state`, `get_params`. Hyperparameters are selected on validation; the test set is used once for the final comparison. Recommendations are ranked over the full catalogue known from `train`, and repeated items are allowed.

## Latent-state model

The synthetic generator implements the study's generative assumptions. A user moves through a hidden state chain; each state controls which items are likely, how much time passes and which action is observed. Noise injects unrelated events.

```mermaid
flowchart LR
  subgraph Hidden["Hidden state chain"]
    S1["s₁"] -->|"A: p_stay"| S2["s₂"]
    S2 -->|"A"| S3["s₃"]
    S3 -->|"A"| ST["s_T"]
  end

  subgraph Observed["Observed sequence"]
    I1["item i₁"]
    I2["item i₂"]
    I3["item i₃"]
    T1["Δτ₁"]
    T2["Δτ₂"]
    T3["Δτ₃"]
    A1["action₁"]
    A2["action₂"]
    A3["action₃"]
  end

  S1 -.->|"B"| I1
  S2 -.->|"B"| I2
  S3 -.->|"B"| I3
  S1 -.-> T1
  S2 -.-> T2
  S3 -.-> T3
  S1 -.-> A1
  S2 -.-> A2
  S3 -.-> A3
  N["noise ε"] -.-> I2
  N -.-> I3
```

The transition matrix `A`, emission matrix `B`, state-dependent inter-event intervals, action distributions, catalogue popularity and noise rate `ε` are all configurable. Ground-truth state labels are available for 100% of synthetic events, which makes ARI/NMI and change-point F1 measurable.

<a id="experiments-e1e6"></a>

## Experiments E1–E6

```mermaid
flowchart TD
  E1["E1 · Synthetic benchmark<br/>8 models × 3 presets × 3 seeds"] --> Q1["Ranking and state recovery<br/>under controlled conditions"]
  E2["E2 · History length<br/>5 / 10 / 20 / 50 / 100 events"] --> Q2["When does history saturate?"]
  E3["E3 · Event features<br/>actions · Δt · absolute time"] --> Q3["Which event channels help?"]
  E4["E4 · Real data<br/>Yambda · RetailRocket · MBD-mini"] --> Q4["Quality and ablations<br/>in real domains"]
  E5["E5 · Latent representations<br/>probe · k-means · HMM · cosine"] --> Q5["State recovery and<br/>change-point detection"]
  E6["E6 · Transfer and Mamba4Rec<br/>7 models × 6 datasets"] --> Q6["Do model ranks transfer?"]

  Q1 --> R["Final benchmark<br/>matrix, figures, limitations"]
  Q2 --> R
  Q3 --> R
  Q4 --> R
  Q5 --> R
  Q6 --> R
```

| Stage | Question | Scope |
|---|---|---|
| [E1](docs/benchmarks/e1/README.md) | Model quality on synthetic data and sensitivity to generator parameters | 72 full runs: 8 models × 3 presets × 3 seeds; compact factorial grid and validation-boundary checks |
| [E2](docs/benchmarks/e2/README.md) | History limits of 5, 10, 20, 50 or 100 events | 100 HMM/SASRec evaluations on 2 presets and 5 seeds; 20 trainings; MostPop control |
| [E3](docs/benchmarks/e3/README.md) | Contribution of action type, intervals and absolute time in SASRec | 40 new trainings and 10 reused SASRec evaluations from E2 |
| [E4](docs/benchmarks/e4/README.md) | Quality and ablations on real data | 54 evaluations on Yambda and RetailRocket, 18 base evaluations on MBD-mini, 9 Mamba4Rec runs from E6 |
| [E5](docs/benchmarks/e5/README.md) | State recovery, change detection and indirect real-data signals | 16 dataset–seed combinations on frozen SASRec checkpoints |
| [E6](docs/benchmarks/e6/README.md) | Rank transfer and comparison with Mamba4Rec | 45 dataset × model cells × 3 seeds, 15 dataset pairs, 18 new Mamba4Rec runs |

## Results matrix

Mean test NDCG@10 over seeds 42–44. Bold marks the best value within a dataset, including exact ties. A dash means no evaluation. Catalogues, events and repeat rates differ across datasets, so compare within columns.

| Model | `easy` | `normal` | `hard` | Yambda | RetailRocket | MBD-mini |
|---|---:|---:|---:|---:|---:|---:|
| MostPop | **0.16888** | **0.27722** | **0.49296** | 0.00809 | 0.00995 | 0.66500 |
| DecayPop | 0.16836 | **0.27722** | **0.49296** | 0.00781 | 0.00689 | 0.66499 |
| ItemKNN | 0.12864 | 0.20794 | 0.38885 | 0.00972 | 0.06047 | 0.34195 |
| SessionKNN | 0.13441 | 0.24129 | 0.37177 | — | — | — |
| Markov | 0.15001 | 0.24123 | 0.48942 | 0.01477 | 0.35314 | 0.70013 |
| HMM | 0.15341 | 0.22564 | 0.49216 | — | — | — |
| GRU4Rec | 0.15448 | 0.23576 | 0.49113 | 0.01725 | 0.36804 | **0.76368** |
| SASRec | 0.15476 | 0.23879 | 0.49158 | 0.00986 | 0.37260 | 0.75623 |
| Mamba4Rec | 0.15456 | 0.22952 | 0.49035 | **0.02537** | **0.37665** | 0.75922 |

[Full E1–E6 report](docs/benchmarks/final/README.md) · [E1 report](docs/benchmarks/e1/README.md) · [E6 report](docs/benchmarks/e6/README.md)

## What the experiments found

### E1 · Synthetic benchmark

- **Popularity dominates the full profile.** MostPop leads by NDCG@10 in all three presets. On `normal`, SASRec is **0.0384** behind; on `hard`, only **0.0014**.
- **State recovery depends on separability.** Mean HMM ARI is **0.741** on `easy`, **0.810** on `normal` and **0.142** on `hard`. In the compact factorial grid, raising state distinguishability from 0.25 to 0.90 lifts HMM ARI from **0.085** to **0.743**.
- **Ranking and state recovery have different winners.** HMM recovers states well on `normal` but still trails MostPop by **0.0516** NDCG@10.
- **Tuning is expensive.** Median search time per run is **46 min** for GRU4Rec, **51 min** for SASRec and **18 min** for HMM.

![Factorial grid: NDCG@10 delta and HMM ARI](docs/benchmarks/e1/figures/factorial-grid.png)

### E2 · History length

- **MostPop is unchanged by the limit** and keeps the best NDCG@10 at 5, 10, 20, 50 and 100 events on both `normal` and `hard`.
- **HMM state recovery saturates early:** around **10 events** on `normal` and **20** on `hard`.
- **SASRec gains are small and seed-dependent.** On `normal`, limit 50 beats limit 5 by **+0.0030** on average, but only on 3 of 5 seeds.
- **Longer context costs time.** HMM evaluation grows from **24–26 s** at limit 20 to **109–130 s** at limit 100 per test set.

![History length vs NDCG@10 and state recovery](docs/benchmarks/e2/figures/history-quality.png)

### E3 · Event features

- **Item IDs alone are the strongest SASRec variant on `normal`.** Adding actions, true intervals or absolute time does not improve NDCG@10.
- **True intervals lose to shuffled intervals on all five seeds** on `normal`: mean difference **−0.00602**, two-sided exact sign test **p = 0.0625**.
- **On `hard`, actions add a small +0.00032**, improving 3 of 5 seeds.
- **Real data disagrees by domain.** On Yambda, true intervals beat shuffled ones by **+0.00168** on all 3 seeds; on RetailRocket, adding intervals on top of actions lowers mean NDCG@10 by **−0.00636**.

![Feature deltas by seed](docs/benchmarks/e3/figures/feature-deltas.png)

### E4 · Real data

- **Yambda:** Mamba4Rec reaches **0.02537**, GRU4Rec **0.01725** and MostPop **0.00809**. The Mamba4Rec–GRU4Rec gap is **+0.00813**, about **47%**.
- **RetailRocket:** Mamba4Rec, SASRec and GRU4Rec are close (**0.37665**, **0.37260**, **0.36804**). Pairwise intervals with Mamba4Rec include zero.
- **MBD-mini:** GRU4Rec leads at **0.76368**, followed by Mamba4Rec **0.75922**, SASRec **0.75623**, Markov **0.70013** and MostPop **0.66500**. The target here is a transaction class `event_type:event_subtype`, not an item.
- **Feature ablations are domain-specific.** Actions add little; true intervals help Yambda and hurt RetailRocket relative to the action-only variant.

![NDCG@10 for targets inside and outside the input history](docs/benchmarks/e6/figures/real-repeat-slices.png)

### E5 · Latent representations and change points

| Measurement | Method | `normal` | `hard` |
|---|---|---:|---:|
| State ARI | Linear probe on SASRec | **0.804 ± 0.016** | 0.028 ± 0.007 |
| State ARI | k-means on SASRec representations | 0.668 ± 0.257 | 0.018 ± 0.005 |
| State ARI | HMM | 0.798 ± 0.016 | **0.144 ± 0.012** |
| Change F1 | Cosine distance between adjacent SASRec representations | **0.674 ± 0.027** | 0.544 ± 0.006 |
| Change F1 | Random signals | 0.296 ± 0.009 | **0.604 ± 0.008** |

On `normal`, the probe and HMM are close, and the cosine detector clearly beats the random control. On `hard`, the detector transfers its validation threshold poorly and falls below the control. In real data, ROC AUC for action changes and pauses ranges from **0.289 to 0.552**: representations react to observed events, but true hidden states are unknown.

![State recovery consistency across seeds](docs/benchmarks/e5/figures/state-recovery.png)

### E6 · Transfer and Mamba4Rec

- **Within a domain, ranks agree.** Kendall τ-b is **0.586–0.878** for synthetic pairs and **0.619–0.810** for real pairs.
- **Across synthetic and real data, they do not.** The range is **−0.488…0.000**; 4 of 9 intervals lie entirely below zero. In the six-model control matrix, point estimates range from **−0.414 to +0.067**.
- **The average rank of MostPop moves from 1.33 on synthetic data to 5.67 on real data.** Mamba4Rec moves from 5.00 to 1.33, GRU4Rec from 4.67 to 2.00.
- **Mamba4Rec is memory-heavy.** On real runs it uses **2,151–2,354 MiB** peak GPU memory versus **148–185 MiB** for SASRec; on Yambda, batch evaluation takes **0.054 ms** per example versus **0.025 ms** for SASRec.

![Kendall τ-b between dataset pairs](docs/benchmarks/e6/figures/rank-transfer.png)

## Model selection guide

```mermaid
flowchart TD
  Start{"What is the goal?"} --> Rank["Next-item ranking"]
  Start --> State["Latent state recovery"]
  Start --> Change["Change-point detection"]

  Rank --> Domain{"Domain"}
  Domain -->|Synthetic presets| Pop["Start with MostPop<br/>add ItemKNN if catalogue coverage matters"]
  Domain -->|Real data| Real["Start with MostPop + Markov<br/>then compare GRU4Rec, SASRec, Mamba4Rec"]

  State --> Labels{"True state labels?"}
  Labels -->|Yes| Probe["Linear probe on SASRec"]
  Labels -->|No| HMM["HMM baseline"]

  Change --> Sep{"States separable?"}
  Sep -->|normal| Cosine["SASRec cosine distance<br/>threshold selected on validation"]
  Sep -->|hard| Weak["No reliable detector<br/>in this setup"]
```

| Task | What the measurements support |
|---|---|
| Ranking on the studied synthetic presets | **MostPop** as a strong, cheap baseline. Evaluate **ItemKNN** separately when catalogue coverage matters. |
| Discrete state recovery | **HMM** as the label-free baseline. With labels available, a **linear probe** on SASRec is the interpretation tool. On `hard`, evidence for confident recovery is weak. |
| Change-point detection | **SASRec cosine distance** on `normal`, with a validation-selected threshold. On `hard`, this setup lost to the random control. |
| Ranking on a real domain | Include **MostPop and Markov** as cheap baselines. On the studied samples, validation selected **Mamba4Rec for Yambda**, **GRU4Rec for MBD-mini**, and three close neural models for **RetailRocket**. |
| Targets outside the input history | Evaluate separately. On MBD-mini, simple **ItemKNN** beats MostPop in this slice. On Yambda, **MostPop** remains a strong reference. |

## Global temporal split

```mermaid
flowchart LR
  A["Train<br/>events ≤ t_train_end"] --> B["Gap"]
  B --> C["Validation<br/>events ≤ t_val_end"]
  C --> D["Test<br/>future events"]
  A -.-> I1["train ends before validation"]
  C -.-> I2["validation ends before test"]
```

The split checks the invariants `max(train) + gap < min(val)` and `max(val) < min(test)`. Dictionaries, item statistics and model parameters are built **only on train**. Out-of-vocabulary items in validation and test are dropped and their share is logged. Users without training history are not evaluated. Examples use only events strictly before the target and truncate history to the last `L` events.

## Model zoo

| Family | Models | Role in the study |
|---|---|---|
| Popularity | MostPop, DecayPop | Strong non-personalized baselines; MostPop is best on all synthetic presets |
| Neighbourhood | ItemKNN, SessionKNN | Co-occurrence baselines; ItemKNN gives wide catalogue coverage |
| Sequential | Markov | First-order transition baseline; strong on RetailRocket |
| Latent-state | HMM | Discrete hidden-state recovery without true labels; Viterbi and filtering |
| Neural | GRU4Rec, SASRec, Mamba4Rec | Learned sequence encoders with item, action and temporal embeddings |

All implementations expose `fit / predict_scores / predict_state / get_params`. Neural models also expose `predict_scores_batch` and `encode`; inference ranks the full catalogue, while negative sampling is used only in training losses.

## Synthetic data

Three presets cover increasing difficulty:

| Preset | States `Ks` | Catalogue | `p_stay` | State distinguishability | Noise `ε` |
|---|---:|---:|---:|---:|---:|
| `easy` | 4 | 1,000 | 0.97 | 0.90 | 0.02 |
| `normal` | 5 | 5,000 | 0.93 | 0.60 | 0.10 |
| `hard` | 6 | 20,000 | 0.82 | 0.25 | 0.25 |

Each preset generates 10,000 sequences of 50–200 events. The generator produces canonical events, hidden-state ground truth for every event and the true parameters (`A`, `B`, popularity, interval means, action and start-state distributions). Identical config and seed produce bit-identical files.

```bash
python -m src.synthetic.generator --config configs/synthetic/easy.yaml --seed 42
# or
make synth SYNTH_CONFIG=configs/synthetic/hard.yaml
```

Artifacts are written to `data/synthetic/<preset>/<preset>__s<seed>__*`: `events.csv`, `ground_truth.csv` and `params.json`. See the [engineering guide](docs/engineering.md#синтетические-данные) for details.

## Real data

| Dataset | Domain | Target | Why it is here |
|---|---|---|---|
| [Yambda 50M](docs/datasets.md) | Music streaming | Track | Large catalogue, implicit feedback, organic and action events |
| [RetailRocket](docs/datasets.md) | E-commerce | Item | Views, carts and transactions with strong repeat behaviour |
| [MBD-mini](docs/datasets.md) | Banking transactions | `event_type:event_subtype` class | Very high repeat rate and a small class catalogue |

All three use a fixed global temporal split with a one-day gap after train. Catalogues are built from train only. Yambda has a **37.5–38.0%** OOV share before filtering; RetailRocket has only **237–256** test targets per seed, so its intervals are wide. MBD-mini predicts a transaction class, not a product, which makes its NDCG not directly comparable to the other datasets.

## Reproduce

```bash
make setup      # venv myvenv + editable install + artifact directories
make test       # unit tests for data, generator, metrics, models and search
make lint       # ruff + black --check
make smoke      # end-to-end data-layer run into results/runs/
make synth      # synthetic easy preset: data/synthetic/easy/easy__s42__*
```

`make setup` uses `myvenv` by default; override with `VENV=.venv`. Python 3.10+ is required.

Full E1 benchmark on three presets and three seeds:

```bash
make exp-main
python -m experiments.e1_figures
```

Rebuild figures from saved tables without retraining:

```bash
python -m experiments.e2_figures
python -m experiments.e3_figures
python -m experiments.e4_figures
python -m experiments.e5_figures
python -m experiments.e6_figures
```

Detailed commands, configuration layout and artifact contracts are in the [engineering guide](docs/engineering.md).

## Quality gates

- **148 test functions** cover schema validation, preprocessing, splits, synthetic generation, ranking/state/change-point metrics, classical and neural models, search and efficiency.
- `make test` runs the suite with pytest; `make lint` runs ruff and `black --check`.
- Results are written per run as JSON with config, git commit, config hash, metrics and environment, plus one row per metric in `results/runs/runs.csv`.
- The repository has no CI badge on purpose: badges reflect the measured study, not an unverified pipeline status.

## Limitations

- **Synthetic control is not reality.** States, noise, persistence and distinguishability are set by the generator. Full presets change several parameters at once; the compact factorial grid isolates distinguishability only in controlled combinations.
- **Seed coverage differs.** The full E1 matrix has three seeds; the compact factorial grid, E2 and the synthetic parts of E3/E5 have five.
- **Real cohorts are small and conditional.** RetailRocket has 237–256 test targets per seed. Yambda drops 37.5–38.0% of events with train-OOV items. Metrics describe these cohorts, not the full platforms.
- **No true hidden states in real data.** E5 real-data proxies describe reactions to observed actions and pauses, not latent-state accuracy.
- **MBD-mini is a different prediction unit.** It ranks transaction classes, not items, so cross-dataset NDCG comparisons are not meaningful.
- **Mamba4Rec cost is implementation-specific.** Peak memory is 12–16× that of SASRec in the measured PyTorch selective-scan implementation.

## Documentation map

Deep-dive experiment reports are currently written in Russian; this page is the English entry point.

| Document | What it contains |
|---|---|
| [Final E1–E6 report](docs/benchmarks/final/README.md) | Combined quality matrix, figures, model-selection conclusions and limitations |
| [E1](docs/benchmarks/e1/README.md) · [protocol](docs/e1.md) | Synthetic benchmark, factorial grid, validation-boundary sensitivity, reproduction |
| [E2](docs/benchmarks/e2/README.md) | History length, saturation points, coverage and evaluation cost |
| [E3](docs/benchmarks/e3/README.md) | Feature ablations for actions, true/shuffled intervals and absolute time |
| [E4](docs/benchmarks/e4/README.md) | Real-data quality, repeat slices, feature ablations and dataset sizes |
| [E5](docs/benchmarks/e5/README.md) | State recovery, change-point detection and real-data proxies |
| [E6](docs/benchmarks/e6/README.md) | Rank transfer, Mamba4Rec contrasts and computational cost |
| [Dataset passports](docs/datasets.md) | Sources, licenses, schemas, measured sizes and download commands |
| [Engineering guide](docs/engineering.md) | Conventions, preprocessing, metrics, model interfaces, artifact contracts and project layout |
| [PLAN.md](PLAN.md) | Original experiment plan and scope |

## License

MIT. See [LICENSE](LICENSE). Dataset licenses and attribution are listed in the [dataset passports](docs/datasets.md).
