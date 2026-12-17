# FDIA Alarm Defense — False Data Injection Attacks on Industrial Fault Detectors

[![IEEE TII](https://img.shields.io/badge/IEEE%20TII-Published-blue)](https://doi.org/10.1109/TII.2026.3706853)
[![Python](https://img.shields.io/badge/Python-3.8%2B-green)](https://www.python.org)
[![Platform](https://img.shields.io/badge/Benchmark-Tennessee%20Eastman%20Process-orange)](https://www.kaggle.com/datasets/averkij/tennessee-eastman-process-simulation-dataset)
[![License](https://img.shields.io/badge/License-MIT-lightgrey)](LICENSE)

---

## 📄 Associated Publication

> **A Novel False Data Injection Attack Threat Model Targeting Industrial Fault Detectors and Corresponding Countermeasures**
>
> Yuchen Jiang\*, **Christian E. Bamogo**, André M. H. Teixeira, Jingwei Dong, Hao Wang, Ming Liu, and Hao Luo
>
> *IEEE Transactions on Industrial Informatics*, vol. 22, no. 11, pp. 10289–10300, Nov. 2026
>
> DOI: [10.1109/TII.2026.3706853](https://doi.org/10.1109/TII.2026.3706853)

---

## 🔍 Overview

This repository provides research code, reproducibility materials, and selected experiments associated with the paper above.

Modern industrial processes rely on **data-driven fault detectors** (e.g., DAE-PCA, KPCA) to trigger alarms when anomalies occur. This work exposes a critical and previously underexplored vulnerability: **False Data Injection Attacks (FDIAs) can maliciously inflate the False Alarm Rate (FAR) of these detectors**, causing alarm flooding and misleading operators into unnecessary fault searches.

### Key Contributions

- **Novel FDIA Threat Model** — a practically plausible attacker model targeting the *monitoring layer* (not the control layer), with sparse channel intrusion and mild assumptions on attacker capability
- **Chattering Alarm Attack** — a novel FDIA scheme using a temporal-spatial dual trigger mechanism to maximize alarm flooding
- **Precise FAR Control** — a method for mapping attack parameters to alarm frequency, enabling targeted adjustment of how often alarms fire
- **Countermeasures** — robustness enhancement via threshold adaptation and delay-timer mechanisms that effectively resist the proposed attacks

### Key Result

> The proposed FDIA scheme increases the False Alarm Rate (FAR) of the DAE-PCA fault detector by **10% on average** across 21 TEP fault scenarios, while remaining stealthy to standard detection baselines.

---

## 🧭 Research Story / Method Overview

The work focuses on a security gap that is easy to overlook in industrial CPS: an attacker may target the **fault-monitoring layer itself**, not only the controller or physical process. Instead of directly destabilizing the plant, the attacker manipulates detector inputs so that the monitoring system produces misleading alarm behavior.

The attack/defense story follows three main stages:

> **Temporal–spatial triggering → bounded adaptive FDIA generation → lightweight post-processing defense**

### 1. Targeting the Monitoring Layer

The attack is designed around industrial fault detectors such as **KPCA** and **DAE-PCA**, where residual statistics are compared with learned thresholds to determine whether the process is normal or faulty. The threat model assumes limited channel access rather than unrestricted manipulation of the whole plant.

### 2. Temporal–Spatial Triggering

The attack signal combines **temporal** and **spatial/statistical** triggering so that the FDIA is activated only when one of the triggering conditions is satisfied.

- **Temporal triggering** creates intermittent attack windows and controls the burst duration/duty cycle.
- **Spatial triggering** uses the detector statistic relative to a data-driven quantile threshold to identify moments favorable for attack activation.
- The two conditions are merged through a gating rule, enabling intermittent and targeted manipulation under limited attack resources.

This mechanism is designed to induce repeated threshold crossings and chattering-alarm behavior without continuously perturbing the monitored process.

<p align="center">
  <a href="figs/method-temporal-spatial-trigger.webp">
    <img src="figs/method-temporal-spatial-trigger.webp" alt="Temporal-spatial dual triggering mechanism" width="760">
  </a>
</p>

### 3. Adaptive Attack Generation

The overall FDIA generation rule forms a **closed-loop attack design** using the attacked monitoring statistic as feedback.

The signal passes through three stages:

1. **Proportional regulation** — the raw attack gain is tuned according to the distance between the current SPE and its threshold.
2. **Saturation** — the perturbation is clipped inside a bounded attack range.
3. **Multiplicative gating** — the attack is activated only when the temporal/spatial triggering condition is satisfied.

Conceptually:

```text
SPE / threshold distance
        ↓
proportional amplitude tuning
        ↓
bounded saturation
        ↓
temporal–spatial gating
        ↓
FDIA signal
        ↺ attacked SPE feedback
```

<p align="center">
  <a href="figs/method-fdia-generation-rule.webp">
    <img src="figs/method-fdia-generation-rule.webp" alt="Closed-loop FDIA generation rule" width="760">
  </a>
</p>

### 4. Alarm-Frequency Manipulation

A central contribution is the mapping between attack parameters and the resulting **alarm frequency / alarms per minute (APM)**. This makes the attack objective more operational than simply maximizing a detector statistic: the attacker can tune the disturbance toward a desired alarm behavior.

### 5. Lightweight Defense

The defense is deliberately designed as a **lightweight post-processing layer**, requiring **no model retraining** and **no access to internal detector information**.

Its design is motivated by industrial alarm-management requirements such as **ISA-18.2** and **EEMUA 191**, which emphasize controlling alarm rates and avoiding chattering or very short-duration alarms.

The defense is deployed between the fault detector and the alarm-management system:

- **Module 1 — Adaptive Thresholding:** updates the decision threshold using recent alarm-rate behavior to suppress repeated toggling.
- **Module 2 — Delay-Timer Mechanism:** requires consecutive exceedance evidence before confirming an alarm transition.

The result is a detector-agnostic defense architecture that can be layered onto existing monitoring systems without modifying the original detector structure.

<p align="center">
  <a href="figs/method-lightweight-defense.webp">
    <img src="figs/method-lightweight-defense.webp" alt="Lightweight post-processing defense strategy" width="760">
  </a>
</p>

### 6. Experimental Validation

The methodology is evaluated on the **Tennessee Eastman Process (TEP)** across 21 fault scenarios. The experiments examine attack effectiveness, alarm-frequency mapping, and the suppression achieved by the proposed defense.

| Attack behavior | Defense performance |
|---|---|
| ![FDIA-induced alarm behavior](figs/acf_spe_alarm.png) | ![Defended FAR across fault scenarios](figs/expC_defended_far_B.png) |

The full result set, including FAR lift, attack calibration, and countermeasure figures, is available in [`figs/`](figs/).

---

## 🏗️ Repository Structure

```
fdia-alarm-defense/
│
├── src/                          # Core implementation
│   ├── main.py                   # Main experiment runner
│   ├── model.py                  # DAE-PCA model definition
│   ├── dataset.py                # TEP dataset loader
│   ├── config.py                 # Experiment configuration
│   ├── attack_generator.py       # FDIA attack generation
│   ├── exp_harness.py            # Experiment harness (full pipeline)
│   ├── thresholds.py             # FAR/SPE threshold computation
│   ├── compute_act.py            # Activation computation
│   ├── visualize_attacks.py      # Attack visualization
│   ├── make_figs.py              # Publication-quality figure generation
│   └── utils.py                  # Utility functions
│
├── notebooks/
│   └── demo_experiment.ipynb     # Reproducible demo on TEP Fault 5
│
├── figs/                         # Key result figures from the paper
│   ├── acf_spe_alarm.png
│   ├── countermeasures_block2.png
│   ├── expC_attack_vs_defended_scatter_B.png
│   ├── expC_defended_far_B.png
│   ├── far_lift_bar.png
│   └── kc_effect.png
│
├── data/
│   └── README_data.md            # Instructions to download TEP dataset
│
├── requirements.txt
├── .gitignore
└── LICENSE
```

---

## ⚙️ Installation

```bash
git clone https://github.com/ChrislyTech/fdia-alarm-defense.git
cd fdia-alarm-defense
pip install -r requirements.txt
```

---

## 🚀 Quick Start

### 1. Download the dataset

Follow the instructions in [`data/README_data.md`](data/README_data.md) to download the **Tennessee Eastman Process (TEP)** benchmark dataset and place it in the `data/` folder.

### 2. Run the main experiment

```bash
cd src
python main.py
```

This runs the full attack pipeline on the DAE-PCA detector for the default fault scenario (IDV5) and outputs results and figures.

### 3. Reproduce all figures

```bash
cd src
python make_figs.py
```

### 4. Interactive demo

Open and run the notebook for a step-by-step walkthrough:

```bash
jupyter notebook notebooks/demo_experiment.ipynb
```

---

## 🧪 Experimental Setup

| Component | Details |
|---|---|
| **Benchmark** | Tennessee Eastman Process (TEP) — 21 fault scenarios (IDV1–IDV21) |
| **Fault Detector** | DAE-PCA (Deep Autoencoder-based Principal Component Analysis) |
| **Monitoring Statistic** | SPE (Squared Prediction Error) |
| **Attack Type** | False Data Injection Attack (FDIA) — chattering alarm variant |
| **FAR Target Range** | 3%, 10%, 20%, 25%, 30%, 40%, 50% |
| **Key Metric** | False Alarm Rate (FAR) lift under attack vs. baseline |

---

## 📊 Selected Results

### Attack effectiveness across fault scenarios

The FDIA scheme successfully elevates the FAR across all 21 TEP fault scenarios with an average FAR lift of **~10 percentage points**.

*(See `figs/` for full experimental figures)*

### Figures

| | |
|---|---|
| ![SPE monitoring statistics under normal conditions vs. FDIA attack](figs/acf_spe_alarm.png) | ![FAR lift across 21 TEP fault scenarios under the proposed FDIA scheme](figs/far_lift_bar.png) |
| *SPE monitoring statistics under normal conditions vs. FDIA attack* | *FAR lift across 21 TEP fault scenarios under the proposed FDIA scheme* |

![FAR comparison: baseline vs. under attack vs. after countermeasure](figs/expC_defended_far_B.png)
*FAR comparison: baseline vs. under attack vs. after countermeasure*

### Summary Results

| Metric | Value |
|---|---|
| Fault scenarios tested | 21 (IDV1–IDV21) |
| Average FAR lift under attack | ~10 percentage points |
| FAR target range evaluated | 3%, 10%, 20%, 25%, 30%, 40%, 50% |
| Countermeasure FAR recovery | Returns to near-baseline |
| Attack type | Chattering alarm (temporal-spatial dual trigger) |
| Detector type | DAE-PCA (SPE statistic) |

---

## 🔗 Related Work & Dependencies

- **TEP Dataset**: Downs & Vogel (1993) — available on [Kaggle](https://www.kaggle.com/datasets/averkij/tennessee-eastman-process-simulation-dataset)
- **DAE-PCA Baseline**: Ren et al. (2024), *Journal of Industrial Information Integration*
- **Alarm Management Standards**: ISA-18.2 (2009), EEMUA 191 (2024)

---

## 🔮 Research Directions

- [x] FDIA threat model targeting data-driven industrial fault detectors
- [x] Chattering-alarm attack design with controllable alarm frequency
- [x] Delay-timer and threshold-adaptation countermeasures
- [ ] Broader evaluation across additional fault-detection architectures
- [ ] Attack–fault discrimination and resilient monitoring
- [ ] Extension toward real-time and networked industrial CPS settings

---

## 📖 Citation

If you use this code in your research, please cite our paper:

```bibtex
@article{jiang2026fdia,
  title   = {A Novel False Data Injection Attack Threat Model Targeting Industrial
             Fault Detectors and Corresponding Countermeasures},
  author  = {Jiang, Yuchen and Bamogo, Christian E. and Teixeira, Andr{\'e} M. H.
             and Dong, Jingwei and Wang, Hao and Liu, Ming and Luo, Hao},
  journal = {IEEE Transactions on Industrial Informatics},
  year    = {2026},
  volume  = {22},
  number  = {11},
  pages   = {10289--10300},
  doi     = {10.1109/TII.2026.3706853}
}
```

---

## 🤝 Authors

| Author | Affiliation |
|---|---|
| **Yuchen Jiang** *(Corresponding)* | School of Astronautics, Harbin Institute of Technology, China |
| **Christian E. Bamogo** | School of Astronautics, Harbin Institute of Technology, China |
| **André M. H. Teixeira** | Department of Information Technology, Uppsala University, Sweden |
| **Jingwei Dong** | Division of Systems and Control, Uppsala University, Sweden |
| **Hao Wang** | School of Astronautics, Harbin Institute of Technology, China |
| **Ming Liu** | Harbin Institute of Technology, China |
| **Hao Luo** | School of Astronautics, Harbin Institute of Technology, China |

---

## 📬 Contact

Christian E. Bamogo — [christianbamogo7@gmail.com](mailto:christianbamogo7@gmail.com) | [GitHub @ChrislyTech](https://github.com/ChrislyTech)
