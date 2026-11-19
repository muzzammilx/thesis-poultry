# Thesis references

Bibliography for **Adversarially Robust CV for Poultry Disease Detection within a
Multi-Agent Architecture for Cross-Segment Loss Prediction**.

- Full BibTeX: [`references.bib`](references.bib) — drops straight into LaTeX/Word.
- **PDFs are not committed** (copyright). Keep your own copies in a local
  `references/pdfs/` folder — it's git-ignored. Only open-access papers (marked
  **OA** below) may legally be redistributed if you ever need to.
- **Verified 2026-11-19** against publisher pages. One correction was made
  (Luo et al. authors). Only ⚠️ `degu2023`'s article number is still worth a
  final glance; everything else is confirmed.

## A. Poultry disease detection (CV) — the baseline task

| Ref | Paper | Venue (Year) | Link | |
|---|---|---|---|---|
| machuve2022 | Poultry diseases diagnostics models using deep learning | Front. AI (2022) | [10.3389/frai.2022.733345](https://doi.org/10.3389/frai.2022.733345) | **OA** · base paper + dataset |
| degu2023 | Smartphone-based detection & classification of poultry diseases from fecal images | Smart Agric. Tech. (2023) | [10.1016/j.atech.2023.100221](https://doi.org/10.1016/j.atech.2023.100221) | ⚠️ |
| wang2019 | Recognition & classification of broiler droppings via deep CNN | J. Sensors (2019) | [10.1155/2019/3823515](https://doi.org/10.1155/2019/3823515) | |
| zhuang2019 | Detection of sick broilers by image processing & deep learning | Biosyst. Eng. (2019) | [10.1016/j.biosystemseng.2019.01.003](https://doi.org/10.1016/j.biosystemseng.2019.01.003) | |
| okinda2019 | Machine vision for early detection/prediction of sick birds | Biosyst. Eng. (2019) | [10.1016/j.biosystemseng.2019.09.015](https://doi.org/10.1016/j.biosystemseng.2019.09.015) | |

## B. Adversarial ML foundations — the attacks & defenses

| Ref | Paper | Venue (Year) | Link |
|---|---|---|---|
| goodfellow2015 | Explaining and harnessing adversarial examples (FGSM) | ICLR (2015) | [arXiv:1412.6572](https://arxiv.org/abs/1412.6572) |
| madry2018 | Towards deep learning models resistant to adversarial attacks (PGD) | ICLR (2018) | [arXiv:1706.06083](https://arxiv.org/abs/1706.06083) |
| carlini2017 | Towards evaluating the robustness of neural networks (C&W) | IEEE S&P (2017) | [arXiv:1608.04644](https://arxiv.org/abs/1608.04644) |
| croce2020 | AutoAttack: reliable robustness evaluation | ICML (2020) | [arXiv:2003.01690](https://arxiv.org/abs/2003.01690) |
| zhang2019trades | TRADES: robustness–accuracy trade-off | ICML (2019) | [arXiv:1901.08573](https://arxiv.org/abs/1901.08573) |
| xu2018 | Feature squeezing: detecting adversarial examples | NDSS (2018) | [arXiv:1704.01155](https://arxiv.org/abs/1704.01155) |
| brown2017patch | Adversarial patch (physical attack) | NeurIPS-W (2017) | [arXiv:1712.09665](https://arxiv.org/abs/1712.09665) |
| hendrycks2019 | Benchmarking robustness to common corruptions | ICLR (2019) | [arXiv:1903.12261](https://arxiv.org/abs/1903.12261) |

## C. Adversarial attacks in applied domains — the gap

| Ref | Paper | Venue (Year) | Link | |
|---|---|---|---|---|
| luo2021 | Adversarial attacks & detection on plant disease identification | Appl. Sci. (2021) | [10.3390/app11041878](https://doi.org/10.3390/app11041878) | **OA** |
| finlayson2019 | Adversarial attacks on medical machine learning | Science (2019) | [10.1126/science.aaw4399](https://doi.org/10.1126/science.aaw4399) | |
| echim2024 | Leaf disease classification w/ adversarial training + distillation | arXiv / SciTePress (2024) | [arXiv:2401.00334](https://arxiv.org/abs/2401.00334) | |

## D. Cross-segment loss prediction — the downstream task

| Ref | Paper | Venue (Year) | Link | |
|---|---|---|---|---|
| pirompud_doa_2024 | ML to predict dead-on-arrival of broilers (antibiotic-free) | Poultry Sci. 103(4) (2024) | [10.1016/j.psj.2024.103504](https://doi.org/10.1016/j.psj.2024.103504) | |
| pirompud_cond_2024 | ML modeling for condemnation risk assessment | Poultry Sci. 103(12) (2024) | [10.1016/j.psj.2024.104270](https://doi.org/10.1016/j.psj.2024.104270) | |
| alves2024 | Monitoring broiler mortality from feeding-behavior time series | Comput. Electron. Agric. (2024) | [10.1016/j.compag.2024.109124](https://doi.org/10.1016/j.compag.2024.109124) | |

## E. LLM-based multi-agent systems & resilience — the architecture

| Ref | Paper | Venue (Year) | Link | |
|---|---|---|---|---|
| guo2024survey | LLM-based multi-agents: a survey | IJCAI (2024) | [arXiv:2402.01680](https://arxiv.org/abs/2402.01680) | |
| huang2025resilience | Resilience of LLM multi-agent collaboration with faulty agents | ICML (2025) | [arXiv:2408.00989](https://arxiv.org/abs/2408.00989) | **the Inspector-agent basis for A2** |
| wu2023autogen | AutoGen: multi-agent LLM framework | arXiv (2023) | [arXiv:2308.08155](https://arxiv.org/abs/2308.08155) | |

## Datasets

| Ref | Dataset | Link | Role |
|---|---|---|---|
| machuve_dataset_2021 | Poultry faecal images (Tanzania) | [10.5281/zenodo.4628934](https://doi.org/10.5281/zenodo.4628934) | train + in-dist test |
| machuve_dataset_pcr_2021 | Poultry faecal images, PCR-annotated | [10.5281/zenodo.5801834](https://doi.org/10.5281/zenodo.5801834) | high-confidence test |
| adebayo_dataset_2023 | Poultry poo imagery (Nigeria) | [10.17632/8pnbzpt2k9.1](https://doi.org/10.17632/8pnbzpt2k9.1) | cross-dataset test |

---

### Verification status (2026-11-19)
Checked against publisher pages. Confirmed: machuve2022, wang2019 (DOI
10.1155/2019/3823515), luo2021 (**authors corrected** to Zhirui Luo, Qingqing Li,
Jun Zheng), finlayson2019, echim2024 (also SciTePress 2024), alves2024 (Comput.
Electron. Agric., art. 109124), pirompud_doa_2024 (Poultry Sci. 103(4), Apr 2024),
pirompud_cond_2024 (Poultry Sci. 103(12), Dec 2024), and the three datasets.
Still worth one glance: **degu2023** article number (100221).
