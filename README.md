# Adversarial Attacks on Text-Dependent Speaker Verification: WavLM vs ECAPA-TDNN

A comparative study of how two pretrained speaker-embedding models behave under **embedding-level adversarial attacks** in a **text-dependent speaker verification (TD-SV)** setting.

**Authors:** Oumaima Ouayres\*, Khaoula El Ater\*, Soufiane Hourri
Cadi Ayyad University, LAPSSII Laboratory, Morocco
\* Equal contribution

📄 [Project report (PDF)](./SV_ECAPA.pdf)

![Python](https://img.shields.io/badge/Python-3D314A?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-8E5572?style=flat-square&logo=pytorch&logoColor=white)
![SpeechBrain](https://img.shields.io/badge/SpeechBrain-B76E79?style=flat-square)
![HuggingFace](https://img.shields.io/badge/HuggingFace-D8A7B1?style=flat-square&logo=huggingface&logoColor=white)

---

## Overview

Text-dependent speaker verification checks whether a speaker is who they claim to be using a **fixed pass-phrase**. This project asks:

> How much do small, gradient-based perturbations in the embedding space degrade verification, and is one embedding model more robust than the other?

We compare:

| Model | Source | Embedding |
|---|---|---|
| **ECAPA-TDNN** | `speechbrain/spkrec-ecapa-voxceleb` | 192-dim |
| **WavLM** | `microsoft/wavlm-base-plus-sv` (`WavLMForXVector`) | 512-dim |

Both models are used **frozen** (no fine-tuning). Embeddings are L2-normalized and compared with **cosine similarity**.

---

## Method

1. **Data:** TIMIT corpus, fixed-phrase utterances. **SA1** is used for enrollment and **SA2** for testing. Speakers with both files are kept (16 speakers in the run reported here).
2. **Trials:** every enrollment/test speaker pair is scored. Trial types follow the TD-SV protocol: **TC** (target, correct phrase) and **IC** (impostor, correct phrase). TW/IW trials do not occur because SA utterances are fixed phrases.
3. **Attack:** a white-box **FGSM** perturbation applied to the test embedding to lower its cosine similarity with the target speaker's enrollment embedding, at ε ∈ {0, 0.002, 0.005, 0.01, 0.02}.
4. **Metrics:**
   - **EER** (Equal Error Rate)
   - **ASR** (Attack Success Rate): share of trials accepted on clean speech that become rejected after the attack, at the clean EER threshold

---

## Results (from the notebooks)

**WavLM** (`wavlm_TDSV.ipynb`)

| ε | 0.000 | 0.002 | 0.005 | 0.010 | 0.020 |
|---|---|---|---|---|---|
| EER | 2.50% | 3.33% | 4.17% | 5.42% | 13.75% |

**ECAPA-TDNN** (`ecapa-iwavlm-tdsv.ipynb`)

| ε | 0.000 | 0.002 | 0.005 | 0.010 | 0.020 |
|---|---|---|---|---|---|
| EER | 0.00% | 0.00% | 0.00% | 0.00% | 0.42% |
| ASR | 0.00% | 0.39% | 0.78% | 0.78% | 2.73% |

**Score separation on clean speech**

| Model | Genuine mean (std) | Impostor mean (std) |
|---|---|---|
| WavLM | 0.946 (0.020) | 0.622 (0.191) |
| ECAPA-TDNN | 0.667 (0.079) | 0.108 (0.085) |

**Takeaway:** WavLM's EER rises steadily as ε grows, while ECAPA-TDNN stays almost unaffected in this setting, helped by a much wider gap between genuine and impostor scores.

---

## Repository

| File | Content |
|---|---|
| `wavlm_TDSV.ipynb` | WavLM pipeline: data loading, embeddings, trials, FGSM attack, EER, score statistics (documented step by step) |
| `ecapa-iwavlm-tdsv.ipynb` | ECAPA-TDNN pipeline: same protocol, plus ASR and EER/ASR-vs-ε plot |
| `SV_ECAPA.pdf` | Project report |

---

## Run it

The notebooks were run on **Kaggle (GPU)** with the TIMIT corpus added as a dataset input.

```bash
pip install torch torchaudio transformers speechbrain scikit-learn matplotlib
```

Set `TIMIT_ROOT` to your local TIMIT path (default: `/kaggle/input/timitcorpus/timit`), then run the cells in order.

---

## Limitations

- Small evaluation set (16 speakers, one enrollment and one test utterance each), so results are indicative rather than conclusive.
- The attack perturbs **embeddings**, not raw audio. It measures embedding-space sensitivity, not a physically realizable audio attack.
- White-box setting: the attacker is assumed to know the model.

---

## Reference

The WavLM protocol follows the TD-SV adversarial evaluation approach of Sankala et al. (IIT Hyderabad).
