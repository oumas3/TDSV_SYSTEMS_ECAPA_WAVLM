# Speaker Verification: ECAPA-TDNN & WavLM

A comparative research experiment on speaker embeddings, cosine-similarity scoring, and embedding-level adversarial perturbations. Two pretrained speaker-verification models are evaluated on a small TIMIT subset to examine how verification scores change under an FGSM-style attack.

**Python · PyTorch · SpeechBrain · Hugging Face Transformers · scikit-learn**

[ECAPA notebook](ecapa-iwavlm-tdsv.ipynb) · [WavLM notebook](wavlm_TDSV.ipynb) · [Research report](SV_ECAPA.pdf)

## Research question

How do ECAPA-TDNN and WavLM speaker embeddings respond when a gradient-based perturbation is applied directly to the test embedding to reduce its similarity to the same speaker's enrollment embedding?

This repository contains exploratory notebooks and a collaborative report. The results below are transcribed from saved notebook outputs; they have not been independently rerun.

## Models and evaluation

| Component | Implementation |
| --- | --- |
| ECAPA-TDNN | `speechbrain/spkrec-ecapa-voxceleb` |
| WavLM | `microsoft/wavlm-base-plus-sv`, loaded with `WavLMForXVector` |
| Representation | Pretrained embeddings with L2 normalization |
| Scoring | Cosine similarity between enrollment and test embeddings |
| Enrollment / test | TIMIT SA1 / SA2 recordings |
| Saved run | 16 speakers, 256 pairwise trials: 16 genuine and 240 impostor |
| Perturbation strengths | ε ∈ {0, 0.002, 0.005, 0.01, 0.02} |

**Protocol clarification:** SA1 and SA2 are different sentences, each shared across TIMIT speakers. The implementation sets `same_password = True` without checking transcripts. Consequently, these experiments evaluate cross-sentence speaker matching and do not establish a strict same-password text-dependent protocol. See the [official TIMIT documentation](https://catalog.ldc.upenn.edu/docs/LDC93S1/timit.readme.html).

## Embedding-level attack

The notebooks extract a test embedding, compute the negative cosine similarity to its own speaker's enrollment embedding, and add ε times the sign of the loss gradient:

```python
loss = -cosine_similarity(test_embedding, enrollment_embedding)
adversarial_embedding = test_embedding + epsilon * sign(gradient(loss))
```

The perturbed embedding is then scored against every enrollment speaker. This models direct access to embeddings and aims to reduce genuine-speaker similarity. It does not generate adversarial audio or demonstrate an impersonation attack against a deployed voice-authentication system.

## Saved results

### Equal error rate

All values below are **percentages**, converted from the fractional EER values printed in the notebooks. Lower is better.

| ε | ECAPA-TDNN EER (%) | WavLM EER (%) |
| --- | ---: | ---: |
| 0.000 | 0.00 | 2.50 |
| 0.002 | 0.00 | 3.33 |
| 0.005 | 0.00 | 4.17 |
| 0.010 | 0.00 | 5.42 |
| 0.020 | 0.42 | 13.75 |

Sources: the ECAPA notebook's final epsilon sweep and the WavLM notebook's final `results` sweep. Values retain the precision of the saved outputs.

The EER implementations differ: ECAPA averages FPR and FNR at the nearest ROC crossing, whereas WavLM returns FPR at that crossing. Neither interpolates the crossing. Thresholds are recomputed for EER at each ε; these figures should be treated as exploratory observations rather than a standardized robustness benchmark.

### Threshold changes reported as “ASR”

Both final sweeps use a threshold derived from clean scores and divide by all 256 trials. Their success conditions differ:

| ε | ECAPA: accepted → rejected (%) | WavLM: any decision flip (%) |
| --- | ---: | ---: |
| 0.000 | 0.00 | 0.00 |
| 0.002 | 0.39 | 1.17 |
| 0.005 | 0.78 | 3.12 |
| 0.010 | 0.78 | 6.64 |
| 0.020 | 2.73 | 8.59 |

These columns are **different metrics** and should not be compared as a shared attack-success rate. An earlier WavLM cell defines success over clean-accepted genuine trials, but that function is overwritten before the final sweep.

Within this saved run, WavLM's EER increases more under the tested perturbations. The small speaker sample, different EER estimators, and embedding-space perturbation scales limit broader conclusions about model robustness.

## Inspecting and reproducing the experiments

1. Open the [ECAPA notebook](ecapa-iwavlm-tdsv.ipynb) or [WavLM notebook](wavlm_TDSV.ipynb) to inspect the code and saved outputs.
2. For a new run, provide an authorized TIMIT copy with each speaker's SA1 and SA2 audio files available. Dataset audio is not included in this repository.
3. Configure `TIMIT_ROOT`; the notebooks currently expect `/kaggle/input/timitcorpus/timit`.
4. Use a Python notebook environment with PyTorch, torchaudio, NumPy, scikit-learn, Matplotlib, SpeechBrain, and Transformers. Model downloads require network access. CUDA is used when available, otherwise CPU.
5. Resolve the notebook issues below before attempting a clean run, then record package versions, the selected speaker IDs, trial lists, and evaluation definitions alongside new outputs.

**Reproduction status:** a clean top-to-bottom execution is not verified. There is no pinned environment or automated evaluation entry point in the current repository.

The WavLM notebook uses `TIMIT_ROOT` before its later assignment, contains a malformed exploratory cell, and includes saved dependency errors. Some optional display cells also reference external Kaggle figures. The audio loaders discard the loaded sample rate and assume 16 kHz; input rates and decoding need validation before rerunning. Saved later outputs do not establish that every cell runs successfully in a fresh session.

## Report and implementation differences

The [report](SV_ECAPA.pdf) is retained as the original research artifact. This README distinguishes its claims from the inspected implementation:

- The report describes balanced trials and an identical-phrase protocol; the saved notebooks show 16 genuine / 240 impostor trials and SA1-to-SA2 matching.
- The report's baseline table lists `0.1375` and `0.0042` under an EER-percent heading. These match fractional outputs at ε = 0.02 rather than the clean baseline. The table above uses the actual clean outputs and explicit percentage conversion.
- The abstract's `64.28%` ASR claim is not supported by the final saved sweeps inspected here.
- The implementation perturbs embeddings to reduce genuine similarity; claims about non-password audio bypassing authentication require a separate experiment.

## Focused next steps

- Specify and validate phrase-aware trials, including wrong-phrase cases if pursuing text-dependent verification.
- Use one EER estimator and a shared, explicitly defined attack-success metric across both models.
- Separate threshold calibration from final evaluation and export per-trial scores.
- Produce a clean notebook run with pinned dependencies and a documented speaker subset.
- Evaluate more speakers and quantify uncertainty before making general robustness claims.

These are planned improvements, not implemented features.

## Attribution

The accompanying report, **“Adversarial Attacks on Text-Dependent Speaker Verification: A Comparative Study Using WavLM and ECAPA,”** is dated 30 December 2025 and credits **Oumaima Ouayres, Khaoula Elater, and Soufiane Hourri**. It identifies Oumaima and Khaoula as equal contributors. Individual implementation responsibilities and publication status are not specified here.

The experiments use pretrained models from SpeechBrain and Microsoft/Hugging Face. Their model terms and TIMIT's data-access terms apply separately. No repository license is added by this README.
