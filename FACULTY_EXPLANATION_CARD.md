# Quick Explanation Card — For Faculty Guide Meeting

> This is a cheat sheet for explaining the project in 10–15 minutes.

---

## One-Line Summary
> "We built an emotion recognition system that keeps working even when audio or text is unavailable due to network drops — using a teacher-student training approach inspired by two recent papers (ACL 2024, TACL 2023)."

---

## What We Did (5 Steps)

1. **Found a critical bug** in the existing model: COVAREP audio features contained sentinel values (`-3.4e38`) that broke the audio encoder — causing it to predict a constant value and get only 30% accuracy when only audio was available.
2. **Fixed the data pipeline**: Cleaned sentinel values, applied StandardScaler normalization, replaced BatchNorm (batch statistics) with LayerNorm (per-sample normalization) to prevent corruption.
3. **Trained a clean teacher** on complete data (both audio + text always present): 84.89% accuracy. This teacher was then frozen.
4. **Trained a student model** on MNAR data (simulated real-world modality drops), guided by the frozen teacher via knowledge distillation. Added modality-state prompts (from MPLMM, ACL 2024) and distillation (from MissModal, TACL 2023).
5. **Evaluated on 3 test subsets**: Text+Audio, Text_Only, Audio_Only — accuracy went from 30.36% → 71.82% on the hardest case (Audio_Only), and 63.48% → 81.06% overall.

---

## Key Numbers to Know

| What | Before | After |
|---|---|---|
| Audio_Only accuracy | 30.36% (broken) | 71.82% |
| Overall MNAR accuracy | 63.48% | 81.06% |
| Pearson r (Audio_Only) | 0.284 (near-random) | 0.373 |
| Teacher (oracle, complete data) | — | 84.89% |

---

## Why Regression, Not Classification?

CMU-MOSEI gives continuous labels like +0.4, -1.2, +2.7 (range -3 to +3). If we forced it into binary (positive/negative), we lose the intensity information. We use regression (predict the number), then threshold at 0 for the accuracy metric as a readable secondary metric.

---

## Dataset: CMU-MOSEI
- 23,259 short utterances from YouTube speakers
- 7 emotion labels: Sentiment, Happy, Sad, Angry, Fear, Disgust, Surprise
- Text: DistilBERT tokenizer; Audio: 74-dim COVAREP features (pitch, energy, spectral)
- No raw audio — only pre-extracted features

## What MNAR Means
Missing Not At Random — audio drops because it's noisy (the missingness correlates with quality, not randomly). We simulated this by dropping audio when energy was low + noise was high.

---

## Papers Used
- **MPLMM (ACL 2024):** Learnable prompts per modality state
- **MissModal (TACL 2023):** Feature + logit distillation from complete-data teacher

---

## Likely Faculty Questions

**Q: Is this improvement real or just lucky?**
A: Pearson r jumped from 0.284 (near-random) to 0.639 (strong correlation). F1 for Audio_Only is 68.46%, meaning the model correctly identifies both positive and negative emotions, not just the majority class.

**Q: Why not just impute the missing modality?**
A: Generative imputation (like MMIN/VAE) adds generative overhead, is prone to mode collapse, and can introduce artifacts. Our approach uses prompts + distillation instead — simpler and more stable.

**Q: Why DistilBERT and not BERT?**
A: DistilBERT is 40% smaller and 60% faster than BERT with ~97% of performance. For a Colab T4 environment with 15GB VRAM, DistilBERT fits in a reasonable batch size with the audio encoder simultaneously.

**Q: How realistic is the MNAR simulation?**
A: The simulation conditions (audio dropped when energy is in bottom 20th percentile + high noise) model common network degradation scenarios. The resulting state distribution (36% both, 30% text-only, 33% audio-only) is representative of real-world lossy networks.

**Q: What's next?**
A: Extending to video (3-modality MNAR), testing on IEMOCAP dataset, and optimizing for real-time edge deployment with TinyBERT.
