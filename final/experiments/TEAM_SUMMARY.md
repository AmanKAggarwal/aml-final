# Part 2, explained simply (Dec 14, 2026)

## The task in one sentence
We get a clinical trial (its phase, diseases, drugs, and the long list of who can and can't join),
and we guess the chance it succeeds. Kaggle scores us with **log loss**: lower is better, and being
confidently wrong is punished hard.

## How we test ideas (two "practice exams")
- **Official check:** learn from the training trials, grade on the validation trials.
- **Time-shifted check (Jacob's idea):** learn from trials that started **up to 2010**, grade on trials
  from **2011-2013**. The Kaggle test trials all start **2014 or later**, so this "predict the future"
  check is the one that matches Kaggle best. We trust it most.
- We use a **bootstrap**: we re-grade on many random resamples to see whether a gain is real or luck.
  "Not significant" means the gain could easily be luck.

---

## 1. Our midterm model: "count the words"
- Turn each trial's text into word counts (**TF-IDF**: words that are common in this trial but rare
  overall get more weight).
- **Model 1, logistic regression:** each word gets a "good sign / bad sign" score, and they're added up.
- **Model 2, gradient-boosted trees:** first squash the thousands of word counts into 100 summary
  numbers (**SVD**), add a few counts (how many drugs, diseases, etc.) and the phase, then let decision
  trees find patterns.
- **Final answer = 70% model 1 + 30% model 2.**
- Scores: official **0.5515**, time-shifted **0.5204**, Kaggle about **0.594**.
- Weakness: it only knows words it has seen. A new drug name after 2010 means nothing to it.

## 2. Jacob's model B: "understand the meaning"
- He used **PubMedBERT**, a language model already trained on millions of medical papers. We **don't
  retrain it** ("frozen"); we just ask it to turn text into 768 numbers that capture meaning.
- He did this separately for the **inclusion list, exclusion list, diseases, and drugs**
  (4 x 768 numbers per trial). These are the "embeddings".
- He then:
  - gave a 32-number summary of the embeddings to the trees (alongside the old word features), and
  - trained a small neural network (**MLP**) on the embeddings and mixed it in at 20%.
- Scores: official **0.5529** (same as midterm), time-shifted **0.5116** (clearly better),
  Kaggle **0.5867** (we were 15th of 51).
- Why it helps: "kidney cancer" and "renal carcinoma" now look similar even if the exact words differ,
  so it **generalizes to future trials** better.
- Lesson he found: **mixing different kinds of models beats making one model stronger.**

## 3. What we tried on top of B (all honest results)

| What we tried | Plain-English idea | Did it beat B? |
|---|---|---|
| **Drug chemistry / ADMET** | Compute drug properties from the molecule (size, solubility, toxicity alerts), like HINT does | ❌ Rules did nothing. Molecule "fingerprints" helped the **midterm** model a little (-0.002), but **nothing on top of B** (B already knows the drugs from the drug embedding) |
| **Multi-task (stopping reasons)** | Teach the network to also guess *why* a trial failed (safety, money, efficacy...) | ❌ -0.0009, not significant. Only 1,503 trials have a reason; too little extra info |
| **Fine-tuning BiomedBERT** (Colab GPU, 3 seeds) | Retrain the whole language model on our trials instead of freezing it | ❌ Worse on its own (0.529 vs 0.512), unstable between runs, ~0 gain when mixed in. 110M parameters vs ~7k trials = memorizes instead of learning; also had to cut long criteria at 512 tokens |
| **Topic groups** (from the SPOT paper) | Cluster similar trials; tell the model how each group usually does | ❌ +0.0002 (no change) |
| **Part-to-part similarity** (MEXA-CTP paper) | How similar is the drug text to the disease text, etc. | ❌ +0.0004 (no change) |
| **Noise training + per-part helpers** (LIFTED paper) | Make the network robust by adding noise; give each part its own mini-predictor | ❌ +0.0007 (slightly worse) |
| **Learned mixing weights** | Let the data choose the 70/30/20 percentages | ❌ Weights learned on one check made the other check worse; the hand-picked weights are more robust |

**Bottom line: B is our final model.** Eight different ideas, three of them taken from recent research
papers, couldn't beat it. That itself is a finding: **almost all the useful signal is in the trial
text, and frozen medical embeddings already capture it.**

## 4. Things worth saying in the report
1. **Why we beat HINT (0.611 on Kaggle vs our 0.587):** HINT is a complex graph model with
   many pretrained parts (molecules, diseases, ADMET), trained on its own pre-2014 data and not adapted to
   ours; ours is simple, uses frozen medical
   embeddings, and was checked on a "predict the future" split. Simple + robust beat complex here.
2. **The time effect is huge.** In the training data, success rates rise a lot for recent trials
   (Phase III: 41% before 2003 -> 96% for 2013 starts). Likely cause: the training data only includes
   trials **finished before 2014**, so a 2013 trial in it must have finished fast, and fast finishers are
   mostly successes. Test trials (2014+) don't have this filter. This is why "predict the future" testing
   matters.
3. **Honest negatives are insight:** chemistry, failure reasons, fine-tuning, and paper tricks didn't
   help; we can explain why for each (above).
4. **Leakage rules we followed:** never used validation answers to train; never used HINT's or the
   benchmark's own test results (a 2026 paper publishes the post-2014 success rates of this exact
   benchmark; tuning to those would be peeking at the Kaggle answers, so we didn't).

## 5. To-do
- [ ] **Select 2 final Kaggle submissions** (currently 0/2 selected). Suggest: B (0.5867) + one backup.
- [ ] Report figures: success rate by start year and phase; the table above; stopping-reason errors.
- [ ] Write Part 2 sections: model description, comparison vs midterm and HINT, limitations.
- [ ] Clean up `final/` code folder; refit on train+val is already done for B's test predictions.

## Where the files are
- ADMET / chemistry: `Project/part2_admet/` (`RESULTS.md`)
- Multi-task + fingerprints on B: `Project/part2_multitask/RESULTS.md`
- Fine-tuning notebook and results: `Project/part2_finetune/` (`RESULTS.md`)
- Paper ideas + learned weights: `Project/part2_multitask/final/part2_paper_ideas.py`, `part2_stack.py`,
  results in `final/results/paper_ideas_*.csv`
