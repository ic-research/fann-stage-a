# FANN stage A: a familiarity gate did not save cost

**I/C Research · short report · 13 Dec 2026**

## Summary

- **Question.** Can a model save work by noticing that an input looks like one it has seen before?
- **Answer, in this test: no.** On bank questions (W3), the gate routed nothing and saved **0%**. The bar was **20%**.
- **Camera photos (W2)** were not run in full. A quick check on a quarter of the photos found that reused answers were wrong far too often.
- **Verdict.** Stage A did not pass. Gate 1 needs both workloads, and W3 did not meet it.
- **Contribution label.** Gate 2 did not pass, so the protocol requires this to be called **"another cascade"**.

This result is about one design and these models. It does not show that a familiarity signal cannot work.

## What we tested

A gate in front of a model sends each input down one of three routes:

- **Full:** run the big model.
- **Light:** run a smaller model.
- **Reuse:** return the answer given to a similar earlier input.

The gate decides how familiar an input is by comparing the big model's internal activations (its "signature") with those of earlier inputs.

The protocol was frozen on **5 Nov 2026**, before any result (commit `fbc3afa`, 13:05 IST). It has nine dated amendments. The decision date moved from 12 Dec to 20 Dec because the implementation was delayed.

**Pass rules**

| Rule | The system must |
|---|---|
| Gate 0 | cost less than an exact cache |
| Gate 1 | save at least 20% on **both** W2 and W3, losing at most 1% quality, with at most 1% wrong among shortcut answers |
| Gate 2 | beat the simpler methods on inputs that are familiar but hard |

"Wrong" means a different answer from the big model, not from the true label.

## W3: bank questions (BANKING77, 77 intents)

**Setup**

- Big model: BERT-base. Small model: DistilBERT. Both fine-tuned by us on 5,000 queries.
- 2,503 queries to choose thresholds. 3,080 official test queries, read once.
- Gate depths: layers 3, 6 and 9. History size: 1,000 or all.

**One failed run.** The first fine-tuning recipe scored 0.638 against a bar of 0.85. We changed the recipe by amendment (v0.4.2), using training data only, and ran once more. The models scored 0.903 and 0.907.

**Choosing thresholds.** No method found a setting that was both safe and cheaper than BERT.

| Method | Safe settings that use a shortcut | Result |
|---|---|---|
| Our gate | 0 of 72 | route nothing |
| Similar-question cache (B2) | 0 of 16 | never reuse |
| Small model when confident (B3) | 4 of 9 | all four cost more than BERT, so none chosen |
| Trained predictor (B3b) | 0 of 27 | never use the small model |

**This is not only a strict-statistics problem.**

- Of the 72 gate settings, 8 had an observed error rate of 1% or less. **All 8 were slower than plain BERT.**
- The best saving of any setting was **12.2%**, at **4.9%** wrong. It missed both bars.

**Test results**, on 3,080 queries (3 orderings × 3 repetition rates):

| System | Used a shortcut | Different from BERT | Saving |
|---|---|---|---|
| Always BERT (B0) | 0% | 0% | 0% |
| **Our gate** | 0% | 0% | **0%** |
| Exact cache (B1) | 0% | 0% | 0% |
| B2, B3, B3b | 0% | 0% | 0% |
| Always DistilBERT (B4) | 100% | 5.5% to 7.8% | 49.7% |

- Running the gate and then taking no shortcut would cost 1.1% to 4.8% more than plain BERT.
- DistilBERT alone halves the cost but breaks the 1% limit.
- About 45% of test queries closely resembled an earlier one. **Familiar inputs were common; safe shortcuts were not.**
- Gates 0, 1 and 2: **not met.**

## W2: camera-trap photos (CCT-20), quick check only

This was **not** the protocol's W2 test. It was a short check, made to decide whether the full run was worth building.

**Setup**

- Big model: SpeciesNet v4.0.3b. 14,503 photos from the fit split, in capture order.
- Reuse only. No small model was built.
- Rule, fixed before seeing results: go only if at least 30% of photos can reuse an answer, at most 0.5% of those differ, and at least 20% of model time is saved.

**Result: no-go.** None of 84 settings passed.

- The most accurate setting that reused enough and saved enough: 36% reused, 20% saved, **16% different**.
- The lowest error of any setting was **2.8%**, when reusing only 1% of photos.
- SpeciesNet itself gave the next photo in a burst a **different label 14.5% of the time**.

A likely reason, which we did not test: the background stays the same while the animal moves, so photos look alike but need different answers.

Unlike W3, there was time to save here. The first gate depth took 3.7 ms of the model's 29.8 ms. The accuracy of reuse was the problem.

## What we learned

- **Looking similar is not the same as needing the same answer.** Both tasks showed this.
- **A fast big model leaves little room.** On W3, BERT took 6.5 ms and DistilBERT 3.3 ms, so gate overhead ate most of the gain.
- **A 1% limit needs a lot of calibration data.** Each W3 gate setting needed at least 724 shortcut answers with no errors to be proven safe.

## Limits

- **Costs are simulated** from part timings on one NVIDIA A10 GPU. The serving measurement (E5) was not run.
- **The safety bound is approximate** for gates with memory, because each decision depends on earlier ones. It also assumes calibration and test data are alike.
- **One setup only:** these models, mean-pooled signatures, nearest-neighbour matching, 12 threshold pairs.
- **The W2 check is weaker evidence** than W3: reuse only, fit split only, and its own go/no-go rule.

## Not done, and removed

| Item | Status |
|---|---|
| W2 full test | Not run. No model ran on the risk-control or test photos. |
| X1, an extra small model on distil labs | **Never built, so not run.** It had to be fixed before the W3 test data was read, so it cannot now be run as written. |
| E5 serving measurement | Not run. |
| B5, frame-delta baseline | Removed before the freeze, to save time and because W2 is classified one photo at a time. |
| W1, a third workload | Removed before the freeze. |

## Where the evidence is

| Item | Location |
|---|---|
| Protocol and amendments | [ic-research/fann-stage-a](https://github.com/ic-research/fann-stage-a) |
| W3 models | [reference](https://huggingface.co/ic-research/banking77-bert-base-w3), [light](https://huggingface.co/ic-research/banking77-distilbert-w3) |
| W3 reference weights, sha256 | `4b97d363ba36242a37474cc19ca9adfef355c989a51489000a0e42182e603501` |
| W3 light weights, sha256 | `8d3966629d225d0564853ff45d21c5d7596fe9570989a3a7053250e8bd856e67` |
| W3 frozen configuration, sha256 | `83fff291692f65c55280200ca61c970f1a6656f392b2059464371573228de04e` |
| Code and tests | [code/](https://github.com/ic-research/fann-stage-a/tree/ed4429f/code) |
| W3 frozen configuration | [w3_frozen.json](https://github.com/ic-research/fann-stage-a/blob/ed4429f/code/recipes/familiarity/w3_frozen.json) |
| W3 raw table of every test run | [runs.csv](https://github.com/ic-research/fann-stage-a/blob/ed4429f/code/recipes/familiarity/w3_results/runs.csv) |
| W2 reference weights, sha256 | `da4a3010e5d47cecd7db4936ddccd7f444ca6024df8e5bbe9cdd624c92277f7f` |
| W2 check, every setting | [w2_check_results.json](https://github.com/ic-research/fann-stage-a/blob/ed4429f/code/recipes/familiarity/w2_check_results.json) |
| Seeds | split and training `20261030`; test streams `0`, `1`, `2` |
