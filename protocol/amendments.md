# Amendments

**Rule.** Before the freeze, do not add an amendment. Change the draft in the file that owns the rule.

**Rule.** After the freeze, do not change a rule in the place where it stands. Add the change here.

Each amendment uses this block:

```text
Date:
Protocol version after this amendment:
What changed:
Why it changed:
Files:
```

## Change log before the freeze

**Explanation.** These entries record changes to the draft before the freeze. They are not amendments. Each change is already in the file that owns the rule.

Date: 21 Oct 2026
Protocol version after this amendment: v0.2
What changed: Fixed the familiarity signature and cosine-distance definition; gate depths; store sizes and FIFO eviction; restricted history entries to full-route outputs; specified workload reuse eligibility; set the 1% false-familiar target; and added an independent risk-control split with family-wise confidence correction. Added a conservative all-full fallback when calibration cannot support a safe threshold.
Why it changed: The v0.1 protocol left these implementation and error-control choices open. The amendment makes the gate reproducible, prevents reuse from propagating an approximate output, and prevents test-set tuning or unsupported low-risk claims.
Files: protocol/02-system.md; protocol/07-metrics.md

Date: 30 Oct 2026
Protocol version after this change: v0.3
What changed: Stage A uses two workloads: W2, Caltech Camera Traps (CCT-20), and W3, BANKING77. W1 moves to a later stage. Both tasks are classification with the B0 label as the tolerance, so `ε` is removed. Selected the W3 reference model and light path, and the W2 reference model (SpeciesNet v4.0.3b). The light-path rule now allows a published distilled, quantized, or pruned model for the same task, with a check that the light path does not already meet the bound on every input. Added B3b, the competence gate, on the same signature as the system. B4 is now "always light". B5 is removed. Gate 1 needs both workloads, and Gate 2 compares with the stronger of B3 and B3b. Wrote the split table, the slice embeddings and cutoffs, the repetition rates, batch size 32, the seeds, and the cost-accounting rules. The error control is now one family per workload and system, with Bonferroni for one threshold and fixed-sequence testing for the system's two thresholds. Measured the W3 natural near-repeat rate on the train split.
Why it changed: No document set met the licence and size properties. The 28 Oct decision added B3b. Our implementation plans supplied the concrete splits, candidates, and cost model. The v0.2 correction across all workloads would have needed more calibration inputs than the workloads have.
Files: protocol/03-workloads.md; protocol/04-models.md; protocol/05-baselines.md; protocol/06-data.md; protocol/07-metrics.md; protocol/08-gates.md; protocol/09-compute.md; protocol/10-open-items.md; protocol/terms.md; protocol/README.md

Date: 5 Nov 2026
Protocol version after this change: v0.4
What changed: W3 no longer uses the published BANKING77 checkpoints. It fine-tunes BERT-base and DistilBERT once on a new 5,000-query model-training split, with a fixed recipe. The W3 fit split is now 2,500 queries and the risk-control split is 2,503 queries. The near-repeat floor is now 30% at cutoff 0.85, measured on a stream of test-stream length. W3 store sizes are 1,000 and all records, so W3 has 6 cells and B2 has 16 candidates on W3. The light-path rule no longer needs a published model. Listed items may now be filled after the freeze as dated amendments, from calibration data only, before the workload's test stream is read. The freeze date moved to 5 Nov 2026. The four 30 Oct choices were confirmed on 5 Nov: W1 out of stage A, W2 as CCT-20, a smaller same-family light path with B4 as always light, and the per-workload error control. UA-DETRAC's rejection reason is corrected to its non-commercial licence. The W3 quality bar is 0.85, because the W3 models learn from about half of the train set. The 20% cost-saving bar and the 1% quality-loss cap are confirmed. The decision date is 12 Dec 2026. The GPU type and price move to the items filled after the freeze. The two W3 fine-tuned models are released with the recipe, so anyone can repeat the run. Notes that pointed to internal plans became rules or explanations in this text, or were removed.
Why it changed: A pre-freeze check showed 99.96% and 98.18% accuracy on the train set, against about 93.6% and 92.5% on the test set in the model cards. The published models had seen the planned calibration data, so a bound from that data would not hold on the test stream. The near-repeat rate at cutoff 0.90 falls from 41.9% over 10,003 queries to 23.4% over 3,080 queries, which is the test-stream length. A W3 store cannot reach 10,000 records.
Files: protocol/README.md; protocol/01-question.md; protocol/02-system.md; protocol/03-workloads.md; protocol/04-models.md; protocol/06-data.md; protocol/07-metrics.md; protocol/09-compute.md; protocol/10-open-items.md; protocol/terms.md

## Amendments after the freeze

Date: 11 Nov 2026
Protocol version after this amendment: v0.4.1
What changed: Added one extra experiment, X1, for W3 only. X1 is a small model for the BANKING77 task, built on the distil labs platform. It is scored as an extra always-light comparison on the same W3 test stream, with the same metrics and the same cost accounting as B4. X1 is not the W3 light path. It does not replace the fine-tuned DistilBERT or any baseline. It does not count toward Gate 1 or Gate 2.
X1 follows these rules. (1) X1 trains only on the W3 model-training split. It never sees the fit split, the risk-control split, or the test stream. (2) X1 is built once. Record the base model, the platform version and date, every setting that was chosen, and the number of builds. Fix them before any code reads the W3 test stream. Do not choose any setting with the test stream. (3) Record the name, version, and weight hash of X1 in the manifest before any code reads the W3 test stream, as 04-models.md requires for every model. If the weights cannot be downloaded, score X1 through the platform's interface on the W3 test stream, report quality only, and say that its cost cannot be compared and that no weight hash is available. (4) Run X1 as an always-light policy on the risk-control split. If its one-sided upper bound on disagreement with B0 is at most alpha, report that X1 meets the error bound on its own. This does not change the W3 light path. (5) Report X1 in every case, including if it matches or beats the system. (6) distil labs provided platform credits, $200 at sign-up. Name the credits in the report. distil labs has no say in the design, the analysis, or whether X1 is reported.
Why it changed: distil labs offered credits to build a small model for this task. The check shows how strong a small W3 model can get, so a reader can judge whether B4, the always-light baseline, is a weak one. The experiment is added before any run on the W3 test stream, and X1 is reported whichever way it comes out.
Files: protocol/amendments.md; protocol/README.md

Date: 14 Nov 2026
Protocol version after this amendment: v0.4.2
What changed: The W3 fine-tuning recipe in 04-models.md changes from learning rate `2 × 10^-5` and 4 epochs to learning rate `5 × 10^-5` and 10 epochs. Every other item stays as written: AdamW, weight decay 0.01, linear decay to 0, no warm-up, batch size 32, maximum length 64, seed `20261030`, the splits in 06-data.md, and the two base revisions. The rule "fine-tune once" now means once with this recipe, for both models, in one run.
The first run used the earlier recipe and failed the quality bar. It is a recorded failed run and is not used for anything else. On the risk-control split the reference model scored 0.6384 against gold, and the bar is 0.85. The light path scored 0.6904. Disagreement between the two was 30.56% (765 of 2,503). Weight hashes: reference `c0f1f521edd89f2b4218f9888d4ff22d7ae9ae292a333601f24fbcf560e88e07`, light `f83aa57cef3604f43f646c844d3da84aa23b00e0d9cc01f15125ad7b7f32cacf`. The weights stay on the `fann-stage-a` Volume under `w3/failed-v0.4.1`. No threshold, no baseline selection, and no test-stream read used these models.
The new recipe follows these rules. (1) It was chosen with the model-training split only. A diagnostic held out 500 of the 5,000 queries, trained on the other 4,500, and compared six recipes on the held-out 500. The frozen recipe scored 0.638 for BERT-base and 0.650 for DistilBERT. Learning rate `5 × 10^-5` with 10 epochs scored 0.900 and 0.910. The diagnostic never read the fit split, the risk-control split, or the test stream. (2) The risk-control split was read once before this change, by the failed run's quality check. It was not used to choose the new recipe. (3) The quality bar of 0.85 and the light-path rule in 04-models.md do not change. (4) The new run is the only run with the new recipe. If the reference model fails the bar again, report W3 as not meeting the quality bar. Do not train a third time without a further amendment. (5) Record the new weight hashes in the manifest before any code reads the W3 test stream.
Why it changed: The reference model failed the quality bar. The failed run stopped at a training loss of about 2.5, close to the loss of a random guess over 77 classes, which is 4.34. The diagnostic showed the same accuracy of about 0.64 on held-out model-training queries, and showed that a higher learning rate or more epochs fixes it. The data, the splits, the label handling, and the training code were checked and do not explain the failure. The bar was set before any model was run and stays at 0.85.
Files: protocol/amendments.md; protocol/README.md

Date: 14 Nov 2026
Protocol version after this amendment: v0.4.3
What changed: Filled the three W3 items under "Filled after the freeze" in 10-open-items.md: fine-tune the two models and write the weight hashes, measure the reference accuracy against the 0.85 bar, and run the always-light check. No rule changes. This amendment fills the two `[ ]` weight-hash slots of the W3 rows in the table in 04-models.md. Those slots read as written below, and the table is not edited in place.
The run followed the v0.4.2 amendment: one run, both models, learning rate `5 × 10^-5`, 10 epochs, and every other item of the recipe as in 04-models.md. It was made with the `quotient` repository at commit `085f235`, on one NVIDIA A10, with torch 2.6.0, transformers 4.48.3, and numpy 1.26.4. The results are on the `fann-stage-a` Modal Volume under `w3/final`.
Weight hashes (sha256 of `model.safetensors`). W3 reference, BERT-base, base revision `86b5e0934494bd15c9632b12f734a8a67f723594`: `4b97d363ba36242a37474cc19ca9adfef355c989a51489000a0e42182e603501`. W3 light path, DistilBERT, base revision `12040accade4e8a0f71eabdb258fecc2e7e948be`: `8d3966629d225d0564853ff45d21c5d7596fe9570989a3a7053250e8bd856e67`.
Inputs. Train CSV sha256 `b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b`, checked against the Hugging Face `PolyAI/banking77` train split with no mismatch in text or label over 10,003 rows. The split indices are in `w3/splits.json` on the Volume, written before any model ran: file sha256 `ea495d9381442365c4f43ce347f8ab14fb37005c681b324956d9f33f134b4b0c`, split digest `2588fce035ff155a9a67e9ffcb913916e850fb8c2240dbaceb138dae74394bb2`.
Quality bar, on the risk-control split of 2,503 queries. The reference model scored 0.9033 against the gold label. The bar is 0.85. The model passes. The light path scored 0.9073.
Always-light check. The light path and the reference model disagree on 145 of 2,503 queries, a rate of 0.0579. The one-sided Clopper-Pearson upper bound at significance 0.05 is 0.0662. This is above `α = 0.01`, so the light path is not too strong and stays as the W3 light path.
Why it changed: 10-open-items.md requires these values as dated amendments, from calibration data only, before any code reads the W3 test stream. The test stream has not been read. The code that ran has no path to it. The earlier failed run and its hashes are in the v0.4.2 amendment.
Files: protocol/amendments.md; protocol/README.md

Date: 14 Nov 2026
Protocol version after this amendment: v0.4.4
What changed: Recorded the release of the two W3 fine-tuned models, as the Release rule in 04-models.md requires. No rule changes. Both models are public on Hugging Face under `ic-research`, each with a model card that gives the recipe, the base revision, the split seed, and the weight hash. Reference model, BERT-base: https://huggingface.co/ic-research/banking77-bert-base-w3. Light path, DistilBERT: https://huggingface.co/ic-research/banking77-distilbert-w3.
The released `model.safetensors` files were downloaded again from Hugging Face on 14 Nov 2026 and hashed. The hashes equal the hashes in the v0.4.3 amendment: reference `4b97d363ba36242a37474cc19ca9adfef355c989a51489000a0e42182e603501`, light path `8d3966629d225d0564853ff45d21c5d7596fe9570989a3a7053250e8bd856e67`. Each repository also holds `manifest.json`, which records the recipe, the split hash, the epoch losses, and the package versions. The fine-tuning code is in the `quotient` repository, `recipes/finetune/banking77`, at commit `085f235` or later.
Why it changed: 04-models.md says to release the two fine-tuned W3 models with the recipe, so that anyone can check the hashes and repeat the run. The release is recorded here because the frozen files are not edited in place.
Files: protocol/amendments.md; protocol/README.md

Date: 6 Dec 2026
Protocol version after this amendment: v0.4.5
What changed: On W3 only, the system's thresholds are no longer selected by fixed-sequence testing. The rule in 07-metrics.md for the system reads as follows on W3. The declared candidates are the 12 quantile pairs of the table in 07-metrics.md in each of the 6 cells of depth and store size, 72 candidates in all. Test every candidate on its own with the one-sided Clopper-Pearson upper bound at significance `0.05 / 72`. The order of the pairs has no effect, and a pair that fails does not stop the testing of any other pair. A candidate is eligible when its bound is at most `α`. A candidate with `n = 0` routes nothing, has a saving of zero, and is eligible. Inside each cell, select the eligible candidate with the greatest simulated cost saving. If no candidate of a cell routes inputs within the bound, select "route nothing" for that cell. Every cell is still reported.
Unchanged: `α = 1%`, the 95% confidence of the family, the 12 quantile pairs, how the quantiles are computed, the depths, the store sizes, the replay of the risk-control split, the rules for B2, B3, and B3b, and every rule for W2.
Why it changed: The fixed sequence could not pass on W3, whatever the models do. The first pair sets `τ_light` at the 0.05 quantile of the distance, so it routes about 5% of the 2,503 risk-control queries, about 125. At the cell significance `0.05 / 6`, a bound of at most 1% needs at least 477 routed queries even with zero errors. At 125 routed queries and zero errors the bound is about 3.8%. The sequence would stop at the first pair, and the system would select "route nothing" in every cell. Bonferroni over all candidates is the method that 07-metrics.md already uses for B2, B3, and B3b.
What it costs: Each candidate is tested at a stricter significance. A candidate now needs at least 724 routed queries to be eligible with zero errors, so a pair that routes about 20% of the risk-control split or less is not expected to be eligible. The amendment does not make any candidate eligible. "Route nothing" remains a possible result.
What was known when this was written: The problem was found by arithmetic on the sample size, and confirmed on synthetic streams only. No W3 familiarity distance, replay, threshold, or false-familiar count had been computed. The test stream had not been read. The risk-control split had been read by the fine-tuning checks only, and the v0.4.3 amendment gives their results, including a disagreement of 5.79% between the light path and the reference over the whole split.
Files: protocol/amendments.md; protocol/README.md

Date: 10 Dec 2026
Protocol version after this amendment: v0.4.6
What changed: Recorded the result of W3 calibration and the frozen W3 configuration. No rule changes. All values come from calibration data only.
Frozen configuration. The file is `recipes/familiarity/w3_frozen.json` in the `quotient` repository. Its sha256 is `83fff291692f65c55280200ca61c970f1a6656f392b2059464371573228de04e`. The code that reads the W3 test stream refuses to run unless this file exists with this hash and both model weight hashes match the v0.4.3 amendment. The calibration outputs are on the `fann-stage-a` Modal Volume under `w3/cache` and `w3/frozen`. The file records their hashes.
Costs. Every cost is a simulated cost, from the median of each part at batch size 1 over 500 fit-split queries on one NVIDIA A10G, with torch 2.6.0 and transformers 4.48.3. The reference model takes 6.49 ms. The light path takes 3.26 ms. The B2 embedding takes 7.78 ms.
From the fit split. The B3 temperature is 1.023. One B3b gate was trained for each depth. The system's 12 quantile pairs were computed in each of the 6 cells.
Selection on the risk-control split of 2,503 queries:

- System: 0 of 72 candidates meet the bound. Every cell selects "route nothing". The candidate with the lowest observed false-familiar rate that routes at least 400 queries is `k = 9`, `N = 1,000`, pair 4: 1 false-familiar query in 405 routed, with an upper bound of 2.35% at significance `0.05 / 72`.
- B2: 0 of 16 candidates meet the bound. Both store sizes select "never reuse".
- B3: 4 routing candidates meet the bound, and each costs more than B0. The best of them, the 0.50 quantile, routes 1,218 queries with no false-familiar query, at a simulated saving of -1.7%. "Never light" has a saving of zero and is selected.
- B3b: 0 of 27 candidates meet the bound. Every depth selects "never light".
- Best baseline: B0.

Slice cutoffs. The familiarity cutoff is 0.95. The hardness cutoff is a reference-model negative log-likelihood of 0.1140.
Consequence. A system that routes nothing saves nothing against B0. W3 therefore cannot meet the 20% cost saving of Gate 1 with this configuration. Gate 1 needs both workloads. This amendment does not change a gate, `α`, or a candidate list.
Choices that the protocol did not fix, made before the selection ran:

- To compute the distance quantiles, the fit-split replay puts every query into the store, because no threshold exists yet to route with.
- B3b training uses the PyTorch default weight decay of AdamW, 0.01.
- The part timings do not include tokenization. The lookup for "all records" was timed on a store of 2,503 records.
- B1 is not charged for its hash lookup.
- The part timings were measured before the selection, because the selection needs the simulated cost.

Why it changed: 07-metrics.md says to compute the quantiles once and then freeze them, and 06-data.md says that no code reads the test stream until the configuration is frozen. This amendment records that configuration. The test stream has not been read.
Files: protocol/amendments.md; protocol/README.md

Date: 10 Dec 2026
Protocol version after this amendment: v0.4.7
What changed: The decision date in 08-gates.md (Kill rule) changes from 12 Dec 2026 to 20 Dec 2026. No other rule changes: the pass rules, the 20% and 1% bars, alpha, the baselines, and the kill rule itself stay as written. First results are now planned for 15 Dec 2026. That date is a plan, not a protocol rule, and is recorded here only so the two dates read together.
Why it changed: The implementation is delayed.
What was known when this was written: W3 calibration was complete, and the v0.4.6 amendment gives its result: the system routes nothing, so W3 cannot meet the 20% cost saving of Gate 1 with that configuration. W2 had not started. No code had read the W3 test stream or the W2 test stream.
Files: protocol/amendments.md; protocol/README.md

Date: 10 Dec 2026
Protocol version after this amendment: v0.4.8
What changed: Recorded the result of the W3 test run. No rule changes.
The run. The frozen configuration of the v0.4.6 amendment was applied to the 3,080 official BANKING77 test queries, with seeds 0, 1, and 2, at the repetition rates 10%, 30%, and natural: 9 streams. The natural near-repeat rate was 45.9%, 45.3%, and 45.3% for the three seeds. The test file has sha256 `d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d`. The code, the configuration, and the raw table of every run are in the `quotient` repository at commit `6b971e3`, in `recipes/familiarity/w3_results`. The table `runs.csv` has sha256 `64a685112627a96281824286cbee3428126ab000f5ed92e966fdda231c2d6bb2`.
Quality against the gold label. The reference model scored 0.9088. The light path scored 0.9045.
Results, the same on all 9 streams unless a range is given:

- System: every cell routed nothing. The cost saving against B0 is 0%. Agreement with B0 is 100%, because every query ran the reference model. There is no false-familiar rate, because no query was routed. A system that ran its gate and then routed nothing would cost 1.1% to 4.8% more than B0.
- B2, B3, B3b: each routed nothing, as selected at calibration. The saving is 0%.
- B1: no query was an exact copy of an earlier query. The saving is 0%.
- B4: the saving is 49.7%. Its disagreement with B0 is 5.5% at the natural rate, 6.4% to 6.5% at 30%, and 7.7% to 7.8% at 10%. This is above `α`, so B4 is outside the quality tolerance and is not the best baseline.

Pass rules on W3:

- Gate 0: not met. The system does not cost less than B1.
- Gate 1: not met. The saving against the best baseline, B0, is 0%, with a bootstrap interval of 0% to 0%. The bar is 20%.
- Gate 2: not met. On the familiar-hard slice, the system matches B3 and B3b in quality and in cost, and beats neither. As 08-gates.md requires, the report calls the contribution "another cascade".

Slices. In 9 cases a slice had fewer than 30 test queries and is marked `small` in the table. All are familiar slices at the 10% or 30% rate.
Cost. Every cost is a simulated cost from the part timings of the v0.4.6 amendment. The E5 serving measurement has not been run for W3. A system that routes nothing runs the reference model on every query, so it has no saving to measure.
What this means. As the Kill rule requires, this failure is published. Gate 1 needs W2 and W3, so stage A cannot meet Gate 1. The result is for this configuration: these two models, these signatures, these 12 threshold pairs, `α = 1%`, and a calibration split of 2,503 queries. It does not show that a familiarity signal cannot work.
Why it changed: 08-gates.md requires a report of every run, and of a failure. The test stream was read once, on 10 Dec 2026, after the v0.4.6 configuration was public and after the analysis code was written and tested on made-up data. No threshold, cutoff, or rule changed after the read.
Files: protocol/amendments.md; protocol/README.md

Date: 13 Dec 2026
Protocol version after this amendment: v0.4.9
What changed: Recorded that the extra experiment X1 of the v0.4.1 amendment was not run. No rule changes.
X1 was never built. No X1 model, hash, or result exists. The X1 rules require that X1 is fixed and recorded before any code reads the W3 test stream. The W3 test stream was read on 10 Dec 2026, so X1 cannot now be run under those rules. The v0.4.1 amendment says to report X1 in every case. This amendment is that report. The v0.4.8 amendment did not mention X1.
No other result changes. X1 was an extra always-light comparison. It did not count toward Gate 1 or Gate 2.
Why it changed: X1 was planned and was not built before the test stream was read.
Files: protocol/amendments.md; protocol/README.md
