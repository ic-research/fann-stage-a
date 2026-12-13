# BANKING77 fine-tuning (FANN stage A, W3)

Fine-tunes BERT-base and DistilBERT once, then runs the two checks that protocol v0.4.2 requires before calibration. The rules are in the frozen protocol, [ic-research/fann-stage-a](https://github.com/ic-research/fann-stage-a): `protocol/04-models.md` and `protocol/06-data.md`.

The published BANKING77 checkpoints saw the planned calibration data, so W3 trains its own models on a separate split.

| Split | Queries | Used here |
|---|---|---|
| Model training | 5,000 | Fine-tuning |
| Fit | 2,500 | Not used here |
| Risk control | 2,503 | The two checks |
| Test | 3,080 | Never. This code cannot reach it. |

The recipe is fixed: AdamW, learning rate 5e-5, weight decay 0.01, linear decay to 0 with no warm-up, batch size 32, 10 epochs, maximum length 64, seed 20261030. There is no early stopping and no checkpoint selection. Amendment v0.4.2 changed the rate and epochs from 2e-5 and 4 after the first run failed the quality bar.

## Run

Smoke run, 64 queries and one epoch. It writes to `w3/smoke`, and its numbers mean nothing:

```bash
uv run --with modal modal run recipes/finetune/banking77/finetune_modal.py --smoke
```

Final run. It writes to `w3/final` on the `fann-stage-a` Volume, and it stops if a final run is already there, because the protocol allows one run:

```bash
uv run --with modal modal run recipes/finetune/banking77/finetune_modal.py
```

## Output

Each model gets a `manifest.json` with the weight hash, the recipe, the split hash, the epoch losses, and the package versions. `check.json` holds the two checks:

- **Quality bar:** reference accuracy against gold on the risk-control split must be at least 0.85.
- **Light path:** the one-sided upper bound on light-vs-reference disagreement must be above 1%. At or below 1%, the light path is too strong and the gate has nothing to decide.

Write the hashes and both results into `protocol/amendments.md` in `fann-stage-a` as a dated amendment before anything reads the test stream.
