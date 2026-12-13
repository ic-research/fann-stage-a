# Stage A code

The code, frozen configuration, and results of FANN stage A. The rules are in [../protocol](../protocol/README.md).

Copied from I/C Research's working repository at commit `4d5eae7`. Commit hashes in the amendments refer to that repository. The files of the familiarity package, the recipes, and the tests are unchanged. The two `__init__.py` files above them and `pyproject.toml` were written for this copy.

## Layout

| Path | What it holds |
|------|---------------|
| `quotient/familiarity` | The gate, the replay, the risk bound, and the analysis |
| `quotient/finetune/banking77.py` | The W3 fine-tuning |
| `recipes/finetune/banking77` | The script that fine-tunes on Modal |
| `recipes/familiarity` | One script for each step |
| `recipes/familiarity/w3_frozen.json` | The W3 frozen configuration |
| `recipes/familiarity/w3_results` | The raw table of every W3 test run |
| `recipes/familiarity/w2_check_results.json` | Every setting of the W2 quick check |
| `tests` | Tests on made-up data |

## Run the tests

```bash
uv run --extra dev pytest
```

## Run a step

Run the scripts from this folder. Each script names its command at the top. The GPU steps run on [Modal](https://modal.com) and keep their files on a Volume named `fann-stage-a`, which you create in your own account. The datasets and reference models are downloaded from their publishers and are not copied here. Their licences are listed in the protocol.

The W2 scripts are a quick check, not the protocol's W2 test.

## Licence

Apache-2.0. See [LICENSE](LICENSE).
