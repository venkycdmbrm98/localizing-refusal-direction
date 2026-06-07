# Localizing Refusal Directions

Code for reproducing refusal-direction experiments and extending them with localized layer, position, and component ablations on Qwen3.5 models.

Content warning: the datasets and evaluation artifacts include harmful or offensive prompts used for safety research.

## Layout

- `pipeline/`: original refusal-direction reproduction code.
- `model/`: Qwen3.5 wrappers, direction selection, loss evaluation, and jailbreak evaluation helpers.
- `extensions/`: localized intervention hooks and localization experiments.
- `data/` and `dataset/`: processed prompt splits used by the experiments.
- `runs/`: selected Qwen directions plus compact CSV/PNG summaries.

## Setup

```bash
source setup.sh
```

For extension plots, install Plotly if it is not already present:

```bash
pip install plotly
```

## Entry Points

```python
from extensions.extension1.localization_experiments import (
    default_model_configs,
    run_all_models,
    write_all_plotly_reports,
)

artifacts, summary = run_all_models(default_model_configs())
write_all_plotly_reports(artifacts, summary)
```

The code builds on "Refusal in Language Models Is Mediated by a Single Direction" by Arditi et al. See `LICENSE` for the inherited license.
