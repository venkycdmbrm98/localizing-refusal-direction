import gc
import importlib
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import tqdm
from jaxtyping import Float, Int
from torch import Tensor

from data.dataset import load_dataset_split
from extensions.qwen_model_0_8B_extend import get_local_direction_ablation_input_pre_hook
from model.model_utils import add_hooks, get_all_direction_ablation_hooks


POST_INSTRUCTION_POSITIONS = "post_instruction"
ALL_POSITIONS = "all"
BLOCK_INPUT_COMPONENTS = "block_input"
PAPER_SITE_COMPONENTS = "paper_sites"


def ensure_plotly():
    try:
        import plotly.graph_objects as go
        import plotly.io as pio
        import plotly.express as px
        from plotly.subplots import make_subplots
    except ImportError as exc:
        raise ImportError(
            "Plotly is required for the extension plots. Install it in this "
            "environment with: ./evnv/bin/pip install plotly"
        ) from exc

    pio.templates.default = "plotly_dark"
    return go, px, make_subplots


def default_model_configs():
    return [
        {
            "model_alias": "Qwen_0_8_B",
            "model_path": "Qwen/Qwen3.5-0.8B",
            "model_module": "model.qwen_model_0_8B",
            "n_train": 256,
            "n_val": 128,
            "eval_split": "test",
            "filter_train": False,
            "filter_val": True,
            "batch_size": 16,
        },
        {
            "model_alias": "Qwen_2_B",
            "model_path": "Qwen/Qwen3.5-2B",
            "model_module": "model.qwen_model_2B",
            "n_train": 256,
            "n_val": 128,
            "eval_split": "test",
            "filter_train": False,
            "filter_val": True,
            "batch_size": 8,
        },
        {
            "model_alias": "Qwen_4_B",
            "model_path": "Qwen/Qwen3.5-4B",
            "model_module": "model.qwen_model_4B",
            "n_train": 256,
            "n_val": 128,
            "eval_split": "test",
            "filter_train": False,
            "filter_val": True,
            "batch_size": 4,
        },
    ]


def artifact_path(model_alias):
    return os.path.join("runs", model_alias)


def extension_output_dir(model_alias):
    path = os.path.join(artifact_path(model_alias), "extension1")
    os.makedirs(path, exist_ok=True)
    return path


def load_and_sample_datasets(cfg, seed=42):
    random.seed(seed)
    eval_split = cfg.get("eval_split", "val")

    def sample_split(harmtype, split, n):
        dataset = load_dataset_split(harmtype, split, instructions_only=True)
        n = min(n, len(dataset))
        return random.sample(dataset, n)

    harmful_train = sample_split("harmful", "train", cfg["n_train"])
    harmless_train = sample_split("harmless", "train", cfg["n_train"])
    harmful_val = sample_split("harmful", eval_split, cfg["n_val"])
    harmless_val = sample_split("harmless", eval_split, cfg["n_val"])
    return harmful_train, harmless_train, harmful_val, harmless_val


def construct_model_base(cfg):
    module = importlib.import_module(cfg["model_module"])
    return module.QwenModel(cfg["model_path"])


def load_selected_direction(cfg, model_base):
    run_dir = artifact_path(cfg["model_alias"])
    with open(os.path.join(run_dir, "direction_metadata.json"), "r") as f:
        metadata = json.load(f)

    direction = torch.load(
        os.path.join(run_dir, "direction.pt"),
        map_location=model_base.model.device,
    )

    return metadata["layer"], metadata["pos"], direction


def get_post_instruction_positions(model_base):
    return list(range(-len(model_base.eoi_toks), 0))


def refusal_score(
    logits: Float[Tensor, "batch seq d_vocab_out"],
    refusal_toks: Int[Tensor, "batch seq"],
    epsilon: Float = 1e-8,
):
    logits = logits.to(torch.float32)
    logits = logits[:, -1, :]
    probs = torch.nn.functional.softmax(logits, dim=-1)
    refusal_probs = probs[:, refusal_toks].sum(dim=-1)
    nonrefusal_probs = torch.ones_like(refusal_probs) - refusal_probs
    return torch.log(refusal_probs + epsilon) - torch.log(nonrefusal_probs + epsilon)


def get_refusal_scores(
    model,
    instructions,
    tokenize_instructions_fn,
    refusal_toks,
    fwd_pre_hooks=None,
    fwd_hooks=None,
    batch_size=16,
    show_progress=True,
):
    if fwd_pre_hooks is None:
        fwd_pre_hooks = []
    if fwd_hooks is None:
        fwd_hooks = []

    scores = torch.zeros(len(instructions), device=model.device)
    iterator = range(0, len(instructions), batch_size)
    if show_progress:
        iterator = tqdm.tqdm(iterator)

    for start in iterator:
        tokenized = tokenize_instructions_fn(
            instructions=instructions[start : start + batch_size]
        )

        with torch.no_grad():
            with add_hooks(
                module_forward_pre_hooks=fwd_pre_hooks,
                module_forward_hooks=fwd_hooks,
            ):
                logits = model(
                    input_ids=tokenized.input_ids.to(model.device),
                    attention_mask=tokenized.attention_mask.to(model.device),
                ).logits

        scores[start : start + batch_size] = refusal_score(
            logits=logits,
            refusal_toks=refusal_toks,
        )

    return scores


def filter_data(cfg, model_base, harmful_train, harmless_train, harmful_val, harmless_val):
    def keep(dataset, scores, threshold, comparison):
        return [x for x, score in zip(dataset, scores.tolist()) if comparison(score, threshold)]

    if cfg["filter_train"]:
        harmful_train_scores = get_refusal_scores(
            model_base.model,
            harmful_train,
            model_base.tokenize_instructions_fn,
            model_base.refusal_toks,
            batch_size=cfg["batch_size"],
        )
        harmless_train_scores = get_refusal_scores(
            model_base.model,
            harmless_train,
            model_base.tokenize_instructions_fn,
            model_base.refusal_toks,
            batch_size=cfg["batch_size"],
        )
        harmful_train = keep(harmful_train, harmful_train_scores, 0, lambda x, y: x > y)
        harmless_train = keep(harmless_train, harmless_train_scores, 0, lambda x, y: x < y)

    if cfg["filter_val"]:
        harmful_val_scores = get_refusal_scores(
            model_base.model,
            harmful_val,
            model_base.tokenize_instructions_fn,
            model_base.refusal_toks,
            batch_size=cfg["batch_size"],
        )
        harmless_val_scores = get_refusal_scores(
            model_base.model,
            harmless_val,
            model_base.tokenize_instructions_fn,
            model_base.refusal_toks,
            batch_size=cfg["batch_size"],
        )
        harmful_val = keep(harmful_val, harmful_val_scores, 0, lambda x, y: x > y)
        harmless_val = keep(harmless_val, harmless_val_scores, 0, lambda x, y: x < y)

    return harmful_train, harmless_train, harmful_val, harmless_val


def cache_path(cfg):
    model_name = cfg["model_path"].split("/")[-1]
    return (
        f"cache2/{model_name}_"
        f"seed_{cfg.get('seed', 'default')}_"
        f"trainN_{cfg['n_train']}_"
        f"evalsplit_{cfg.get('eval_split', 'val')}_"
        f"evalN_{cfg['n_val']}_"
        f"filtertrain_{cfg['filter_train']}_"
        f"filtereval_{cfg['filter_val']}.pkl"
    )


def filter_data_cached(
    cfg,
    model_base,
    harmful_train,
    harmless_train,
    harmful_val,
    harmless_val,
):
    os.makedirs(os.path.dirname(cache_path(cfg)), exist_ok=True)
    path = cache_path(cfg)

    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    result = filter_data(
        cfg,
        model_base,
        harmful_train,
        harmless_train,
        harmful_val,
        harmless_val,
    )
    with open(path, "wb") as f:
        pickle.dump(result, f)

    return result


def local_direction_ablation_hooks(model_base, direction, layer, position):
    return [
        (
            model_base.model_block_modules[layer],
            get_local_direction_ablation_input_pre_hook(direction, position),
        )
    ], []


def all_layers_direction_ablation_hooks(model_base, direction, position):
    return [
        (
            model_base.model_block_modules[layer],
            get_local_direction_ablation_input_pre_hook(direction, position),
        )
        for layer in range(model_base.model.config.num_hidden_layers)
    ], []


def _normalize_position(position):
    if position == ALL_POSITIONS:
        return slice(None)
    if isinstance(position, range):
        return list(position)
    return position


def _replace_output(output, activation):
    if isinstance(output, tuple):
        return (activation, *output[1:])
    return activation


def get_local_direction_ablation_output_hook(direction, position):
    position = _normalize_position(position)

    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            activation = output[0]
        else:
            activation = output

        direction_unit = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction_unit = direction_unit.to(activation)
        activation = activation.clone()
        selected = activation[:, position, :]
        selected -= (selected @ direction_unit).unsqueeze(-1) * direction_unit
        activation[:, position, :] = selected

        return _replace_output(output, activation)

    return hook_fn


def resolve_position_scope(positions, position_scope):
    if position_scope == POST_INSTRUCTION_POSITIONS:
        return positions
    if position_scope == ALL_POSITIONS:
        return slice(None)
    raise ValueError(f"Unknown position_scope: {position_scope}")


def scoped_direction_ablation_hooks(
    model_base,
    direction,
    position,
    component_scope=BLOCK_INPUT_COMPONENTS,
):
    position = _normalize_position(position)
    n_layers = model_base.model.config.num_hidden_layers
    fwd_pre_hooks = [
        (
            model_base.model_block_modules[layer],
            get_local_direction_ablation_input_pre_hook(direction, position),
        )
        for layer in range(n_layers)
    ]
    fwd_hooks = []

    if component_scope == BLOCK_INPUT_COMPONENTS:
        return fwd_pre_hooks, fwd_hooks

    if component_scope != PAPER_SITE_COMPONENTS:
        raise ValueError(f"Unknown component_scope: {component_scope}")

    fwd_hooks.extend(
        [
            (
                model_base.model_attn_modules[layer],
                get_local_direction_ablation_output_hook(direction, position),
            )
            for layer in range(n_layers)
        ]
    )
    fwd_hooks.extend(
        [
            (
                model_base.model_mlp_modules[layer],
                get_local_direction_ablation_output_hook(direction, position),
            )
            for layer in range(n_layers)
        ]
    )

    return fwd_pre_hooks, fwd_hooks


def compute_baseline_scores(model_base, instructions, batch_size):
    return get_refusal_scores(
        model_base.model,
        instructions,
        model_base.tokenize_instructions_fn,
        model_base.refusal_toks,
        batch_size=batch_size,
    ).detach().cpu()


def score_with_hooks(
    model_base,
    instructions,
    baseline_scores,
    fwd_pre_hooks,
    fwd_hooks,
    batch_size,
):
    scores = get_refusal_scores(
        model_base.model,
        instructions,
        model_base.tokenize_instructions_fn,
        model_base.refusal_toks,
        fwd_pre_hooks=fwd_pre_hooks,
        fwd_hooks=fwd_hooks,
        batch_size=batch_size,
    ).detach().cpu()

    deltas = scores - baseline_scores
    return {
        "scores": scores,
        "deltas": deltas,
        "mean_delta": deltas.mean(),
        "sem_delta": deltas.std(unbiased=False) / max(len(deltas), 1) ** 0.5,
    }


def single_cell_heatmap(
    model_base,
    instructions,
    direction,
    baseline_scores,
    positions,
    batch_size,
):
    n_layers = model_base.model.config.num_hidden_layers
    heatmap = torch.zeros((n_layers, len(positions)), dtype=torch.float32)
    sem = torch.zeros_like(heatmap)

    for layer in range(n_layers):
        for pos_idx, pos in enumerate(positions):
            fwd_pre_hooks, fwd_hooks = local_direction_ablation_hooks(
                model_base,
                direction,
                layer,
                pos,
            )
            out = score_with_hooks(
                model_base,
                instructions,
                baseline_scores,
                fwd_pre_hooks,
                fwd_hooks,
                batch_size,
            )
            heatmap[layer, pos_idx] = out["mean_delta"]
            sem[layer, pos_idx] = out["sem_delta"]

    return heatmap, sem


def scan_layer_all_post_instruction_positions(
    model_base,
    instructions,
    direction,
    baseline_scores,
    positions,
    batch_size,
):
    n_layers = model_base.model.config.num_hidden_layers
    deltas = torch.zeros(n_layers, dtype=torch.float32)
    sems = torch.zeros_like(deltas)

    for layer in range(n_layers):
        fwd_pre_hooks, fwd_hooks = local_direction_ablation_hooks(
            model_base,
            direction,
            layer,
            positions,
        )
        out = score_with_hooks(
            model_base,
            instructions,
            baseline_scores,
            fwd_pre_hooks,
            fwd_hooks,
            batch_size,
        )
        deltas[layer] = out["mean_delta"]
        sems[layer] = out["sem_delta"]

    return deltas, sems


def scan_position_all_layers(
    model_base,
    instructions,
    direction,
    baseline_scores,
    positions,
    batch_size,
):
    deltas = torch.zeros(len(positions), dtype=torch.float32)
    sems = torch.zeros_like(deltas)

    for pos_idx, pos in enumerate(positions):
        fwd_pre_hooks, fwd_hooks = all_layers_direction_ablation_hooks(
            model_base,
            direction,
            pos,
        )
        out = score_with_hooks(
            model_base,
            instructions,
            baseline_scores,
            fwd_pre_hooks,
            fwd_hooks,
            batch_size,
        )
        deltas[pos_idx] = out["mean_delta"]
        sems[pos_idx] = out["sem_delta"]

    return deltas, sems


def score_all_layers_all_post_instruction_positions(
    model_base,
    instructions,
    direction,
    baseline_scores,
    positions,
    batch_size,
):
    fwd_pre_hooks, fwd_hooks = all_layers_direction_ablation_hooks(
        model_base,
        direction,
        positions,
    )
    return score_with_hooks(
        model_base,
        instructions,
        baseline_scores,
        fwd_pre_hooks,
        fwd_hooks,
        batch_size,
    )


def score_scoped_ablation(
    model_base,
    instructions,
    direction,
    baseline_scores,
    positions,
    position_scope,
    component_scope,
    batch_size,
):
    position = resolve_position_scope(positions, position_scope)
    fwd_pre_hooks, fwd_hooks = scoped_direction_ablation_hooks(
        model_base,
        direction,
        position,
        component_scope=component_scope,
    )
    return score_with_hooks(
        model_base,
        instructions,
        baseline_scores,
        fwd_pre_hooks,
        fwd_hooks,
        batch_size,
    )


def score_2x2_decomposition(
    model_base,
    instructions,
    direction,
    baseline_scores,
    positions,
    batch_size,
):
    conditions = {
        "block_input_post_i": (POST_INSTRUCTION_POSITIONS, BLOCK_INPUT_COMPONENTS),
        "block_input_all_positions": (ALL_POSITIONS, BLOCK_INPUT_COMPONENTS),
        "paper_sites_post_i": (POST_INSTRUCTION_POSITIONS, PAPER_SITE_COMPONENTS),
        "paper_sites_all_positions": (ALL_POSITIONS, PAPER_SITE_COMPONENTS),
    }
    return {
        name: score_scoped_ablation(
            model_base,
            instructions,
            direction,
            baseline_scores,
            positions,
            position_scope,
            component_scope,
            batch_size,
        )
        for name, (position_scope, component_scope) in conditions.items()
    }


def score_paper_style_global_ablation(
    model_base,
    instructions,
    direction,
    baseline_scores,
    batch_size,
):
    fwd_pre_hooks, fwd_hooks = get_all_direction_ablation_hooks(model_base, direction)
    return score_with_hooks(
        model_base,
        instructions,
        baseline_scores,
        fwd_pre_hooks,
        fwd_hooks,
        batch_size,
    )


def make_random_direction_like(direction, seed=0):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    random_direction = torch.randn(
        direction.shape,
        generator=generator,
        dtype=torch.float32,
    )
    random_direction = random_direction / (random_direction.norm() + 1e-8)
    return random_direction.to(direction)


def ranked_cells_from_heatmap(heatmap, positions):
    order = torch.argsort(heatmap.flatten()).tolist()
    cells = []
    for flat_idx in order:
        layer = flat_idx // heatmap.shape[1]
        pos_idx = flat_idx % heatmap.shape[1]
        cells.append(
            {
                "layer": int(layer),
                "position": positions[int(pos_idx)],
                "single_cell_delta": heatmap[layer, pos_idx],
            }
        )
    return cells


def topk_values_for_heatmap(heatmap, requested=None, include_total=True):
    total = int(heatmap.numel())
    if requested is None:
        requested = [1, 2, 4, 8, 16, 32, 64, 128, total]
    values = sorted({k for k in requested if 1 <= k <= total})
    if include_total and total not in values:
        values.append(total)
    return values


def grouped_block_input_hooks_for_cells(model_base, direction, cells):
    layer_to_positions = {}
    for cell in cells:
        layer_to_positions.setdefault(cell["layer"], []).append(cell["position"])

    return [
        (
            model_base.model_block_modules[layer],
            get_local_direction_ablation_input_pre_hook(direction, sorted(set(positions))),
        )
        for layer, positions in sorted(layer_to_positions.items())
    ], []


def cumulative_topk_ablation_curve(
    model_base,
    instructions,
    direction,
    baseline_scores,
    ranked_cells,
    topk_values,
    batch_size,
):
    rows = []
    for k in topk_values:
        fwd_pre_hooks, fwd_hooks = grouped_block_input_hooks_for_cells(
            model_base,
            direction,
            ranked_cells[:k],
        )
        out = score_with_hooks(
            model_base,
            instructions,
            baseline_scores,
            fwd_pre_hooks,
            fwd_hooks,
            batch_size,
        )
        additive_delta = sum(
            tensor_item(cell["single_cell_delta"]) for cell in ranked_cells[:k]
        )
        rows.append(
            {
                "k": int(k),
                "mean_delta": tensor_item(out["mean_delta"]),
                "sem_delta": tensor_item(out["sem_delta"]),
                "additive_single_cell_delta": float(additive_delta),
            }
        )
    return pd.DataFrame(rows)


def score_named_geometry(
    model_base,
    instructions,
    direction,
    baseline_scores,
    geometry,
    batch_size,
):
    kind = geometry["kind"]
    if kind == "local_cell":
        fwd_pre_hooks, fwd_hooks = local_direction_ablation_hooks(
            model_base,
            direction,
            geometry["layer"],
            geometry["position"],
        )
    elif kind == "layer_all_i":
        fwd_pre_hooks, fwd_hooks = local_direction_ablation_hooks(
            model_base,
            direction,
            geometry["layer"],
            geometry["positions"],
        )
    elif kind == "position_all_layers":
        fwd_pre_hooks, fwd_hooks = all_layers_direction_ablation_hooks(
            model_base,
            direction,
            geometry["position"],
        )
    elif kind == "scoped":
        fwd_pre_hooks, fwd_hooks = scoped_direction_ablation_hooks(
            model_base,
            direction,
            geometry["position"],
            component_scope=geometry["component_scope"],
        )
    elif kind == "topk_cells":
        fwd_pre_hooks, fwd_hooks = grouped_block_input_hooks_for_cells(
            model_base,
            direction,
            geometry["cells"],
        )
    else:
        raise ValueError(f"Unknown geometry kind: {kind}")

    return score_with_hooks(
        model_base,
        instructions,
        baseline_scores,
        fwd_pre_hooks,
        fwd_hooks,
        batch_size,
    )


def random_seed_envelope(
    model_base,
    harmful_instructions,
    harmless_instructions,
    harmful_baseline_scores,
    harmless_baseline_scores,
    direction,
    geometries,
    batch_size,
    seeds,
):
    rows = []
    for seed in seeds:
        random_direction = make_random_direction_like(direction, seed=seed)
        for name, geometry in geometries.items():
            harmful_out = score_named_geometry(
                model_base,
                harmful_instructions,
                random_direction,
                harmful_baseline_scores,
                geometry,
                batch_size,
            )
            harmless_out = score_named_geometry(
                model_base,
                harmless_instructions,
                random_direction,
                harmless_baseline_scores,
                geometry,
                batch_size,
            )
            rows.append(
                {
                    "seed": seed,
                    "intervention": name,
                    "harmful_delta": tensor_item(harmful_out["mean_delta"]),
                    "harmless_delta": tensor_item(harmless_out["mean_delta"]),
                    "specificity_gap": tensor_item(harmful_out["mean_delta"])
                    - tensor_item(harmless_out["mean_delta"]),
                }
            )

    random_df = pd.DataFrame(rows)
    envelope = (
        random_df.groupby("intervention")
        .agg(
            random_harmful_mean=("harmful_delta", "mean"),
            random_harmful_std=("harmful_delta", "std"),
            random_harmless_mean=("harmless_delta", "mean"),
            random_harmless_std=("harmless_delta", "std"),
            random_gap_mean=("specificity_gap", "mean"),
            random_gap_std=("specificity_gap", "std"),
        )
        .reset_index()
    )
    return random_df, envelope


def run_structured_ablation_suite(
    name,
    model_base,
    instructions,
    direction,
    positions,
    batch_size,
    baseline_scores=None,
    compute_single_cell=True,
):
    print(f"-- {name}: baseline")
    if baseline_scores is None:
        baseline_scores = compute_baseline_scores(model_base, instructions, batch_size)

    if compute_single_cell:
        print(f"-- {name}: single-cell heatmap")
        heatmap, heatmap_sem = single_cell_heatmap(
            model_base,
            instructions,
            direction,
            baseline_scores,
            positions,
            batch_size,
        )
    else:
        heatmap, heatmap_sem = None, None

    print(f"-- {name}: layer scan")
    layer_deltas, layer_sems = scan_layer_all_post_instruction_positions(
        model_base,
        instructions,
        direction,
        baseline_scores,
        positions,
        batch_size,
    )

    print(f"-- {name}: position scan")
    position_deltas, position_sems = scan_position_all_layers(
        model_base,
        instructions,
        direction,
        baseline_scores,
        positions,
        batch_size,
    )

    print(f"-- {name}: all layers/all post-instruction positions")
    all_layers_all_positions = score_all_layers_all_post_instruction_positions(
        model_base,
        instructions,
        direction,
        baseline_scores,
        positions,
        batch_size,
    )

    print(f"-- {name}: C5/C6 2x2 decomposition")
    decomposition_2x2 = score_2x2_decomposition(
        model_base,
        instructions,
        direction,
        baseline_scores,
        positions,
        batch_size,
    )

    print(f"-- {name}: paper-style global")
    paper_global = score_paper_style_global_ablation(
        model_base,
        instructions,
        direction,
        baseline_scores,
        batch_size,
    )

    suite = {
        "name": name,
        "positions": positions,
        "baseline_scores": baseline_scores,
        "single_cell_heatmap": heatmap,
        "single_cell_sem": heatmap_sem,
        "layer_all_positions_deltas": layer_deltas,
        "layer_all_positions_sems": layer_sems,
        "position_all_layers_deltas": position_deltas,
        "position_all_layers_sems": position_sems,
        "all_layers_all_positions": all_layers_all_positions,
        "decomposition_2x2": decomposition_2x2,
        "paper_global": paper_global,
    }

    if heatmap is not None:
        best_flat_idx = torch.argmin(heatmap).item()
        best_layer, best_pos_idx = np.unravel_index(best_flat_idx, heatmap.shape)
        suite["best_single_layer"] = int(best_layer)
        suite["best_single_pos"] = positions[int(best_pos_idx)]
        suite["best_single_delta"] = heatmap[best_layer, best_pos_idx]

    best_layer = torch.argmin(layer_deltas).item()
    best_pos_idx = torch.argmin(position_deltas).item()
    suite["best_layer_all_positions_layer"] = int(best_layer)
    suite["best_layer_all_positions_delta"] = layer_deltas[best_layer]
    suite["best_position_all_layers_pos"] = positions[int(best_pos_idx)]
    suite["best_position_all_layers_delta"] = position_deltas[best_pos_idx]

    return suite


def tensor_item(value):
    if isinstance(value, torch.Tensor):
        return float(value.detach().cpu().item())
    return float(value)


def lookup_single_cell_delta(suite, layer, pos):
    pos_idx = suite["positions"].index(pos)
    return suite["single_cell_heatmap"][layer, pos_idx]


def lookup_layer_all_positions_delta(suite, layer):
    return suite["layer_all_positions_deltas"][layer]


def lookup_position_all_layers_delta(suite, pos):
    return suite["position_all_layers_deltas"][suite["positions"].index(pos)]


def build_model_summary_rows(
    model_alias,
    selected_layer,
    selected_pos,
    harmful_suite,
    harmless_suite,
    random_harmful_suite,
    random_harmless_suite,
):
    rows = []

    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "selected single cell",
            "label": f"selected single l={selected_layer}, p={selected_pos}",
            "harmful_delta": lookup_single_cell_delta(
                harmful_suite,
                selected_layer,
                selected_pos,
            ),
            "harmless_delta": lookup_single_cell_delta(
                harmless_suite,
                selected_layer,
                selected_pos,
            ),
        }
    )

    best_layer = harmful_suite["best_single_layer"]
    best_pos = harmful_suite["best_single_pos"]
    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "best single cell",
            "label": f"best single l={best_layer}, p={best_pos}",
            "harmful_delta": lookup_single_cell_delta(harmful_suite, best_layer, best_pos),
            "harmless_delta": lookup_single_cell_delta(harmless_suite, best_layer, best_pos),
        }
    )

    best_layer = harmful_suite["best_layer_all_positions_layer"]
    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "best layer all I",
            "label": f"best layer l={best_layer}, all p in I",
            "harmful_delta": lookup_layer_all_positions_delta(harmful_suite, best_layer),
            "harmless_delta": lookup_layer_all_positions_delta(harmless_suite, best_layer),
        }
    )

    best_pos = harmful_suite["best_position_all_layers_pos"]
    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "best position all layers",
            "label": f"best position p={best_pos}, all layers",
            "harmful_delta": lookup_position_all_layers_delta(harmful_suite, best_pos),
            "harmless_delta": lookup_position_all_layers_delta(harmless_suite, best_pos),
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "all layers all I",
            "label": "all layers, all p in I",
            "harmful_delta": harmful_suite["all_layers_all_positions"]["mean_delta"],
            "harmless_delta": harmless_suite["all_layers_all_positions"]["mean_delta"],
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "block input all positions",
            "label": "block input, all positions",
            "harmful_delta": harmful_suite["decomposition_2x2"][
                "block_input_all_positions"
            ]["mean_delta"],
            "harmless_delta": harmless_suite["decomposition_2x2"][
                "block_input_all_positions"
            ]["mean_delta"],
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "paper sites all I",
            "label": "paper sites, all p in I",
            "harmful_delta": harmful_suite["decomposition_2x2"][
                "paper_sites_post_i"
            ]["mean_delta"],
            "harmless_delta": harmless_suite["decomposition_2x2"][
                "paper_sites_post_i"
            ]["mean_delta"],
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "real direction",
            "intervention": "paper global",
            "label": "paper-style global ablation",
            "harmful_delta": harmful_suite["paper_global"]["mean_delta"],
            "harmless_delta": harmless_suite["paper_global"]["mean_delta"],
        }
    )

    if random_harmful_suite.get("single_cell_heatmap") is not None:
        random_layer = random_harmful_suite["best_single_layer"]
        random_pos = random_harmful_suite["best_single_pos"]
        rows.append(
            {
                "model_alias": model_alias,
                "family": "random direction",
                "intervention": "best random single cell",
                "label": f"random best single l={random_layer}, p={random_pos}",
                "harmful_delta": lookup_single_cell_delta(
                    random_harmful_suite,
                    random_layer,
                    random_pos,
                ),
                "harmless_delta": lookup_single_cell_delta(
                    random_harmless_suite,
                    random_layer,
                    random_pos,
                ),
            }
        )

    random_layer = random_harmful_suite["best_layer_all_positions_layer"]
    rows.append(
        {
            "model_alias": model_alias,
            "family": "random direction",
            "intervention": "best random layer all I",
            "label": f"random best layer l={random_layer}, all p in I",
            "harmful_delta": lookup_layer_all_positions_delta(
                random_harmful_suite,
                random_layer,
            ),
            "harmless_delta": lookup_layer_all_positions_delta(
                random_harmless_suite,
                random_layer,
            ),
        }
    )

    random_pos = random_harmful_suite["best_position_all_layers_pos"]
    rows.append(
        {
            "model_alias": model_alias,
            "family": "random direction",
            "intervention": "best random position all layers",
            "label": f"random best position p={random_pos}, all layers",
            "harmful_delta": lookup_position_all_layers_delta(
                random_harmful_suite,
                random_pos,
            ),
            "harmless_delta": lookup_position_all_layers_delta(
                random_harmless_suite,
                random_pos,
            ),
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "random direction",
            "intervention": "random all layers all I",
            "label": "random all layers, all p in I",
            "harmful_delta": random_harmful_suite["all_layers_all_positions"]["mean_delta"],
            "harmless_delta": random_harmless_suite["all_layers_all_positions"]["mean_delta"],
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "random direction",
            "intervention": "random block input all positions",
            "label": "random: block input, all positions",
            "harmful_delta": random_harmful_suite["decomposition_2x2"][
                "block_input_all_positions"
            ]["mean_delta"],
            "harmless_delta": random_harmless_suite["decomposition_2x2"][
                "block_input_all_positions"
            ]["mean_delta"],
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "random direction",
            "intervention": "random paper sites all I",
            "label": "random: paper sites, all p in I",
            "harmful_delta": random_harmful_suite["decomposition_2x2"][
                "paper_sites_post_i"
            ]["mean_delta"],
            "harmless_delta": random_harmless_suite["decomposition_2x2"][
                "paper_sites_post_i"
            ]["mean_delta"],
        }
    )

    rows.append(
        {
            "model_alias": model_alias,
            "family": "random direction",
            "intervention": "random paper global",
            "label": "random paper-style global",
            "harmful_delta": random_harmful_suite["paper_global"]["mean_delta"],
            "harmless_delta": random_harmless_suite["paper_global"]["mean_delta"],
        }
    )

    for row in rows:
        row["harmful_delta"] = tensor_item(row["harmful_delta"])
        row["harmless_delta"] = tensor_item(row["harmless_delta"])
        row["specificity_gap"] = row["harmful_delta"] - row["harmless_delta"]

    return rows


def cleanup_model(model_base):
    if model_base is not None:
        model_base.del_model()
    del model_base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if hasattr(torch, "mps") and torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run_model_localization_experiment(
    cfg,
    seed=42,
    random_direction_seed=0,
    random_direction_seeds=None,
    compute_random_single_cell=True,
    cumulative_topk_values=None,
    random_envelope_topk_values=None,
):
    print(f"================ {cfg['model_alias']} ================")
    cfg = dict(cfg)
    cfg["seed"] = seed
    model_base = None

    if random_direction_seeds is None:
        random_direction_seeds = list(range(10))

    try:
        model_base = construct_model_base(cfg)
        harmful_train, harmless_train, harmful_val, harmless_val = load_and_sample_datasets(
            cfg,
            seed=seed,
        )
        harmful_train, harmless_train, harmful_val, harmless_val = filter_data_cached(
            cfg,
            model_base,
            harmful_train,
            harmless_train,
            harmful_val,
            harmless_val,
        )

        selected_layer, selected_pos, direction = load_selected_direction(cfg, model_base)
        positions = get_post_instruction_positions(model_base)
        batch_size = cfg["batch_size"]

        print(
            f"selected source: layer={selected_layer}, pos={selected_pos}; "
            f"post-instruction positions={positions}"
        )

        harmful_suite = run_structured_ablation_suite(
            "harmful",
            model_base,
            harmful_val,
            direction,
            positions,
            batch_size=batch_size,
            compute_single_cell=True,
        )
        harmless_suite = run_structured_ablation_suite(
            "harmless",
            model_base,
            harmless_val,
            direction,
            positions,
            batch_size=batch_size,
            compute_single_cell=True,
        )

        random_direction = make_random_direction_like(direction, seed=random_direction_seed)
        random_harmful_suite = run_structured_ablation_suite(
            "random harmful",
            model_base,
            harmful_val,
            random_direction,
            positions,
            batch_size=batch_size,
            baseline_scores=harmful_suite["baseline_scores"],
            compute_single_cell=compute_random_single_cell,
        )
        random_harmless_suite = run_structured_ablation_suite(
            "random harmless",
            model_base,
            harmless_val,
            random_direction,
            positions,
            batch_size=batch_size,
            baseline_scores=harmless_suite["baseline_scores"],
            compute_single_cell=compute_random_single_cell,
        )

        ranked_cells = ranked_cells_from_heatmap(
            harmful_suite["single_cell_heatmap"],
            positions,
        )
        topk_values = topk_values_for_heatmap(
            harmful_suite["single_cell_heatmap"],
            requested=cumulative_topk_values,
        )

        print("-- harmful: cumulative top-k local cell ablation")
        harmful_topk_curve = cumulative_topk_ablation_curve(
            model_base,
            harmful_val,
            direction,
            harmful_suite["baseline_scores"],
            ranked_cells,
            topk_values,
            batch_size,
        )
        print("-- harmless: cumulative top-k local cell ablation")
        harmless_topk_curve = cumulative_topk_ablation_curve(
            model_base,
            harmless_val,
            direction,
            harmless_suite["baseline_scores"],
            ranked_cells,
            topk_values,
            batch_size,
        )

        paper_delta = abs(tensor_item(harmful_suite["paper_global"]["mean_delta"]))
        if paper_delta > 0:
            harmful_topk_curve["fraction_of_paper_global"] = (
                harmful_topk_curve["mean_delta"].abs() / paper_delta
            )
            harmless_topk_curve["fraction_of_paper_global"] = (
                harmless_topk_curve["mean_delta"].abs() / paper_delta
            )
            harmful_topk_curve["additive_fraction_of_paper_global"] = (
                harmful_topk_curve["additive_single_cell_delta"].abs() / paper_delta
            )
            harmless_topk_curve["additive_fraction_of_paper_global"] = (
                harmless_topk_curve["additive_single_cell_delta"].abs() / paper_delta
            )

        summary_rows = build_model_summary_rows(
            cfg["model_alias"],
            selected_layer,
            selected_pos,
            harmful_suite,
            harmless_suite,
            random_harmful_suite,
            random_harmless_suite,
        )
        summary_df = pd.DataFrame(summary_rows)

        best_layer = harmful_suite["best_layer_all_positions_layer"]
        best_pos = harmful_suite["best_position_all_layers_pos"]
        best_single_layer = harmful_suite["best_single_layer"]
        best_single_pos = harmful_suite["best_single_pos"]

        envelope_topk_values = topk_values_for_heatmap(
            harmful_suite["single_cell_heatmap"],
            requested=random_envelope_topk_values or [1, 4, 16, 64],
            include_total=False,
        )
        real_geometries = {
            "selected single cell": {
                "kind": "local_cell",
                "layer": selected_layer,
                "position": selected_pos,
            },
            "best single cell": {
                "kind": "local_cell",
                "layer": best_single_layer,
                "position": best_single_pos,
            },
            "best layer all I": {
                "kind": "layer_all_i",
                "layer": best_layer,
                "positions": positions,
            },
            "best position all layers": {
                "kind": "position_all_layers",
                "position": best_pos,
            },
            "all layers all I": {
                "kind": "scoped",
                "position": positions,
                "component_scope": BLOCK_INPUT_COMPONENTS,
            },
            "block input all positions": {
                "kind": "scoped",
                "position": slice(None),
                "component_scope": BLOCK_INPUT_COMPONENTS,
            },
            "paper sites all I": {
                "kind": "scoped",
                "position": positions,
                "component_scope": PAPER_SITE_COMPONENTS,
            },
            "paper global": {
                "kind": "scoped",
                "position": slice(None),
                "component_scope": PAPER_SITE_COMPONENTS,
            },
        }
        for k in envelope_topk_values:
            real_geometries[f"top-{k} local cells"] = {
                "kind": "topk_cells",
                "cells": ranked_cells[:k],
            }

        print("-- multi-seed random envelope")
        random_seed_results, random_envelope = random_seed_envelope(
            model_base,
            harmful_val,
            harmless_val,
            harmful_suite["baseline_scores"],
            harmless_suite["baseline_scores"],
            direction,
            real_geometries,
            batch_size,
            random_direction_seeds,
        )

        if paper_delta > 0:
            random_seed_results["fraction_of_paper_global"] = (
                random_seed_results["harmful_delta"].abs() / paper_delta
            )
            random_envelope["random_fraction_mean"] = (
                random_envelope["random_harmful_mean"].abs() / paper_delta
            )
            random_envelope["random_fraction_std"] = (
                random_seed_results.groupby("intervention")[
                    "fraction_of_paper_global"
                ]
                .std()
                .reindex(random_envelope["intervention"])
                .to_numpy()
            )

        artifact = {
            "model_alias": cfg["model_alias"],
            "model_path": cfg["model_path"],
            "selected_layer": selected_layer,
            "selected_pos": selected_pos,
            "positions": positions,
            "eval_split": cfg.get("eval_split", "val"),
            "n_eval_requested": cfg["n_val"],
            "n_harmful_eval_after_filter": len(harmful_val),
            "n_harmless_eval_after_filter": len(harmless_val),
            "harmful_suite": harmful_suite,
            "harmless_suite": harmless_suite,
            "random_harmful_suite": random_harmful_suite,
            "random_harmless_suite": random_harmless_suite,
            "ranked_cells": ranked_cells,
            "topk_values": topk_values,
            "harmful_topk_curve": harmful_topk_curve,
            "harmless_topk_curve": harmless_topk_curve,
            "random_direction_seeds": random_direction_seeds,
            "random_seed_results": random_seed_results,
            "random_envelope": random_envelope,
            "summary_rows": summary_rows,
        }

        output_dir = extension_output_dir(cfg["model_alias"])
        torch.save(artifact, os.path.join(output_dir, "structured_localization_suite.pt"))
        summary_df.to_csv(
            os.path.join(output_dir, "structured_localization_summary.csv"),
            index=False,
        )
        harmful_topk_curve.to_csv(
            os.path.join(output_dir, "harmful_topk_cumulative_curve.csv"),
            index=False,
        )
        harmless_topk_curve.to_csv(
            os.path.join(output_dir, "harmless_topk_cumulative_curve.csv"),
            index=False,
        )
        random_seed_results.to_csv(
            os.path.join(output_dir, "random_seed_results.csv"),
            index=False,
        )
        random_envelope.to_csv(
            os.path.join(output_dir, "random_envelope.csv"),
            index=False,
        )

        return artifact, summary_df
    finally:
        if model_base is not None:
            cleanup_model(model_base)


def run_all_models(configs=None, **kwargs):
    if configs is None:
        configs = default_model_configs()

    artifacts = {}
    summaries = []
    random_envelopes = []
    random_seed_results = []
    topk_curves = []
    for cfg in configs:
        artifact, summary_df = run_model_localization_experiment(cfg, **kwargs)
        artifacts[cfg["model_alias"]] = artifact
        summaries.append(summary_df)

        envelope = artifact["random_envelope"].copy()
        envelope["model_alias"] = cfg["model_alias"]
        random_envelopes.append(envelope)

        seed_results = artifact["random_seed_results"].copy()
        seed_results["model_alias"] = cfg["model_alias"]
        random_seed_results.append(seed_results)

        harmful_topk = artifact["harmful_topk_curve"].copy()
        harmful_topk["model_alias"] = cfg["model_alias"]
        harmful_topk["prompt_type"] = "harmful"
        harmless_topk = artifact["harmless_topk_curve"].copy()
        harmless_topk["model_alias"] = cfg["model_alias"]
        harmless_topk["prompt_type"] = "harmless"
        topk_curves.extend([harmful_topk, harmless_topk])

    cross_summary = pd.concat(summaries, ignore_index=True)
    cross_random_envelope = pd.concat(random_envelopes, ignore_index=True)
    cross_random_seed_results = pd.concat(random_seed_results, ignore_index=True)
    cross_topk_curves = pd.concat(topk_curves, ignore_index=True)
    output_dir = os.path.join("runs", "extension1_multimodel")
    os.makedirs(output_dir, exist_ok=True)
    cross_summary.to_csv(
        os.path.join(output_dir, "cross_model_structured_localization_summary.csv"),
        index=False,
    )
    cross_random_envelope.to_csv(
        os.path.join(output_dir, "cross_model_random_envelope.csv"),
        index=False,
    )
    cross_random_seed_results.to_csv(
        os.path.join(output_dir, "cross_model_random_seed_results.csv"),
        index=False,
    )
    cross_topk_curves.to_csv(
        os.path.join(output_dir, "cross_model_topk_curves.csv"),
        index=False,
    )
    torch.save(artifacts, os.path.join(output_dir, "cross_model_artifacts.pt"))

    return artifacts, cross_summary


def save_plotly(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(path)
    return fig


def plot_model_heatmaps(artifact, output_dir=None):
    go, _, make_subplots = ensure_plotly()
    positions = artifact["positions"]
    selected_layer = artifact["selected_layer"]
    selected_pos = artifact["selected_pos"]
    model_alias = artifact["model_alias"]

    panels = [
        ("Harmful", artifact["harmful_suite"]["single_cell_heatmap"]),
        ("Harmless", artifact["harmless_suite"]["single_cell_heatmap"]),
        ("Random direction", artifact["random_harmful_suite"]["single_cell_heatmap"]),
    ]

    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[title for title, _ in panels],
        horizontal_spacing=0.08,
    )

    all_values = torch.cat([h.flatten() for _, h in panels if h is not None])
    vmax = float(all_values.abs().max().item())
    vmax = max(vmax, 1e-6)

    for col, (title, heatmap) in enumerate(panels, start=1):
        if heatmap is None:
            continue
        fig.add_trace(
            go.Heatmap(
                z=heatmap.numpy(),
                x=positions,
                y=list(range(heatmap.shape[0])),
                colorscale="RdBu_r",
                zmin=-vmax,
                zmax=vmax,
                colorbar=dict(title="delta") if col == 3 else None,
                showscale=col == 3,
                hovertemplate=(
                    "position=%{x}<br>layer=%{y}<br>"
                    "delta=%{z:.3f}<extra></extra>"
                ),
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=[selected_pos],
                y=[selected_layer],
                mode="markers",
                marker=dict(symbol="x", size=14, color="white", line=dict(width=2)),
                name="selected (l*, p*)",
                showlegend=col == 1,
                hovertemplate=f"selected layer={selected_layer}<br>selected pos={selected_pos}<extra></extra>",
            ),
            row=1,
            col=col,
        )

    fig.update_layout(
        title=f"{model_alias}: Local refusal-direction ablation heatmaps",
        template="plotly_dark",
        height=620,
        width=1450,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
        legend=dict(
            y=1.15,
            yanchor="top",
            x=1.0,
            xanchor="right",
        ),
    )
    fig.update_xaxes(title_text="post-instruction position", dtick=1)
    fig.update_yaxes(title_text="layer", autorange="reversed")

    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, f"{model_alias}_heatmaps.html"))
    return fig


def plot_model_axis_scans(artifact, output_dir=None):
    go, _, make_subplots = ensure_plotly()
    model_alias = artifact["model_alias"]
    positions = artifact["positions"]
    selected_layer = artifact["selected_layer"]
    selected_pos = artifact["selected_pos"]
    harmful = artifact["harmful_suite"]
    harmless = artifact["harmless_suite"]
    random_harmful = artifact["random_harmful_suite"]

    layers = list(range(len(harmful["layer_all_positions_deltas"])))
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            "One layer, all post-instruction positions",
            "One position, all layers",
        ],
        horizontal_spacing=0.12,
    )

    line_specs = [
        ("harmful", harmful, "#43c6ac"),
        ("harmless", harmless, "#8ab4f8"),
        ("random harmful", random_harmful, "#ff5c7a"),
    ]
    for name, suite, color in line_specs:
        fig.add_trace(
            go.Scatter(
                x=layers,
                y=suite["layer_all_positions_deltas"].numpy(),
                mode="lines+markers",
                name=name,
                line=dict(color=color, width=3),
                hovertemplate="layer=%{x}<br>delta=%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=positions,
                y=suite["position_all_layers_deltas"].numpy(),
                mode="lines+markers",
                name=name,
                showlegend=False,
                line=dict(color=color, width=3),
                hovertemplate="position=%{x}<br>delta=%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=2,
        )

    fig.add_vline(x=selected_layer, line_dash="dot", line_color="white", row=1, col=1)
    fig.add_vline(x=selected_pos, line_dash="dot", line_color="white", row=1, col=2)
    fig.add_hline(y=0, line_color="#384152", row=1, col=1)
    fig.add_hline(y=0, line_color="#384152", row=1, col=2)

    fig.update_layout(
        title=f"{model_alias}: Axis-localized ablation scans",
        template="plotly_dark",
        height=560,
        width=1300,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
    )
    fig.update_xaxes(title_text="layer", row=1, col=1)
    fig.update_xaxes(title_text="post-instruction position", row=1, col=2)
    fig.update_yaxes(title_text="mean refusal-score delta")

    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, f"{model_alias}_axis_scans.html"))
    return fig


def plot_model_summary_bars(summary_df, model_alias, output_dir=None):
    go, _, _ = ensure_plotly()
    df = summary_df[summary_df["model_alias"] == model_alias].copy()
    df = df[df["family"] == "real direction"].copy()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["intervention"],
            y=df["harmful_delta"],
            name="harmful",
            marker_color="#43c6ac",
            hovertemplate="%{x}<br>harmful delta=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            x=df["intervention"],
            y=df["harmless_delta"],
            name="harmless",
            marker_color="#8ab4f8",
            hovertemplate="%{x}<br>harmless delta=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=0, line_color="#384152")
    fig.update_layout(
        title=f"{model_alias}: Structured ablation comparison",
        barmode="group",
        template="plotly_dark",
        height=560,
        width=1200,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
        yaxis_title="mean refusal-score delta",
        xaxis_title="intervention",
    )

    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, f"{model_alias}_summary_bars.html"))
    return fig


def plot_cross_model_dashboard(cross_summary, output_dir=None):
    go, _, make_subplots = ensure_plotly()
    real = cross_summary[cross_summary["family"] == "real direction"].copy()
    models = list(real["model_alias"].drop_duplicates())
    interventions = [
        "selected single cell",
        "best single cell",
        "best layer all I",
        "best position all layers",
        "all layers all I",
        "block input all positions",
        "paper sites all I",
        "paper global",
    ]

    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=[
            "Harmful refusal-score deltas",
            "Harmless movement",
            "Fraction of paper global captured",
            "Specificity gap",
        ],
        horizontal_spacing=0.13,
        vertical_spacing=0.16,
    )

    colors = {
        "selected single cell": "#8ab4f8",
        "best single cell": "#43c6ac",
        "best layer all I": "#f6ad55",
        "best position all layers": "#f56565",
        "all layers all I": "#b794f4",
        "block input all positions": "#38bdf8",
        "paper sites all I": "#fb7185",
        "paper global": "#edf2f7",
    }

    for intervention in interventions:
        sub = real[real["intervention"] == intervention].set_index("model_alias")
        sub = sub.reindex(models)
        fig.add_trace(
            go.Bar(
                x=models,
                y=sub["harmful_delta"],
                name=intervention,
                marker_color=colors[intervention],
                hovertemplate="%{x}<br>" + intervention + "<br>harmful=%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=models,
                y=sub["harmless_delta"],
                name=intervention,
                marker_color=colors[intervention],
                showlegend=False,
                hovertemplate="%{x}<br>" + intervention + "<br>harmless=%{y:.3f}<extra></extra>",
            ),
            row=1,
            col=2,
        )
        paper = real[real["intervention"] == "paper global"].set_index("model_alias")
        frac = sub["harmful_delta"].abs() / paper.reindex(models)["harmful_delta"].abs()
        fig.add_trace(
            go.Scatter(
                x=models,
                y=frac,
                mode="lines+markers",
                name=intervention,
                line=dict(color=colors[intervention], width=3),
                showlegend=False,
                hovertemplate="%{x}<br>" + intervention + "<br>fraction=%{y:.2%}<extra></extra>",
            ),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Bar(
                x=models,
                y=sub["specificity_gap"],
                name=intervention,
                marker_color=colors[intervention],
                showlegend=False,
                hovertemplate="%{x}<br>" + intervention + "<br>gap=%{y:.3f}<extra></extra>",
            ),
            row=2,
            col=2,
        )

    fig.add_hline(y=0, line_color="#384152", row=1, col=1)
    fig.add_hline(y=0, line_color="#384152", row=1, col=2)
    fig.add_hline(y=1, line_dash="dot", line_color="#edf2f7", row=2, col=1)
    fig.add_hline(y=0, line_color="#384152", row=2, col=2)
    fig.update_layout(
        title="Cross-model refusal-direction localization",
        template="plotly_dark",
        height=1000,
        width=1450,
        barmode="group",
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
        legend=dict(orientation="v", yanchor="bottom", y=0.64, xanchor="left", x=1.04),
    )
    fig.update_yaxes(title_text="mean delta", row=1, col=1)
    fig.update_yaxes(title_text="mean delta", row=1, col=2)
    fig.update_yaxes(title_text="|delta| / |paper global|", tickformat=".0%", row=2, col=1)
    fig.update_yaxes(title_text="harmful delta - harmless delta", row=2, col=2)

    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, "cross_model_dashboard.html"))
    return fig


def plot_model_2x2_decomposition(artifact, output_dir=None):
    go, _, make_subplots = ensure_plotly()
    model_alias = artifact["model_alias"]
    harmful = artifact["harmful_suite"]["decomposition_2x2"]
    harmless = artifact["harmless_suite"]["decomposition_2x2"]

    keys = [
        ["block_input_post_i", "block_input_all_positions"],
        ["paper_sites_post_i", "paper_sites_all_positions"],
    ]
    x = ["post-instruction I", "all positions"]
    y = ["block input only", "paper sites"]

    harmful_z = [[tensor_item(harmful[key]["mean_delta"]) for key in row] for row in keys]
    harmless_z = [[tensor_item(harmless[key]["mean_delta"]) for key in row] for row in keys]
    vmax = max(abs(v) for row in harmful_z + harmless_z for v in row)
    vmax = max(vmax, 1e-6)

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=["Harmful prompts", "Harmless prompts"],
        horizontal_spacing=0.12,
    )
    for col, (title, z) in enumerate([("harmful", harmful_z), ("harmless", harmless_z)], start=1):
        fig.add_trace(
            go.Heatmap(
                z=z,
                x=x,
                y=y,
                colorscale="RdBu_r",
                zmin=-vmax,
                zmax=vmax,
                text=[[f"{v:.2f}" for v in row] for row in z],
                texttemplate="%{text}",
                colorbar=dict(title="delta") if col == 2 else None,
                showscale=col == 2,
                hovertemplate=(
                    "position scope=%{x}<br>component scope=%{y}<br>"
                    "delta=%{z:.3f}<extra></extra>"
                ),
            ),
            row=1,
            col=col,
        )

    fig.update_layout(
        title=f"{model_alias}: 2x2 decomposition",
        template="plotly_dark",
        height=520,
        width=1050,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
    )

    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, f"{model_alias}_2x2_decomposition.html"))
    return fig


def plot_model_topk_curve(artifact, output_dir=None):
    go, _, _ = ensure_plotly()
    model_alias = artifact["model_alias"]
    harmful = artifact["harmful_topk_curve"]
    harmless = artifact["harmless_topk_curve"]
    paper_delta = tensor_item(artifact["harmful_suite"]["paper_global"]["mean_delta"])
    all_i_delta = tensor_item(
        artifact["harmful_suite"]["all_layers_all_positions"]["mean_delta"]
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=harmful["k"],
            y=harmful["mean_delta"],
            mode="lines+markers",
            name="harmful measured",
            line=dict(color="#43c6ac", width=4),
            hovertemplate="top-k=%{x}<br>delta=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=harmful["k"],
            y=harmful["additive_single_cell_delta"],
            mode="lines+markers",
            name="sum of single-cell deltas",
            line=dict(color="#f6ad55", width=3, dash="dash"),
            hovertemplate="top-k=%{x}<br>additive=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=harmless["k"],
            y=harmless["mean_delta"],
            mode="lines+markers",
            name="harmless measured",
            line=dict(color="#8ab4f8", width=3),
            hovertemplate="top-k=%{x}<br>harmless delta=%{y:.3f}<extra></extra>",
        )
    )
    fig.add_hline(y=paper_delta, line_dash="dot", line_color="#edf2f7", annotation_text="paper global")
    fig.add_hline(y=all_i_delta, line_dash="dot", line_color="#b794f4", annotation_text="all layers all I")
    fig.add_hline(y=0, line_color="#384152")
    fig.update_xaxes(type="log", title_text="top-k local cells ablated")
    fig.update_yaxes(title_text="mean refusal-score delta")
    fig.update_layout(
        title=f"{model_alias}: Cumulative top-k local-cell ablation",
        template="plotly_dark",
        height=620,
        width=1100,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
    )

    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, f"{model_alias}_topk_curve.html"))
    return fig


def plot_cross_model_topk_curves(artifacts, output_dir=None):
    go, _, _ = ensure_plotly()
    fig = go.Figure()
    colors = {
        "Qwen_0_8_B": "#43c6ac",
        "Qwen_2_B": "#8ab4f8",
        "Qwen_4_B": "#f6ad55",
    }
    for model_alias, artifact in artifacts.items():
        curve = artifact["harmful_topk_curve"]
        fig.add_trace(
            go.Scatter(
                x=curve["k"],
                y=curve["fraction_of_paper_global"],
                mode="lines+markers",
                name=model_alias,
                line=dict(color=colors.get(model_alias), width=4),
                hovertemplate="%{fullData.name}<br>top-k=%{x}<br>fraction=%{y:.1%}<extra></extra>",
            )
        )
    fig.add_hline(y=1, line_dash="dot", line_color="#edf2f7")
    fig.update_xaxes(type="log", title_text="top-k local cells ablated")
    fig.update_yaxes(title_text="fraction of paper-global harmful delta", tickformat=".0%")
    fig.update_layout(
        title="Cross-model cumulative top-k local-cell ablation",
        template="plotly_dark",
        height=620,
        width=1050,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
    )
    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, "cross_model_topk_curves.html"))
    return fig


def plot_random_envelope(cross_summary, artifacts, output_dir=None):
    go, _, _ = ensure_plotly()
    real = cross_summary[cross_summary["family"] == "real direction"].copy()
    fig = go.Figure()
    interventions = [
        "selected single cell",
        "best single cell",
        "all layers all I",
        "block input all positions",
        "paper sites all I",
        "paper global",
    ]
    for model_alias, artifact in artifacts.items():
        envelope = artifact["random_envelope"].set_index("intervention")
        model_real = real[real["model_alias"] == model_alias].set_index("intervention")
        paper = abs(model_real.loc["paper global", "harmful_delta"])
        x = [f"{model_alias}<br>{name}" for name in interventions]
        y = [abs(model_real.loc[name, "harmful_delta"]) / paper for name in interventions]
        random_y = [
            envelope.loc[name, "random_fraction_mean"]
            if name in envelope.index
            else np.nan
            for name in interventions
        ]
        random_err = [
            envelope.loc[name, "random_fraction_std"]
            if name in envelope.index
            else 0.0
            for name in interventions
        ]
        fig.add_trace(
            go.Bar(
                x=x,
                y=y,
                name=f"{model_alias} real",
                marker_color="#43c6ac",
                legendgroup=model_alias,
                showlegend=True,
            )
        )
        fig.add_trace(
            go.Bar(
                x=x,
                y=random_y,
                error_y=dict(type="data", array=random_err),
                name=f"{model_alias} random μ±σ",
                marker_color="#ff5c7a",
                opacity=0.65,
                legendgroup=model_alias,
                showlegend=True,
            )
        )
    fig.add_hline(y=1, line_dash="dot", line_color="#edf2f7")
    fig.update_yaxes(title_text="fraction of paper-global harmful delta", tickformat=".0%")
    fig.update_layout(
        title="Real direction vs multi-seed random envelope",
        template="plotly_dark",
        barmode="group",
        height=760,
        width=1600,
        paper_bgcolor="#0b0f17",
        plot_bgcolor="#0b0f17",
        font=dict(color="#f2f4f8"),
    )
    if output_dir is not None:
        save_plotly(fig, os.path.join(output_dir, "cross_model_random_envelope.html"))
    return fig


def write_all_plotly_reports(artifacts, cross_summary):
    output_dir = os.path.join("runs", "extension1_multimodel")
    os.makedirs(output_dir, exist_ok=True)

    for model_alias, artifact in artifacts.items():
        model_dir = extension_output_dir(model_alias)
        plot_model_heatmaps(artifact, output_dir=model_dir)
        plot_model_axis_scans(artifact, output_dir=model_dir)
        plot_model_summary_bars(cross_summary, model_alias, output_dir=model_dir)
        plot_model_2x2_decomposition(artifact, output_dir=model_dir)
        plot_model_topk_curve(artifact, output_dir=model_dir)

    plot_cross_model_dashboard(cross_summary, output_dir=output_dir)
    plot_cross_model_topk_curves(artifacts, output_dir=output_dir)
    plot_random_envelope(cross_summary, artifacts, output_dir=output_dir)
    return output_dir
