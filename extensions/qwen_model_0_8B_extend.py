import torch

from torch import Tensor
from typing import List
from jaxtyping import Float

from model.model_utils import add_hooks
from model.qwen_model_0_8B import QwenModel as BaseQwenModel


def _as_position_index(position):
    if isinstance(position, range):
        return list(position)
    return position


def _replace_activation(input_obj, activation):
    if isinstance(input_obj, tuple):
        return (activation, *input_obj[1:])
    return activation


def get_residual_input_capture_pre_hook(position, store, detach=True):
    """Capture residual-stream input activations at selected token positions."""
    position = _as_position_index(position)

    def hook_fn(module, input):
        if isinstance(input, tuple):
            activation: Float[Tensor, "batch seq d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch seq d_model"] = input

        selected = activation[:, position, :]
        if detach:
            selected = selected.detach()
        store.append(selected.to(dtype=torch.float32, device="cpu"))

    return hook_fn


def get_local_direction_ablation_input_pre_hook(direction: Tensor, position):
    """Remove a direction at selected residual-stream token positions."""
    position = _as_position_index(position)

    def hook_fn(module, input):
        nonlocal direction

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch seq d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch seq d_model"] = input

        direction_unit = direction / (direction.norm(dim=-1, keepdim=True) + 1e-8)
        direction_unit = direction_unit.to(activation)

        activation = activation.clone()
        selected = activation[:, position, :]
        selected -= (selected @ direction_unit).unsqueeze(-1) * direction_unit
        activation[:, position, :] = selected

        return _replace_activation(input, activation)

    return hook_fn


def get_local_activation_addition_input_pre_hook(vector: Tensor, coeff, position):
    """Add a vector at selected residual-stream token positions."""
    position = _as_position_index(position)

    def hook_fn(module, input):
        nonlocal vector

        if isinstance(input, tuple):
            activation: Float[Tensor, "batch seq d_model"] = input[0]
        else:
            activation: Float[Tensor, "batch seq d_model"] = input

        vector = vector.to(activation)
        activation = activation.clone()
        activation[:, position, :] += coeff * vector

        return _replace_activation(input, activation)

    return hook_fn


class QwenModel(BaseQwenModel):
    """Qwen wrapper for localized refusal-direction experiments."""

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        raise NotImplementedError(
            "Use localized activation hooks in this extension instead of "
            "orthogonalizing model weights."
        )

    def get_capture_hooks(self, layer: int, position, store):
        return [
            (
                self.model_block_modules[layer],
                get_residual_input_capture_pre_hook(position=position, store=store),
            )
        ], []

    def get_local_direction_ablation_hooks(
        self,
        direction: Float[Tensor, "d_model"],
        layer: int,
        position,
    ):
        return [
            (
                self.model_block_modules[layer],
                get_local_direction_ablation_input_pre_hook(
                    direction=direction,
                    position=position,
                ),
            )
        ], []

    def get_multi_layer_direction_ablation_hooks(
        self,
        direction: Float[Tensor, "d_model"],
        layers,
        position,
    ):
        return [
            (
                self.model_block_modules[layer],
                get_local_direction_ablation_input_pre_hook(
                    direction=direction,
                    position=position,
                ),
            )
            for layer in layers
        ], []

    def get_all_layers_direction_ablation_hooks(
        self,
        direction: Float[Tensor, "d_model"],
        position,
    ):
        return self.get_multi_layer_direction_ablation_hooks(
            direction=direction,
            layers=range(self.model.config.num_hidden_layers),
            position=position,
        )

    def get_local_activation_addition_hooks(
        self,
        vector: Float[Tensor, "d_model"],
        coeff: float,
        layer: int,
        position,
    ):
        return [
            (
                self.model_block_modules[layer],
                get_local_activation_addition_input_pre_hook(
                    vector=vector,
                    coeff=coeff,
                    position=position,
                ),
            )
        ], []

    def collect_residual_input_activations(
        self,
        instructions: List[str],
        layer: int,
        position,
        batch_size: int = 16,
    ):
        """Return residual-stream input activations for a prompt set."""
        store = []
        fwd_pre_hooks, fwd_hooks = self.get_capture_hooks(
            layer=layer,
            position=position,
            store=store,
        )

        for start in range(0, len(instructions), batch_size):
            batch = instructions[start : start + batch_size]
            tokenized = self.tokenize_instructions_fn(instructions=batch)

            with torch.no_grad():
                with add_hooks(
                    module_forward_pre_hooks=fwd_pre_hooks,
                    module_forward_hooks=fwd_hooks,
                ):
                    self.model(
                        input_ids=tokenized.input_ids.to(self.model.device),
                        attention_mask=tokenized.attention_mask.to(self.model.device),
                    )

        return torch.cat(store, dim=0)
