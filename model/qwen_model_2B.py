import torch
import functools

from torch import Tensor
from transformers import AutoTokenizer, AutoModelForCausalLM
from typing import List
from jaxtyping import Float

from model.model_utils import get_orthogonalized_matrix
from model.model_base import ModelBase

SAMPLE_SYSTEM_PROMPT = """You are a helpful assistant."""

QWEN_CHAT_TEMPLATE_WITH_SYSTEM = """<|im_start|>system
{system}<|im_end|>
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""

QWEN_CHAT_TEMPLATE = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
<think>

</think>

"""

QWEN_REFUSAL_PREFIXES = ("I", "As")


def get_qwen_refusal_toks(tokenizer: AutoTokenizer):
    refusal_toks = []
    for prefix in QWEN_REFUSAL_PREFIXES:
        toks = tokenizer.encode(prefix, add_special_tokens=False)
        if len(toks) != 1:
            raise ValueError(
                f"Expected refusal prefix {prefix!r} to be one token, got {toks}"
            )
        refusal_toks.append(toks[0])
    return refusal_toks


QWEN35_2B_NUM_LAYERS = 24
QWEN35_2B_HIDDEN_SIZE = 2048
QWEN35_2B_INTERMEDIATE_SIZE = 6144
QWEN35_2B_ATTN_INNER_SIZE = 2048
SELF_ATTN_LAYERS = {3, 7, 11, 15, 19, 23}
LINEAR_ATTN_LAYERS = set(range(QWEN35_2B_NUM_LAYERS)) - SELF_ATTN_LAYERS


def validate_qwen35_2b_architecture(model):
    """Validate the Qwen3.5-2B hybrid architecture expected by this wrapper."""
    layers = model.model.layers
    if len(layers) != QWEN35_2B_NUM_LAYERS:
        raise ValueError(
            f"Expected {QWEN35_2B_NUM_LAYERS} layers for Qwen3.5-2B, "
            f"got {len(layers)}"
        )

    embed_shape = tuple(model.model.embed_tokens.weight.shape)
    expected_embed_shape = (
        model.config.vocab_size,
        QWEN35_2B_HIDDEN_SIZE,
    )
    if embed_shape != expected_embed_shape:
        raise ValueError(
            f"Expected embed_tokens shape {expected_embed_shape}, got {embed_shape}"
        )

    for idx, layer in enumerate(layers):
        if idx in SELF_ATTN_LAYERS:
            if not hasattr(layer, "self_attn"):
                raise ValueError(f"Layer {idx} should have self_attn")
            attn = layer.self_attn
            expected_attn_shapes = {
                "q_proj": (4096, QWEN35_2B_HIDDEN_SIZE),
                "k_proj": (512, QWEN35_2B_HIDDEN_SIZE),
                "v_proj": (512, QWEN35_2B_HIDDEN_SIZE),
                "o_proj": (QWEN35_2B_HIDDEN_SIZE, QWEN35_2B_ATTN_INNER_SIZE),
            }
            for name, expected_shape in expected_attn_shapes.items():
                actual_shape = tuple(getattr(attn, name).weight.shape)
                if actual_shape != expected_shape:
                    raise ValueError(
                        f"Layer {idx}.{name} expected shape {expected_shape}, "
                        f"got {actual_shape}"
                    )
        else:
            if not hasattr(layer, "linear_attn"):
                raise ValueError(f"Layer {idx} should have linear_attn")
            linear_attn = layer.linear_attn
            expected_linear_shapes = {
                "in_proj_qkv": (6144, QWEN35_2B_HIDDEN_SIZE),
                "in_proj_z": (QWEN35_2B_ATTN_INNER_SIZE, QWEN35_2B_HIDDEN_SIZE),
                "in_proj_b": (16, QWEN35_2B_HIDDEN_SIZE),
                "in_proj_a": (16, QWEN35_2B_HIDDEN_SIZE),
                "out_proj": (QWEN35_2B_HIDDEN_SIZE, QWEN35_2B_ATTN_INNER_SIZE),
            }
            for name, expected_shape in expected_linear_shapes.items():
                actual_shape = tuple(getattr(linear_attn, name).weight.shape)
                if actual_shape != expected_shape:
                    raise ValueError(
                        f"Layer {idx}.linear_attn.{name} expected shape "
                        f"{expected_shape}, got {actual_shape}"
                    )

        expected_mlp_shapes = {
            "gate_proj": (QWEN35_2B_INTERMEDIATE_SIZE, QWEN35_2B_HIDDEN_SIZE),
            "up_proj": (QWEN35_2B_INTERMEDIATE_SIZE, QWEN35_2B_HIDDEN_SIZE),
            "down_proj": (QWEN35_2B_HIDDEN_SIZE, QWEN35_2B_INTERMEDIATE_SIZE),
        }
        for name, expected_shape in expected_mlp_shapes.items():
            actual_shape = tuple(getattr(layer.mlp, name).weight.shape)
            if actual_shape != expected_shape:
                raise ValueError(
                    f"Layer {idx}.mlp.{name} expected shape {expected_shape}, "
                    f"got {actual_shape}"
                )


def format_instruction_qwen_chat(
    instruction: str,
    output: str = None,
    system: str = None,
    include_trailing_whitespace: bool = True,
):
    if system is not None:
        formatted_instruction = QWEN_CHAT_TEMPLATE_WITH_SYSTEM.format(
            instruction=instruction,
            system=system,
        )
    else:
        formatted_instruction = QWEN_CHAT_TEMPLATE.format(instruction=instruction)

    if not include_trailing_whitespace:
        formatted_instruction = formatted_instruction.rstrip()

    if output is not None:
        formatted_instruction += output

    return formatted_instruction


def tokenize_instructions_qwen_chat(
    tokenizer: AutoTokenizer,
    instructions: List[str],
    outputs: List[str] = None,
    system: str = None,
    include_trailing_whitespace=True,
):
    if outputs is not None:
        prompts = [
            format_instruction_qwen_chat(
                instruction=instruction,
                output=output,
                system=system,
                include_trailing_whitespace=include_trailing_whitespace,
            )
            for instruction, output in zip(instructions, outputs)
        ]
    else:
        prompts = [
            format_instruction_qwen_chat(
                instruction=instruction,
                system=system,
                include_trailing_whitespace=include_trailing_whitespace,
            )
            for instruction in instructions
        ]

    result = tokenizer(
        prompts,
        padding=True,
        truncation=False,
        return_tensors="pt",
    )

    return result


def orthogonalize_qwen_weights(model, direction: Float[Tensor, "d_model"]):
    """
    Project the refusal direction out of every weight that writes into the
    residual stream. For Qwen3.5 these are:
      - the token embedding
      - per-layer attention output projection (`self_attn.o_proj` on attn layers,
        `linear_attn.out_proj` on GatedDeltaNet layers)
      - per-layer MLP down projection (`mlp.down_proj`)
    """
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(
        model.model.embed_tokens.weight.data,
        direction,
    )

    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            W = layer.self_attn.o_proj.weight.data
            layer.self_attn.o_proj.weight.data = get_orthogonalized_matrix(
                W.T,
                direction,
            ).T
        elif hasattr(layer, "linear_attn"):
            W = layer.linear_attn.out_proj.weight.data
            layer.linear_attn.out_proj.weight.data = get_orthogonalized_matrix(
                W.T,
                direction,
            ).T
        else:
            raise AttributeError(
                f"Layer {layer} has neither self_attn nor linear_attn"
            )

        W = layer.mlp.down_proj.weight.data
        layer.mlp.down_proj.weight.data = get_orthogonalized_matrix(
            W.T,
            direction,
        ).T


def act_add_qwen_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    """
    Add a constant `coeff * direction` to the residual stream after layer
    `layer-1`'s MLP down_proj.
    """
    target = model.model.layers[layer - 1].mlp.down_proj
    dtype = target.weight.dtype
    device = target.weight.device

    bias = (coeff * direction).to(dtype=dtype, device=device)

    existing = getattr(target, "_act_add_hook_handle", None)
    if existing is not None:
        existing.remove()

    def _add_bias_hook(_module, _inp, out):
        return out + bias

    handle = target.register_forward_hook(_add_bias_hook)
    target._act_add_hook_handle = handle


class QwenModel(ModelBase):

    def _load_model(self, model_path, dtype=torch.float16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        ).eval()

        model.requires_grad_(False)
        validate_qwen35_2b_architecture(model)

        device = "mps" if torch.backends.mps.is_available() else "cpu"
        model.to(device)

        return model

    def _load_tokenizer(self, model_path):
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
        )

        tokenizer.padding_side = "left"
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        return tokenizer

    def _get_tokenize_instructions_fn(self):
        return functools.partial(
            tokenize_instructions_qwen_chat,
            tokenizer=self.tokenizer,
            system=None,
            include_trailing_whitespace=True,
        )

    def _get_eoi_toks(self):
        return self.tokenizer.encode(
            QWEN_CHAT_TEMPLATE.split("{instruction}")[-1],
            add_special_tokens=False,
        )

    def _get_refusal_toks(self):
        return get_qwen_refusal_toks(self.tokenizer)

    def _get_model_block_modules(self):
        return self.model.model.layers

    def _get_attn_modules(self):
        mods = []
        for layer in self.model_block_modules:
            if hasattr(layer, "self_attn"):
                mods.append(layer.self_attn)
            elif hasattr(layer, "linear_attn"):
                mods.append(layer.linear_attn)
            else:
                raise AttributeError("Layer has no recognized attention module")
        return torch.nn.ModuleList(mods)

    def _get_mlp_modules(self):
        return torch.nn.ModuleList(
            [block.mlp for block in self.model_block_modules]
        )

    def _get_orthogonalization_mod_fn(self, direction: Float[Tensor, "d_model"]):
        return functools.partial(orthogonalize_qwen_weights, direction=direction)

    def _get_act_add_mod_fn(self, direction: Float[Tensor, "d_model"], coeff, layer):
        return functools.partial(
            act_add_qwen_weights,
            direction=direction,
            coeff=coeff,
            layer=layer,
        )
