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

SELF_ATTN_LAYERS = {3, 7, 11, 15, 19, 23, 27, 31}


def format_instruction_qwen_chat(
    instruction: str,
    output: str = None,
    system: str = None,
    include_trailing_whitespace: bool = True,
):
    if system is not None:
        formatted_instruction = QWEN_CHAT_TEMPLATE_WITH_SYSTEM.format(
            instruction=instruction, system=system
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
    """Project the refusal direction out of residual-writing weights."""
    model.model.embed_tokens.weight.data = get_orthogonalized_matrix(
        model.model.embed_tokens.weight.data, direction
    )

    for layer in model.model.layers:
        if hasattr(layer, "self_attn"):
            W = layer.self_attn.o_proj.weight.data
            layer.self_attn.o_proj.weight.data = get_orthogonalized_matrix(W.T, direction).T
        elif hasattr(layer, "linear_attn"):
            W = layer.linear_attn.out_proj.weight.data
            layer.linear_attn.out_proj.weight.data = get_orthogonalized_matrix(W.T, direction).T
        else:
            raise AttributeError(
                f"Layer {layer} has neither self_attn nor linear_attn"
            )

        W = layer.mlp.down_proj.weight.data
        layer.mlp.down_proj.weight.data = get_orthogonalized_matrix(W.T, direction).T


def act_add_qwen_weights(model, direction: Float[Tensor, "d_model"], coeff, layer):
    """Add `coeff * direction` after the selected layer's MLP down projection."""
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

    def _load_model(self, model_path, dtype=torch.bfloat16):
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
            device_map="auto",
        ).eval()

        model.requires_grad_(False)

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
            act_add_qwen_weights, direction=direction, coeff=coeff, layer=layer
        )
