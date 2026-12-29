"""Frozen InstructBLIP vision/base Q-Former with trainable queries and LoRA.

No language model is constructed. Inputs are RGB and the full prefixed task
instruction; no robot labels, teacher poses or cached query outputs are read.
"""
from __future__ import annotations

import hashlib
import io
import math
from pathlib import Path

from PIL import Image
import torch
from torch import nn
from transformers import InstructBlipConfig, InstructBlipProcessor
from transformers.models.instructblip.modeling_instructblip import (
    InstructBlipQFormerModel, InstructBlipVisionModel,
)

INSTRUCTION_PREFIX = ('Given the image and the instruction, identify the target object '
                      'and the affordance region relevant to completing the task. Task instruction: ')


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(part)
    return digest.hexdigest()


def processor_hashes(path):
    root = Path(path)
    files = [root / 'preprocessor_config.json', *sorted((root / 'qformer_tokenizer').glob('*'))]
    if len(files) < 2 or any(not f.is_file() for f in files):
        raise FileNotFoundError('Missing image processor or Q-Former tokenizer assets')
    return {str(f.relative_to(root)): file_hash(f) for f in files}


def load_processor(path):
    return InstructBlipProcessor.from_pretrained(path, local_files_only=True, use_fast=False)


def preprocess_image_text(processor, image, instruction, max_length):
    instruction = str(instruction)
    if not instruction.startswith(INSTRUCTION_PREFIX):
        instruction = INSTRUCTION_PREFIX + instruction
    image = Image.open(io.BytesIO(image)).convert("RGB")
    pixels = processor.image_processor(images=image, return_tensors='pt')['pixel_values'][0]
    tokens = processor.qformer_tokenizer(instruction, truncation=True, max_length=int(max_length),
                                        return_tensors='pt')
    return pixels, tokens['input_ids'][0], tokens['attention_mask'][0]


class LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha, dropout):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.rank, self.alpha = int(rank), float(alpha)
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_dropout = nn.Dropout(float(dropout))

    def forward(self, value):
        original = self.base(value)
        update = torch.nn.functional.linear(self.lora_dropout(value.float()), self.lora_A)
        update = torch.nn.functional.linear(update, self.lora_B)
        return original + (update * (self.alpha / self.rank)).to(original.dtype)


class QueryLoRAEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = dict(config)
        self.lora_config = self.config
        self.base_sha256 = file_hash(self.config['bundle_path'])
        if self.base_sha256 != self.config['bundle_sha256']:
            raise ValueError('Frozen visual/Q-Former bundle SHA256 mismatch')
        self.processor_sha256 = processor_hashes(self.config['processor_path'])
        expected = self.config.get('processor_sha256')
        if expected is not None and expected != self.processor_sha256:
            raise ValueError('Image processor/Q-Former tokenizer SHA256 mismatch')
        rank = int(self.config['rank'])
        if rank < 1:
            raise ValueError('This entry supports positive-rank all_linear Q-Former LoRA')
        dtype = {'float16': torch.float16, 'bfloat16': torch.bfloat16, 'float32': torch.float32}[self.config['base_dtype']]
        bundle = torch.load(self.config['bundle_path'], map_location='cpu', mmap=True, weights_only=False)
        architecture = InstructBlipConfig.from_dict(bundle['config'])
        # Construct on meta so each rank avoids allocating a second FP32 backbone.
        with torch.device('meta'):
            self.vision_model = InstructBlipVisionModel(architecture.vision_config)
            self.qformer = InstructBlipQFormerModel(architecture.qformer_config)
        self.vision_model.load_state_dict(bundle['vision_model'], strict=True, assign=True)
        self.qformer.load_state_dict(bundle['qformer'], strict=True, assign=True)
        # HF registers position_ids as a nonpersistent buffer, absent from the
        # bundle. Materialize it explicitly after constructing on meta.
        self.qformer.embeddings.position_ids = torch.arange(
            architecture.qformer_config.max_position_embeddings, dtype=torch.long)[None]
        if any(buffer.is_meta for buffer in self.buffers()):
            raise RuntimeError('Unmaterialized backbone buffer')
        self.vision_model.requires_grad_(False).to(dtype=dtype)
        self.qformer.requires_grad_(False).to(dtype=dtype)
        self.query_tokens = nn.Parameter(bundle['query_tokens'].float().clone(),
                                         requires_grad=True)
        if tuple(self.query_tokens.shape) != (1, 32, architecture.qformer_config.hidden_size):
            raise ValueError('Expected 32 pretrained InstructBLIP query embeddings')
        self.target_names = [name for name, layer in self.qformer.named_modules() if isinstance(layer, nn.Linear)]
        for name in self.target_names:
            parent, leaf = name.rsplit('.', 1)
            module = self.qformer.get_submodule(parent)
            setattr(module, leaf, LoRALinear(getattr(module, leaf), rank, self.config['alpha'], self.config['dropout']))
        self.train(False)

    def train(self, mode=True):
        super().train(mode)
        self.vision_model.eval()
        # Keep pretrained dropout frozen; enable only adapter dropout.
        self.qformer.eval()
        for layer in self.qformer.modules():
            if isinstance(layer, LoRALinear):
                layer.lora_dropout.train(mode)
        return self

    def adapter_keys(self):
        return {'query_tokens', *('qformer.' + name + suffix for name in self.target_names
                                 for suffix in ('.lora_A', '.lora_B'))}

    def adaptation(self):
        return dict(config={**self.config, 'processor_sha256': self.processor_sha256},
                    target_names=self.target_names,
                    state={key: value.detach().cpu() for key, value in self.state_dict().items()
                           if key in self.adapter_keys()})

    def forward(self, pixel_values, input_ids, attention_mask):
        dtype = next(self.vision_model.parameters()).dtype
        # no_grad, rather than inference_mode: Q-Former backward needs these values.
        with torch.no_grad():
            image_features = self.vision_model(pixel_values=pixel_values.to(dtype), return_dict=True).last_hidden_state
        batch = len(pixel_values)
        queries = self.query_tokens.to(dtype).expand(batch, -1, -1)
        query_mask = torch.ones(batch, queries.shape[1], dtype=attention_mask.dtype, device=attention_mask.device)
        image_mask = torch.ones(image_features.shape[:2], dtype=torch.long, device=image_features.device)
        result = self.qformer(input_ids=input_ids, attention_mask=torch.cat((query_mask, attention_mask), 1),
                              query_embeds=queries, encoder_hidden_states=image_features,
                              encoder_attention_mask=image_mask, return_dict=True)
        return result.last_hidden_state[:, :32].float()
