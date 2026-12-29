"""The three robot branches share one differentiable query encoding per scene."""
from torch import nn
from torch.nn.modules.module import _IncompatibleKeys

from model.qformer import QueryLoRAEncoder
from model.predictor import StandingPredictor


def model_inputs(batch):
    keys = ('global_pc', 'floor_pc', 'robot_structure', 'robot_token_mask', 'scene_scale',
            'source_pixels', 'source_input_ids', 'source_attention_mask', 'arm_to_source')
    return {key: batch[key] for key in keys}


class StandReady(nn.Module):
    """Encode each observation once and predict a standing pose for each valid arm."""

    def __init__(self, model_config, qformer_config):
        super().__init__()
        self.predictor = StandingPredictor(**model_config)
        self.encoder = QueryLoRAEncoder(qformer_config)

    def forward(self, source_pixels, source_input_ids, source_attention_mask, arm_to_source, **point_inputs):
        tokens = self.encoder(source_pixels, source_input_ids, source_attention_mask)
        return self.predictor(q_tokens=tokens.index_select(0, arm_to_source), **point_inputs)

    def compact_keys(self):
        return {'encoder.' + key for key in self.encoder.adapter_keys()}

    def state_dict(self, *args, **kwargs):
        state = super().state_dict(*args, **kwargs)
        keys = self.compact_keys()
        return {key: value for key, value in state.items() if key.startswith('predictor.') or key in keys}

    def load_state_dict(self, state, strict=True, assign=False):
        expected = set(self.state_dict())
        missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
        if strict and (missing or unexpected):
            raise RuntimeError(f'Compact model state mismatch: missing={missing}, unexpected={unexpected}')
        super().load_state_dict(state, strict=False, assign=assign)
        return _IncompatibleKeys(missing, unexpected)

    def optimizer_groups(self, cfg):
        adapters = [parameter for name, parameter in self.encoder.named_parameters()
                    if parameter.requires_grad and name != 'query_tokens']
        return [
            dict(params=list(self.predictor.parameters()), lr=float(cfg.lr),
                 weight_decay=float(cfg.decay_rate), name='standready'),
            dict(params=adapters, lr=float(cfg.qformer.lora_lr),
                 weight_decay=float(cfg.decay_rate), name='qformer_lora'),
            dict(params=[self.encoder.query_tokens], lr=float(cfg.qformer.query_lr),
                 weight_decay=0., name='query_tokens'),
        ]
