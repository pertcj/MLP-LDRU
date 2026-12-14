#!/usr/bin/env python3
"""Train the Gated DeltaNet RQ1a baseline."""

import sys
from pathlib import Path

import torch
from fla.models.gated_deltanet.configuration_gated_deltanet import GatedDeltaNetConfig
from torch import nn

from modeling import GatedDeltaNetModel

# Support direct execution of the experiment scripts in a PyTorch environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorch_baseline import parse_args, train


class GDNClassifier(nn.Module):
    """Gated DeltaNet with a token classification head."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        num_heads: int = 4,
        head_dim: int = 64,
        max_position_embeddings: int = 2048,
    ):
        super().__init__()

        # Build the official FLA config
        config = GatedDeltaNetConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=num_heads,
            head_dim=head_dim,
            num_v_heads=num_heads,
            max_position_embeddings=max_position_embeddings,
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=None,

            attn=None,
            attn_mode="chunk",
            expand_v=2.0,
            use_gate=True,
            use_short_conv=True,
            allow_neg_eigval=True,
        )

        self.backbone = GatedDeltaNetModel(config)
        self.classifier = nn.Linear(config.hidden_size, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,        # [B, T]
        attention_mask: torch.Tensor | None = None,  # [B, T] or None
    ) -> torch.Tensor:
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        )
        hidden = outputs.last_hidden_state      # [B, T, H]
        logits = self.classifier(hidden)        # [B, T, C]
        return logits


def main():
    train(GDNClassifier, parse_args(__doc__), eval_batch_size=256)


if __name__ == "__main__":
    main()
