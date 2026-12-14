#!/usr/bin/env python3
"""Train the Kimi Delta Attention RQ1a baseline."""

import sys
from pathlib import Path

import torch
from fla.models.kda import KDAConfig, KDAModel
from torch import nn

# Support direct execution of the experiment scripts in a PyTorch environment.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pytorch_baseline import parse_args, train


class KDAClassifier(nn.Module):
    """FLA KDAModel with a token classification head and optional shared bidirectional features."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int,
        hidden_size: int = 256,
        num_layers: int = 3,
        num_heads: int = 8,
        head_dim: int = 64,
        max_position_embeddings: int = 2048,
        bidirectional: bool = False,
    ):
        super().__init__()

        config = KDAConfig(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            num_hidden_layers=num_layers,
            num_heads=num_heads,
            num_v_heads=num_heads,
            head_dim=head_dim,
            expand_v=2.0,
            use_short_conv=True,
            allow_neg_eigval=True,
            attn=None,
            attn_mode="chunk",
            max_position_embeddings=max_position_embeddings,
            use_cache=False,
            pad_token_id=None,
            bos_token_id=None,
            eos_token_id=None,
        )

        self.backbone = KDAModel(config)
        self.bidirectional = bidirectional
        self.classifier = nn.Linear(
            hidden_size * (2 if bidirectional else 1),
            num_classes,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        *,
        last_token_only: bool = False,
    ) -> torch.Tensor:
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
            use_cache=False,
        ).last_hidden_state                         # [B, T, H]

        if self.bidirectional:
            reversed_mask = (
                attention_mask.flip(1)
                if attention_mask is not None
                else None
            )

            backward_hidden = self.backbone(
                input_ids=input_ids.flip(1),
                attention_mask=reversed_mask,
                return_dict=True,
                use_cache=False,
            ).last_hidden_state.flip(1)             # original token order

            hidden = torch.cat(
                [hidden, backward_hidden], dim=-1
            )                                       # [B, T, 2H]

        if last_token_only:
            hidden = hidden[:, -1, :]
        return self.classifier(hidden)


def main():
    train(KDAClassifier, parse_args(__doc__), eval_batch_size=64)


if __name__ == "__main__":
    main()
