import torch
import torch.nn as nn


class ToyLM(nn.Module):

    def __init__(
        self,
        vocab_size=100,
        hidden_size=32,
        max_position=2048,
    ):
        super().__init__()


        self.embedding = nn.Embedding(
            vocab_size,
            hidden_size,
        )


        self.position_embedding = nn.Embedding(
            max_position,
            hidden_size,
        )


        self.linear = nn.Linear(
            hidden_size,
            vocab_size,
        )


    def forward(
        self,
        input_ids,
        positions,
    ):

        token_emb = self.embedding(
            input_ids
        )


        pos_emb = self.position_embedding(
            positions
        )


        x = token_emb + pos_emb


        logits = self.linear(
            x
        )


        return logits