import torch
import torch.nn as nn


class MiniTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=6):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = nn.Embedding(1024, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=2048,  # Increased
            dropout=0.1,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        self.norm = nn.LayerNorm(d_model)
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        B, S = x.size()
        positions = torch.arange(S, device=x.device).expand(B, S)
        x = self.embedding(x) + self.pos_encoder(positions)
        mask = self._generate_square_subsequent_mask(S).to(x.device)
        x = self.transformer(x, mask=mask)
        x = self.norm(x)
        return self.fc(x)

    def _generate_square_subsequent_mask(self, sz):
        """Generate causal mask for transformer"""
        mask = (torch.triu(torch.ones(sz, sz)) == 1).transpose(0, 1)
        mask = (
            mask.float()
            .masked_fill(mask == 0, float("-inf"))
            .masked_fill(mask == 1, float(0.0))
        )
        return mask
