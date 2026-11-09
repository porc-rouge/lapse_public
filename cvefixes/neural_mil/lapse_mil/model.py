from __future__ import annotations


import torch
from torch import nn
from transformers import AutoConfig, AutoModel


class StatementMILModel(nn.Module):
    def __init__(
        self,
        model_name: str = "neulab/codebert-cpp",
        dropout: float | None = None,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        hidden_size = int(self.encoder.config.hidden_size)
        dropout_prob = float(dropout) if dropout is not None else float(getattr(self.encoder.config, "hidden_dropout_prob", 0.1))
        self.dropout = nn.Dropout(dropout_prob)
        self.mean_classifier = nn.Linear(hidden_size, 2)
        self.max_classifier = nn.Linear(hidden_size, 2)

    @classmethod
    def from_checkpoint_config(cls, checkpoint_dir: str) -> "StatementMILModel":
        config = AutoConfig.from_pretrained(checkpoint_dir)
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model.encoder = AutoModel.from_config(config)
        hidden_size = int(config.hidden_size)
        dropout_prob = float(getattr(config, "hidden_dropout_prob", 0.1))
        model.dropout = nn.Dropout(dropout_prob)
        model.mean_classifier = nn.Linear(hidden_size, 2)
        model.max_classifier = nn.Linear(hidden_size, 2)
        return model


    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        statement_token_mask: torch.Tensor,
        statement_valid: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        hidden = self.dropout(outputs.last_hidden_state)
        mask = statement_token_mask.to(hidden.device)
        valid = statement_valid.to(hidden.device)

        counts = mask.sum(dim=-1).clamp_min(1).unsqueeze(-1)
        mean_embeddings = torch.einsum("bsl,blh->bsh", mask.float(), hidden) / counts

        max_embeddings = self._chunked_statement_max(hidden, mask)
        max_embeddings = torch.where(valid.unsqueeze(-1), max_embeddings, torch.zeros_like(max_embeddings))

        mean_logits = self.mean_classifier(mean_embeddings)
        max_logits = self.max_classifier(max_embeddings)
        statement_scores = self.statement_scores(mean_logits, max_logits, valid)
        function_scores = statement_scores.max(dim=1).values
        function_scores = torch.where(valid.any(dim=1), function_scores, torch.zeros_like(function_scores))
        return {
            "mean_logits": mean_logits,
            "max_logits": max_logits,
            "statement_scores": statement_scores,
            "function_scores": function_scores,
        }


    @staticmethod
    def _chunked_statement_max(
        hidden: torch.Tensor,
        statement_token_mask: torch.Tensor,
        *,
        statement_chunk_size: int = 16,
    ) -> torch.Tensor:
        chunks = []
        fill_value = torch.finfo(hidden.dtype).min
        for start in range(0, statement_token_mask.shape[1], statement_chunk_size):
            end = min(start + statement_chunk_size, statement_token_mask.shape[1])
            chunk_mask = statement_token_mask[:, start:end]
            chunk_hidden = hidden.unsqueeze(1).masked_fill(~chunk_mask.unsqueeze(-1), fill_value)
            chunks.append(chunk_hidden.max(dim=2).values)
        if not chunks:
            return hidden.new_zeros((hidden.shape[0], 0, hidden.shape[-1]))
        return torch.cat(chunks, dim=1)

    @staticmethod
    def statement_scores(
        mean_logits: torch.Tensor,
        max_logits: torch.Tensor,
        statement_valid: torch.Tensor,
    ) -> torch.Tensor:
        mean_prob = mean_logits.softmax(dim=-1)[..., 1]
        max_prob = max_logits.softmax(dim=-1)[..., 1]
        scores = (mean_prob + max_prob) / 2.0
        return scores.masked_fill(~statement_valid.to(scores.device), -1.0)


def statement_mil_loss(
    mean_logits: torch.Tensor,
    max_logits: torch.Tensor,
    function_labels: torch.Tensor,
    statement_valid: torch.Tensor,
    *,
    top_k: int,
) -> torch.Tensor:
    loss_fn = nn.CrossEntropyLoss()
    losses = []
    scores = StatementMILModel.statement_scores(mean_logits, max_logits, statement_valid)
    for row_idx in range(scores.shape[0]):
        valid_idx = torch.nonzero(statement_valid[row_idx], as_tuple=False).flatten()
        if valid_idx.numel() == 0:
            continue
        k = min(max(1, int(top_k)), int(valid_idx.numel()))
        row_scores = scores[row_idx, valid_idx]
        selected_local = torch.topk(row_scores, k=k).indices
        selected = valid_idx[selected_local]
        target = function_labels[row_idx].expand(k).to(mean_logits.device)
        losses.append(loss_fn(mean_logits[row_idx, selected], target))
        losses.append(loss_fn(max_logits[row_idx, selected], target))
    if not losses:
        return (mean_logits.sum() + max_logits.sum()) * 0.0
    return torch.stack(losses).mean()


