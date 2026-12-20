import torch
from transformers import AutoModel
from torch import nn

from src.CONSTANTS import CLASSIFICATION_MODEL_NAME

class PriceClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.bert = AutoModel.from_pretrained(CLASSIFICATION_MODEL_NAME)

        hidden_size = self.bert.config.hidden_size

        self.classifier = nn.Linear(hidden_size, 1)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask = attention_mask
        )

        first_token = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(first_token)

        return logits.squeeze(-1)


