from torch import nn
from transformers import AutoModel

from src.CONSTANTS import CLASSIFICATION_MODEL_NAME


class PriceExtractionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.bert = AutoModel.from_pretrained(CLASSIFICATION_MODEL_NAME)
        self.classifier = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        logits = self.classifier(outputs.last_hidden_state)

        return logits[:, :, 0], logits[:, :, 1]
