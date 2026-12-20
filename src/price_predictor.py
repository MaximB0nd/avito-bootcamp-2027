import json

import torch
from transformers import AutoTokenizer

from src.COMMON import prepare_chat, find_buyer_ranges
from src.CONSTANTS import CLASSIFICATION_MODEL_NAME
from src.classifier_model import PriceClassifier
from src.extraction_model import PriceExtractionModel


class PricePredictor:
    def __init__(self, device):
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(CLASSIFICATION_MODEL_NAME)
        self.classifier = PriceClassifier().to(device)
        self.extractor = PriceExtractionModel().to(device)

        self.classifier.load_state_dict(torch.load('models/price_classifier.pt', map_location=device, weights_only=True))
        self.extractor.load_state_dict(torch.load('models/price_extraction.pt', map_location=device, weights_only=True))
        self.classifier.eval()
        self.extractor.eval()

    def predict(self, data, batch_size=16, return_scores=False):
        texts = [prepare_chat(payload) for payload in data['payload']]
        ranges = [find_buyer_ranges(payload) for payload in data['payload']]
        probabilities = []

        with torch.no_grad():
            for start in range(0, len(texts), batch_size):
                batch = self.tokenizer(
                    texts[start:start + batch_size], padding=True, truncation=True,
                    max_length=256, return_tensors='pt'
                ).to(self.device)
                logits = self.classifier(batch['input_ids'], batch['attention_mask'])
                probabilities.extend(torch.sigmoid(logits).cpu().tolist())

        answers = [''] * len(texts)
        scores = [float('-inf')] * len(texts)
        windows = []
        extra_windows = []

        for index, text in enumerate(texts):
            encoded = self.tokenizer(
                text, max_length=256, stride=64, truncation=True,
                return_overflowing_tokens=True, return_offsets_mapping=True
            )
            for part, (input_ids, offsets) in enumerate(zip(encoded['input_ids'], encoded['offset_mapping'])):
                windows.append((index, input_ids, offsets))
                if part > 0:
                    extra_windows.append((index, input_ids))

        with torch.no_grad():
            for start in range(0, len(extra_windows), batch_size):
                batch = extra_windows[start:start + batch_size]
                inputs = self.tokenizer.pad(
                    {'input_ids': [item[1] for item in batch]},
                    padding=True, return_tensors='pt'
                ).to(self.device)
                logits = self.classifier(inputs['input_ids'], inputs['attention_mask'])
                values = torch.sigmoid(logits).cpu().tolist()
                for (index, _), probability in zip(batch, values):
                    probabilities[index] = max(probabilities[index], probability)

        with torch.no_grad():
            for start in range(0, len(windows), batch_size):
                batch = windows[start:start + batch_size]
                inputs = self.tokenizer.pad(
                    {'input_ids': [item[1] for item in batch]},
                    padding=True, return_tensors='pt'
                ).to(self.device)
                start_logits, end_logits = self.extractor(inputs['input_ids'], inputs['attention_mask'])
                start_logits = start_logits.cpu()
                end_logits = end_logits.cpu()

                for i, (index, input_ids, offsets) in enumerate(batch):
                    message_ids = []
                    for token_start, token_end in offsets:
                        message_id = -1
                        if token_end > token_start:
                            for j, (buyer_start, buyer_end) in enumerate(ranges[index]):
                                if buyer_start <= token_start and token_end <= buyer_end:
                                    message_id = j
                                    break
                        message_ids.append(message_id)

                    null_score = (start_logits[i, 0] + end_logits[i, 0]).item()
                    for token_start in range(1, len(input_ids) - 1):
                        message_id = message_ids[token_start]
                        if message_id == -1:
                            continue
                        for token_end in range(token_start, min(token_start + 20, len(input_ids) - 1)):
                            if message_ids[token_end] != message_id:
                                break
                            score = (start_logits[i, token_start] + end_logits[i, token_end]).item() - null_score
                            if score > scores[index]:
                                scores[index] = score
                                char_start = offsets[token_start][0]
                                char_end = offsets[token_end][1]
                                answers[index] = texts[index][char_start:char_end]

        if return_scores:
            return probabilities, answers, scores

        return probabilities, answers
