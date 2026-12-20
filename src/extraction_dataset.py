import torch
from torch.utils.data import Dataset


class ExtractionDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=256, stride=64):
        self.items = []

        for row_index, row in enumerate(data.itertuples(index=False)):
            encoded = tokenizer(
                row.text,
                max_length=max_length,
                stride=stride,
                truncation=True,
                return_overflowing_tokens=True,
                return_offsets_mapping=True
            )

            for input_ids, offsets in zip(encoded['input_ids'], encoded['offset_mapping']):
                start_token = 0
                end_token = 0

                if row.answer_start == row.answer_start and row.answer_end == row.answer_end:
                    start = int(row.answer_start)
                    end = int(row.answer_end)
                    starts = [i for i, (a, b) in enumerate(offsets) if b > a and a <= start < b]
                    ends = [i for i, (a, b) in enumerate(offsets) if b > a and a < end <= b]
                    if starts and ends:
                        start_token = starts[0]
                        end_token = ends[-1]

                self.items.append({
                    'input_ids': input_ids,
                    'offsets': offsets,
                    'start': start_token,
                    'end': end_token,
                    'chat_id': row.chat_id,
                    'row_index': row_index,
                    'text': row.text,
                    'target': row.target
                })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


def collate_extraction(batch):
    length = max(len(item['input_ids']) for item in batch)
    input_ids = []
    attention_mask = []

    for item in batch:
        size = len(item['input_ids'])
        input_ids.append(item['input_ids'] + [0] * (length - size))
        attention_mask.append([1] * size + [0] * (length - size))

    return {
        'input_ids': torch.tensor(input_ids),
        'attention_mask': torch.tensor(attention_mask),
        'start': torch.tensor([item['start'] for item in batch]),
        'end': torch.tensor([item['end'] for item in batch]),
        'items': batch
    }
