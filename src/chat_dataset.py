from pandas import DataFrame
from torch.utils.data import Dataset
from torch.utils.data.dataset import _T_co


class ChatDataset(Dataset):
    def __init__(self, texts: DataFrame, labels: DataFrame):
        self.texts = texts.reset_index(drop=True)
        self.labels = labels.reset_index(drop=True)

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts.iloc[index], int(self.labels.iloc[index])