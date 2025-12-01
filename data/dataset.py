import torch
from torch.utils.data import Dataset

class RnnDataset(Dataset):
    """
    Датасет данных для RNN
    """
    def __init__(self, X, y):
        X = torch.FloatTensor(X.reshape(X.shape[0], X.shape[1], -1))
        self.X = X
        self.y = torch.FloatTensor(y.reshape(y.shape[0], y.shape[1], -1))
    def __len__(self):
        return self.y.shape[-1]
    
    def __getitem__(self, idx):
        return (self.X[:, :, idx], self.y[:, :, idx])
