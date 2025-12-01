import numpy as np
import torch

class SeqGen():
    """
    Формирует данные: X - последовательности заданной длины и y - следующие целевые элементы (n_pred)
    из сплошного массива элеметнов
    """
    def __init__(self, seq_len:int, n_pred:int=1):
        """
        @seq_len - длина последовательностей (L)
        @n_pred - расстояние предсказания (на сколько шагов предсказывать).
        """
        self.s_len = seq_len
        self.n_pred = n_pred

    def __call__(self, data, n_samples):
        """
        @data - сплошной массив элементов [., Hin]
        @n_samples - количество пар X, y.
        return X, y. X имеет форму (L, Hin, n_samples), y - (n_pred, Hin, n_samples) 
        """
        # Создаем случаные индексы начала последовательности
        idxs = np.random.randint(0, data.shape[0]-self.s_len-self.n_pred, n_samples)

        X = np.zeros([self.s_len, data.shape[1],  n_samples])
        y = np.zeros([self.n_pred, data.shape[1], n_samples])
        for i in range(n_samples):
            X[:, :,  i] = data[idxs[i]: idxs[i]+self.s_len, :]
            y[:, :, i] = data[idxs[i]+self.s_len:idxs[i]+self.s_len+self.n_pred, :]
        return X, y

class SeqGenDirect():
    """
    Формирует данные: X - последовательности заданной длины и y - следующий целевой элемент (+4, т.е. через сутки)
     из сплошного массива элеметнов.

    Применять для Direct prediction strategy!
    """
    def __init__(self, seq_len:int, n_pred = 4):
        """
        @seq_len - длина последовательностей (L)
        @n_pred - расстояние предсказания (на сколько шагов предсказывать).
        """
        self.s_len = seq_len
        self.n_pred = n_pred

    def __call__(self, data, n_samples):
        """
        @data - сплошной массив элементов [., Hin]
        @n_samples - количество пар X, y.
        return X, y. X имеет форму (L, Hin, n_samples), y - (n_pred, Hin, n_samples) 
        """
        # Создаем случаные индексы начала последовательности
        idxs = np.random.randint(0, data.shape[0]-self.s_len-self.n_pred, n_samples)

        X = np.zeros([self.s_len, data.shape[1],  n_samples])
        y = np.zeros([1, data.shape[1], n_samples])
        for i in range(n_samples):
            X[:, :,  i] = data[idxs[i]: idxs[i]+self.s_len, :]
            y[:, :, i] = data[idxs[i]+self.s_len+self.n_pred-1:idxs[i]+self.s_len++self.n_pred, :]
        return X, y
