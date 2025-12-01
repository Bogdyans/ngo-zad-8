import torch.nn as nn
import torch

class RNNModel(nn.Module):

    def __init__(self, input_size:int, hidden_size:int, prediction_size, num_layers:int = 1):
        """
        @input_size: количество элементов в одном наборе (L)
        @hidden_size: размер сосояния модуля
        @prediction_size: количество точек предсказания
        @num_layers: количество cлоев в RNN
        """
        super(RNNModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_pred = prediction_size

        # batch_first=True. Если этого не указать, 
        # то рекуррентные модули ожидают вход в виде (sequence_len, batch, input_size)
        # Теперь же, будет более привычно (batch, sequence_len, input_size)
        self.rnn = nn.RNN(input_size, hidden_size, num_layers, batch_first=True)
        
        # Вот этот модуль и предсказывает значение на основе выхода рекуррентного модуля
        self.linear = nn.Linear(hidden_size, prediction_size)
    
    def forward(self, x): 
        # Структра входа и внутреннего состояния зависит от того, пакетный вход или одиночный.
        # x.shape[0] - размер пакета. Т.е. для состояния batch_size все равно не первый. 
        # Но состояние используется ТОЛЬКО внутри!
        if len(x.shape) == 3:
            h0 = torch.zeros(self.num_layers, x.shape[0], self.hidden_size,  device=x.device)
        else:
            h0 = torch.zeros(self.num_layers, self.hidden_size,  device=x.device)

        out, _ = self.rnn(x, h0)

        # Используем только последний индекс RNN output
        if len(x.shape) == 3:
            out = out[:,-1,:] # shape: [batch_size, seq_len, hidden_size] => [batch_size, hidden_size]
        else:
            out = out[-1,:] # shape:  [seq_len, hidden_size] => [hidden_size]
        # получим предсказание 10-ой точки
        return self.linear(out)

class LSTMModel(nn.Module):

    def __init__(self, input_size:int, hidden_size:int, prediction_size = 1, num_layers:int = 1):
        """
        @input_size: количество элементов в одном наборе
        @hidden_size: размер сосояния модуля
        @num_layers: количество cлоев в RNN
        @prediction_size: количество точек предсказания
        """
        super(LSTMModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_pred = prediction_size

        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.rnn_act = nn.Tanh()
        
        self.linear = nn.Linear(hidden_size, prediction_size)
    
    def forward(self, x): 
        # см. комментарии к RNNModel

        if len(x.shape) == 3:
            h0 = torch.zeros(self.num_layers, x.shape[0], self.hidden_size,  device=x.device)
        else:
            h0 = torch.zeros(self.num_layers, self.hidden_size,  device=x.device)

        # А это состояние ячейки. По форме совпадает с состоянием модуля!
        c0 = torch.zeros_like(h0)

        # Состояния ячейки и модуля передаются одним кортежем
        out, _ = self.rnn(x, (h0, c0))

        # см. комментарии к RNNModel
        if len(x.shape) == 3:
            out = out[:,-1,:] 
        else:
            out = out[-1,:] 

        out = self.rnn_act(out)

        return self.linear(out)

class GRUModel(nn.Module):

    def __init__(self, input_size:int, hidden_size:int, prediction_size, num_layers:int = 1):
        """
        @input_size: rоличество элементов в одном наборе
        @hidden_size: размер сосояния модуля
        @prediction_size: количество точек предсказания
        @num_layers: количество cлоев в RNN
        """
        super(GRUModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_pred = prediction_size

        # batch_first=True. Если этого не указать, 
        # то рекуррентные модули ожидают вход в виде (sequence_len, batch, input_size)
        # Теперь же, будет более привычно (batch, sequence_len, input_size)
        self.rnn = nn.GRU(input_size, hidden_size, num_layers, batch_first=True)
        
        # Вот этот модуль и предсказывает значение на основе выхода рекуррентного модуля
        self.linear = nn.Linear(hidden_size, prediction_size)
    
    def forward(self, x): 
        # Структра входа и внутреннего состояния зависит от того, пакетный вход или одиночный.
        # x.shape[0] - размер пакета. Т.е. для состояния batch_size все равно не первый. 
        # Но состояние используется ТОЛЬКО внутри!
        if len(x.shape) == 3:
            h0 = torch.zeros(self.num_layers, x.shape[0], self.hidden_size,  device=x.device)
        else:
            h0 = torch.zeros(self.num_layers, self.hidden_size,  device=x.device)

        out, _ = self.rnn(x, h0)

        # Используем только последний индекс RNN output
        if len(x.shape) == 3:
            out = out[:,-1,:] # shape: [batch_size, seq_len, hidden_size] => [batch_size, hidden_size]
        else:
            out = out[-1,:] # shape:  [seq_len, hidden_size] => [hidden_size]
        # получим предсказание 10-ой точки
        return self.linear(out)

class SmartLSTMModel(nn.Module):
    # В отличие от LSTMModel возвращет все признаки для оптимизации, а не только температуру
    def __init__(self, input_size:int, hidden_size:int, prediction_size = 1, num_layers:int = 1):
        """
        @input_size: количество признаков
        @hidden_size: размер состояния модуля
        @num_layers: количество cлоев в RNN
        @prediction_size: количество точек предсказания
        """
        super(SmartLSTMModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_pred = prediction_size

        self.rnn = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.rnn_act = nn.ReLU()
        
        self.fc1 = nn.Linear(hidden_size, prediction_size*input_size)
    
    def forward(self, x): 
        # см. комментарии к RNNModel

        if len(x.shape) == 3:
            h0 = torch.zeros(self.num_layers, x.shape[0], self.hidden_size,  device=x.device)
        else:
            h0 = torch.zeros(self.num_layers, self.hidden_size,  device=x.device)

        # А это состояние ячейки. По форме совпадает с состоянием модуля!
        c0 = torch.zeros_like(h0)

        # Состояния ячейки и модуля передаются одним кортежем
        out, _ = self.rnn(x, (h0, c0))

        # см. комментарии к RNNModel
        if len(x.shape) == 3:
            out = out[:,-1,:] 
        else:
            out = out[-1,:] 

        out = self.rnn_act(out)

        return self.fc1(out)