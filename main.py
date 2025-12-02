import numpy as np
import torch
from torch.utils.data import DataLoader

import configparser

from data import *
from models import *
from utils import *
from train_tools import train, show_samples

print("Reproducible runs")
np.random.seed(17)
torch.manual_seed(17)

config = configparser.ConfigParser()
config.read('config.ini', encoding='utf-8')
cfg = Configure(config)

def get_model(cfg):
    # Приготовим модель
    return SmartLSTMModel(input_size = cfg.num_features, hidden_size = cfg.hidden_size,
                          prediction_size = cfg.n_predict, num_layers = cfg.num_layers)
   

general_seq, validation_seq, test_seq, mean, std = read_data('deseasonalized_weather17.csv',
                                                   'deseasonalized_weather12.csv',
                                                   'deseasonalized_weather23.csv', cfg)
# Создадим генератор последовательностей заданной длины
sg = SeqGen(cfg.input_len, cfg.n_predict)

# Генерируем и балансируем (перераспределим между обучением и валидацией) 
# наборы последовательностей
X_train, y_train = sg(general_seq, 3000)
X_val, y_val = sg(validation_seq, 1500)

X_train = np.concat([X_train,X_val[:, :, :750]], axis=-1)
y_train = np.concat([y_train,y_val[:, :,  :750]], axis=-1 )

X_val = X_val[:, :, 750:]
y_val = y_val[:, :, 750:]

# Генерируем тестовые последовательности. Их не будем смешивать с обучением и контролем.
X_test, y_test = sg(test_seq, 2000)

# Приготовим датасеты и загрузчики
train_ds = RnnDataset(X_train, y_train)
train_loader = DataLoader(train_ds, 64)
val_ds = RnnDataset(X_val, y_val)
val_loader = DataLoader(val_ds, 64)
val_loader = DataLoader(val_ds, 64)

test_ds = RnnDataset(X_test, y_test)

model = get_model(cfg)
criterion = torch.nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr = cfg.lr )

# Обучение
best, b_loss, b_ep = train(model, train_loader, val_loader, 
                           criterion, optimizer, n_epoches = cfg.n_epoches, n_stop = cfg.n_stop)

print(f"best epoch {b_ep+1} loss {round(b_loss, 5)}")

# Создадим новую модель и загрузм ее лучшим состоянием после обучения
best_model = get_model(cfg)
best_model.load_state_dict(best)

# Оценим качество на примерах
show_sample = True
if show_sample:
    show_samples(best_model, *test_ds[150], std[0], cfg)

print()
ds_err = get_deviation(test_ds, std[0])
print(f"Basic prediction MSE:{ds_err}")

pred_err = get_deviation(test_ds, std[0], model = best_model)
print(f"Best RNN prediction MSE:{pred_err}")

print(f"Error Improvement:{ds_err-pred_err}")
