import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

import numpy as np
import matplotlib.pyplot as plt

import copy

def train(model: nn.Module, dataloader:DataLoader, val_dataloader:DataLoader, criterion, optimizer, 
          n_epoches, n_stop:int = 3):
    """
    Функция обучения модели.
    @model - модель для обучения
    @dataloader - загрузчик учебных данных
    @val_loader - загрузчик контрольных данных
    @criterion - функция потерь (критерий оптимизации)
    @optimizer - алгоритм оптимизации 
    @n_epoches - количество эпох для обучения
    @n_stop - критерий ранней остановки 
        (если потери на контроле не уменьшеются n_stop эпох подряд, то остнаовка)

    return the best params
    """
    no_lerning =  0
    the_best = None
    best_loss = None
    best_epoch = None

    print()
    print(f"Train {n_epoches} epoches")
    print(" Epoch\t Train_loss\tVal_loss")
    for i in range(n_epoches):
        epoch_loss = []
        model.train()                   # Перешли в режим обучения
        for x_batch, y_batch in dataloader: # Одна эпоха (пакетами)
            y_pred = model(x_batch)     # Предсказание по пакету
            """
            Dataset возвращает y как [L, Nfeatures]
            Но разные модели возвращают результат как [L*NFeature] или как [L]
            => Сравнивать нужно y_pred.shape[1] и y_batch.shape[1]

            """
            if y_pred.shape[1] == y_batch.shape[1]: 
                y_batch = y_batch[:, :, 0]     # y_batch = flat(y_batch) для предсказаия нескольких величин
            else:
                y_batch = torch.flatten(y_batch, start_dim = 1)
            loss = criterion(y_pred, y_batch) 
            epoch_loss.append(loss.item())

            optimizer.zero_grad()       # Важно! Очищаем градиенты
            loss.backward()             # Вычисляем новые градиенты
            optimizer.step()            # Оптимизация

        epoch_val_loss = []
        model.eval()                   # Перешли в режим оценки
        with torch.no_grad():
            for x_batch, y_batch in val_dataloader: # Одна эпоха (пакетами)
                if y_pred.shape[1] == y_batch.shape[1]: 
                    y_batch = y_batch[:, :, 0]     # y_batch = flat(y_batch) для предсказаия нескольких величин
                else:
                    y_batch = torch.flatten(y_batch, start_dim = 1)
                y_pred = model(x_batch)     # Предсказание по пакету
                loss = criterion(y_pred, y_batch) 
                epoch_val_loss.append(loss.item())

        mean_val_loss = np.mean(epoch_val_loss)
        print(f"  {i+1:3} \t {np.mean(epoch_loss):7.5f}\t{np.mean(epoch_val_loss):7.5f}")
        if best_epoch is None or best_loss > mean_val_loss:
            the_best = copy.deepcopy(model.state_dict())
            best_loss = mean_val_loss
            best_epoch = i
            no_learning = 0
        else:
            no_learning += 1
            if no_learning >= n_stop:
                break

    print('\n', str(model).split('(')[0].strip(), "num features =", model.input_size)
    print(f"Optimizer {str(optimizer).split('(')[0].strip()}, lr = {optimizer.param_groups[0]['lr']}")

    return the_best, best_loss, best_epoch

def show_samples(model: nn.Module, X, y, scale, cfg):
    # Индексы в датасете последовательности, с которых начинать предсказания
    criterion = nn.L1Loss()
    model.eval()
    with torch.no_grad():
        preds = model(X).detach()
    if preds.shape[0] != y.shape[0]: 
        print(f"Sample mean error ={scale*criterion(preds, y.flatten()).item(): 0.3f}")
        preds = preds.reshape(y.shape)
    elif len(y.shape)>1:
        print(f"Sample mean error ={scale*criterion(preds, y[:, 0]).item(): 0.3f}")
    else:
        print(f"Sample mean error ={scale*criterion(preds, y).item(): 0.3f}")

    if len(y.shape)>1:
        y = y[:, 0]
    if len(preds.shape)>1:
        preds = preds[:, 0]

    fig = plt.figure(figsize=(7, 4))
    ax = fig.add_axes([0.15, 0.15, 0.82, 0.8])
    ax.plot(np.arange(cfg.input_len), scale*X[:,0], 'b-', label='Input')
    if len(y) > 1:
        ax.plot(cfg.input_len+np.arange(cfg.n_predict), scale*y, 'r-', label='Expected')
    else:
        ax.plot(cfg.input_len+np.arange(cfg.n_predict), scale*y, 'r.', label='Expected')
    ax.plot(cfg.input_len+np.arange(cfg.n_predict), scale*preds, 'c.', label='Predicted')

    plt.legend()
    plt.show()
