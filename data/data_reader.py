import os
import pandas as pd
import numpy as np
import math

def GetMeanStd(data):
    # Вычисляет и возвращает среднее и стандартное отклонение для массива
    mean=np.zeros(data.shape[1])
    var=np.zeros(data.shape[1])
    for i in range(data.shape[1]):
        mean[i] = np.mean(data[:,i])
        var[i] = np.var(data[:,i])
    std = np.sqrt(var)
    return mean, std

def read_data(train_csv, val_csv, test_csv, cfg):
    """
    - Читает данные из файлов.
    - Изменяет их порядок.
    - Преобразует к numpy.
    - отбирает только нужное количество признаков (как указаноа в cfg)
    - нормализует 
    и 
    возвращает результат

    В закомментированном виде есть блоки для показа корреляций
    и примеров данных
    """
    path = os.path.abspath(os.getcwd())
    dir_path = os.path.dirname(os.path.realpath(__file__))
    train_path = os.path.join(dir_path, 'csv', train_csv)
    t_df = pd.read_csv(train_path, sep = ',', index_col=False)

    val_path = os.path.join(dir_path, 'csv', val_csv)
    v_df = pd.read_csv(val_path, sep = ',', index_col=False)

    test_path = os.path.join(dir_path, 'csv', test_csv)
    tst_df = pd.read_csv(test_path, sep = ',', index_col=False)

    # #Блок 1. Состав csv
    # print(t_df)
    # print(t_df.info())
    # exit()
    # Конструируем признаки. Время в годовой цикл. Начало соответствует 1 янв.
    period = 365.24*3600*24
    t_df['Time'] = t_df['Time'].apply(lambda x: math.sin(2*math.pi*x/period)) 
    v_df['Time'] = v_df['Time'].apply(lambda x: math.sin(2*math.pi*x/period)) 
    tst_df['Time'] = tst_df['Time'].apply(lambda x: math.sin(2*math.pi*x/period)) 

    # Здесь можно преобразовать и ветер из "полярных" координат в декартовы. 

    # Можем менять порядок или исключать колонки, но 'T' должна быть первой!
    cls_order = ['T', 'Time', 'CondensPoint', 'GroundVisibility', 'Humidity', 
                 'AtmPressure', 'WindDir', 'WindSpeed', 'CloudPercent', 'CloudCeiling']

    t_df = t_df.reindex(columns = cls_order)
    v_df = v_df.reindex(columns = cls_order)
    tst_df = tst_df.reindex(columns = cls_order)

    # #Блок 3. Матрица корреляций признаков
    # import seaborn as sns
    # import matplotlib.pyplot as plt
    # corr = t_df.corr()
    # plt.figure(figsize=(14,9))
    # sns.heatmap(corr, annot=True, cmap='coolwarm')
    # plt.show()
    # exit()

    t_np = t_df.to_numpy()
    v_np = v_df.to_numpy()
    tst_np = tst_df.to_numpy()

    # Выбрать признаки. 
    # Нужно оставить столько, сколько указано в config.ini
    train_seq = t_np[:,:cfg.num_features].copy()
    validation_seq = v_np[:,:cfg.num_features].copy()
    test_seq = tst_np[:,:cfg.num_features].copy()

    mean, std = GetMeanStd(t_np[:,:cfg.num_features])

    # Нормализуем данные
    train_seq -= mean[:cfg.num_features]
    train_seq /= std[:cfg.num_features]

    validation_seq -= mean[:cfg.num_features]
    validation_seq /= std[:cfg.num_features]

    test_seq -= mean[:cfg.num_features]
    test_seq /= std[:cfg.num_features]

    # # Блок 2. Покажем начальный фрагмент данных. 
    # import matplotlib.pyplot as plt
    # fig = plt.figure(figsize=(7, 4))
    # ax = fig.add_axes([0.15, 0.15, 0.82, 0.8])
    # L = 365*4
    # ax.plot(np.arange(L),  train_seq[:L,0], 'b-', label='Col 1 (T)')
    # plt.legend()
    # plt.show()
    # exit()

    return train_seq, validation_seq, test_seq, mean, std
