# Запустим проект

Вывод:
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.71314	0.38470
    ...
     100 	 0.11213	0.14457

 LSTMModel num features = 2
 Optimizer Adam, lr = 0.002
 best epoch 95 loss 0.14346
 Sample mean error = 6.396

 Basic prediction MSE:[3.32079323 4.52070582 5.04086516]
 Best RNN prediction MSE:[2.47111151 3.36952985 3.82769036]
 Error Improvement:[0.84968172 1.15117597 1.2131748 ]
```
![img.png](img.png)

В целом модель распознаёть колебания, но предсказывает не прям супер

Поменяем Кол-во признаков для обучения. Сначала рассмотрим кореляции между различными признаками.
```python
    # #Блок 3. Матрица корреляций признаков
    import seaborn as sns
    import matplotlib.pyplot as plt
    corr = t_df.corr()
    plt.figure(figsize=(14,9))
    sns.heatmap(corr, annot=True, cmap='coolwarm')
    plt.show()
    exit()
```
![img_1.png](img_1.png)
  
Если использовать наиболее кореллирующие признаки, то это не даст ничего модели существенного. Так как она можно сказать упрощенно,
будет получать один признак два раза просто. При этом надо использовать признаки, кореллирующие с температурой, тк её мы и пытаемся найти.
  
По таблице видно, что очень сильная корелляция между T и CondensPoint, а также не такая сильная,но всё же существенная между
T и Humidity.
  
  
Если уменьшить количество признаков до 1, то выйдет вот такой результат
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.79434	0.43618
    ...
    116 	 0.12440	0.14130

 LSTMModel num features = 1
Optimizer Adam, lr = 0.002
best epoch 111 loss 0.14123
Sample mean error = 1.583

Basic prediction MSE:[3.34536141 4.56022657 5.04667212]
Best RNN prediction MSE:[2.22897397 3.18799471 3.60545778]
Error Improvement:[1.11638744 1.37223186 1.44121435]
```
![img_2.png](img_2.png)

Как ни странно результат лучше  
Теперь попробуем увеличить число признаков до 4
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.62885	0.32790
    ...
       88 	 0.10784	0.13517

 LSTMModel num features = 4
Optimizer Adam, lr = 0.002
best epoch 83 loss 0.13496
Sample mean error = 1.270

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.79103316 3.63261884 4.0415272 ]
Error Improvement:[0.52967006 0.79657092 0.94795994]
```
![img_3.png](img_3.png)
По числам всё более гладко, будто, но по графику результат не очень.  
Теперь попробуем 10 признаков
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.62503	0.31460
    ...
     37 	 0.08968	0.12081

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 32 loss 0.12013
Sample mean error = 1.286

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.61679075 3.52688047 4.0271536 ]
Error Improvement:[0.70391248 0.90230929 0.96233354]
```
![img_4.png](img_4.png)

В целом лучшее, не считая того, что под конец оно продолжает идти вниз, а не вверх/
  
  
Поиграемся с длиной входной последовательности, от 3 дней до 2 недель.
  
3 Дня:
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.69084	0.38999
    ...
   47 	 0.10640	0.14715

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 42 loss 0.14705
Sample mean error = 1.697
```
![img_5.png](img_5.png)

5 дней:
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.65359	0.35763
    ...
    63 	 0.09228	0.13886

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 58 loss 0.13874
Sample mean error = 3.250

```
![img_6.png](img_6.png)

7 дней:
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.63873	0.34527
    ...
    54 	 0.08995	0.12928

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 49 loss 0.12897
Sample mean error = 3.549

```
![img_7.png](img_7.png)

14 дней:
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.63045	0.33312
    ...
   71 	 0.07803	0.12265

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 66 loss 0.12229
Sample mean error = 1.807

Basic prediction MSE:[3.34808719 4.48102637 5.05479577]
Best RNN prediction MSE:[2.87118882 3.73934907 4.27325266]
Error Improvement:[0.47689836 0.7416773  0.78154311]

```
![img_8.png](img_8.png)
Видно, что то модель очень слабо справляется на малом размере входных данных

Поиграемся теперь с рзамером скрытого слоя
при размер равном 4
```
Reproducible runs

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.96645	0.89446
    ...
    199 	 0.13097	0.15973

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 194 loss 0.15965
Sample mean error = 1.050

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[3.3385064  3.78632111 4.08368624]
Error Improvement:[-0.01780318  0.64286864  0.9058009 ]
```
![img_9.png](img_9.png)

при размер равном 8
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.92315	0.75431
      394 	 0.08307	0.12130

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 389 loss 0.12125
Sample mean error = 1.294

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.88680871 3.78540698 4.27316206]
Error Improvement:[0.43389451 0.64378277 0.71632508]
```
![img_10.png](img_10.png)

при размер равном 16
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.62503	0.31460
    ...
    37 	 0.08968	0.12081

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 32 loss 0.12013
Sample mean error = 1.286

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.61679075 3.52688047 4.0271536 ]
Error Improvement:[0.70391248 0.90230929 0.96233354]
```
![img_11.png](img_11.png)

при размер равном 32
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.55069	0.25336
    ...
   64 	 0.04792	0.10121

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 59 loss 0.10037
Sample mean error = 1.302

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.86899882 3.92261584 4.42928616]
Error Improvement:[0.4517044  0.50657392 0.56020098]

Process finished with exit code 0
```
![img_12.png](img_12.png)

при размер равном 64
```

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.39456	0.21878
    ...
   51 	 0.03109	0.08974

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 46 loss 0.08695
Sample mean error = 0.980

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[3.07738952 4.12024632 4.59641081]
Error Improvement:[0.2433137  0.30894343 0.39307633]

Process finished with exit code 0
```
![img_13.png](img_13.png)

Лучших результатов по числам достигает модель при размере скрытого слоя
в 64, но по графику лучше всего выглядит при размере в 32. Столько и оставим

Изменим n_predict до 4
```
Reproducible runs

Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.48101	0.19284
    ...
   28 	 0.04281	0.06018

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 23 loss 0.05925
Sample mean error = 2.097

Basic prediction MSE:[3.31752507]
Best RNN prediction MSE:[2.58495277]
Error Improvement:[0.73257231] 
```
![img_14.png](img_14.png)
Конечно же качество предсказаний увеличилось! Так как предсказывать надо теперь не так много

Увеличим количество слоев до 2ух.
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.55069	0.25336
    ...
    64 	 0.04792	0.10121

 LSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 59 loss 0.10037
Sample mean error = 1.302

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.86899882 3.92261584 4.42928616]
Error Improvement:[0.4517044  0.50657392 0.56020098]
```
Буквально ничего не изменилось

Теперь попробуем разные модели, до этого использовали LSTM  
Теперь попробуем RNN
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.40929	0.21219
    ...
    46 	 0.09518	0.12640

 RNNModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 41 loss 0.12536
Sample mean error = 1.334

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.71104388 3.58035097 3.96683534]
Error Improvement:[0.60965934 0.84883878 1.0226518 ]
```
![img_15.png](img_15.png)
Ну такое

Теперь попробуем GRUModel
```
    
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.49363	0.23322
    ...
    46 	 0.06438	0.11367

 GRUModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 41 loss 0.11259
Sample mean error = 1.317

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[2.73206943 3.85614269 4.40374969]
Error Improvement:[0.58863379 0.57304706 0.58573745]
```
Не так плохо, но хуже ЛСТМ, что ожидаемо
![img_16.png](img_16.png)

И теперь SmartLSTMModel
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.91653	0.91998
    ...
    87 	 0.44953	0.63127

 SmartLSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 82 loss 0.62898
Sample mean error = 6.023

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[3.04876023 3.72016364 4.1307674 ]
Error Improvement:[0.27194299 0.70902611 0.85871974]
```
![img_17.png](img_17.png)
По картинке не так плохо. По числам в целом также всё получше.

Перейдём к индивидуальному заданию
```
Известно, что  для увеличения точности прогноза нужно устранить  нестационарности ряда.
a. Исследуйте нестационарности температуры. Попробуйте устранить сезонную 
(годовую) нестационарность. Предположите, что сезонные колебания температуры 
имеют вид A*sin(t-B), где t – время в радианах (2* - год) + случайные колебания.  
Тогда, если подобрать соответствующие A и B, то сезонность должна уменьшиться! 
Как можно численно оценить сезонность?  
Наиболее длинный фрагмент данных в Wthr17-08-24_22-07-06 – 7111 строк, т.е. 
~1777 дней или 4.8 года. Попробуйте устранить годовую сезонность в нем! Используйте 
инструменты, которые вам удобнее (возможный кандидат Excel). 
Опишите и объясните результат!  
Другой вариант устранения сезонности – использование разности между соседними 
значениями данных.  
b. Приведите данные по температуре к разностям. Проанализируйте поведение 
разностей! Что произошло с нестационарностями. Приведите соответствующую 
численную характеристику. 
Сделайте прогноз разностей температур на 24-72 часа вперед. Опишите результат! 
Удобнее всего в датасете хранить и разность, и температуру.  
Как от разностей перейти к прогнозу температуры? Начальное значение должно 
быть среди признаков в датасете! 
Что стало с итоговой ошибкой?
```
Cначала посмотрим графически
```python
def plot_temperature_on_time(csv_filename):
    df = pd.read_csv(csv_filename)

    df['Date'] = pd.to_datetime(df['Time'], unit='s')  # Предполагаем, что Time в секундах с 1970-01-01

    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['T'], label='Температура (T)', color='blue')
    plt.xlabel('Дата и время')
    plt.ylabel('Температура (°C)')
    plt.title('График температуры от времени')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

plot_temperature_on_time('data/csv/Wthr17-08-24_22-07-06.csv')
```
![img_18.png](img_18.png)
  
Видно, что нестацианарность есть.  
Сделае отдельный датасет, где будет убрана сезонная нестационарность.  
Сделаем функцию находящую A, B, C для функции синусоиды, пародирующей годовую нестационнарность.  
```python
def ABC(csv_filename):
    df = pd.read_csv(csv_filename)

    period = 365.25 * 24 * 3600

    min_time = df['Time'].min()
    t = 2 * np.pi * (df['Time'] - min_time) / period

    T = df['T'].values

    def model(t, A, B, C):
        return C + A * np.sin(t - B)

    initial_guess = [10, 0, np.mean(T)]

    popt, pcov = curve_fit(model, t, T, p0=initial_guess)

    A, B, C = popt
    return A, B, C
```
Типа построим график этой синусоиды вместе с графиком темепратуры с датасета
```python
def plot(A, B, C, csv_filename):
    df = pd.read_csv(csv_filename)

    period = 365.25 * 24 * 3600  # примерно 31557600 секунд

    min_time = df['Time'].min()
    t = 2 * np.pi * (df['Time'] - min_time) / period

    real_T = df['T'].values

    model_T = C + A * np.sin(t - B)

    df['Date'] = pd.to_datetime(df['Time'], unit='s')

    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], real_T, label='Реальная температура (T)', color='blue', alpha=0.7)
    plt.plot(df['Date'], model_T, label='Модель: C + A * sin(t - B)', color='red', linewidth=2)
    plt.xlabel('Дата и время')
    plt.ylabel('Температура (°C)')
    plt.title('Сравнение реальной температуры и модельной синусоиды')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

A, B, C = ABC('data/csv/Wthr17-08-24_22-07-06.csv')
plot(A, B, C, 'data/csv/Wthr17-08-24_22-07-06.csv')
```
![img_19.png](img_19.png)
Идеально  
  
Теперь создадим новый датасет, где избавимся от сезонной нестационарности
```python
def create_deseasonalized_csv(input_filename, output_filename, A, B, C):
    df = pd.read_csv(input_filename)

    period = 365.25 * 24 * 3600  # примерно 31557600 секунд

    min_time = df['Time'].min()
    t = 2 * np.pi * (df['Time'] - min_time) / period

    seasonal = A * np.sin(t - B) - C

    df['T'] = df['T'] - seasonal

    df.to_csv(output_filename, index=False)
    print(f"Новый CSV сохранён как {output_filename}")
```
И выведем его на график
![img_20.png](img_20.png)
  
  
В целом хорошо.
```
Другой вариант устранения сезонности – использование разности между соседними 
значениями данных.  
b. Приведите данные по температуре к разностям. Проанализируйте поведение 
разностей! Что произошло с нестационарностями. Приведите соответствующую 
численную характеристику. 
Сделайте прогноз разностей температур на 24-72 часа вперед. Опишите результат! 
Удобнее всего в датасете хранить и разность, и температуру.  
Как от разностей перейти к прогнозу температуры? Начальное значение должно 
быть среди признаков в датасете! 
Что стало с итоговой ошибкой?
```

Сделаем отдельный датасет со столбцом разности температур.
```python
def add_temp_diff(input_csv, output_csv):
    df = pd.read_csv(input_csv)

    # Считаем разницу с предыдущим значением
    df['TempDiff'] = df['T'].diff()

    # 0 in first row
    df['TempDiff'] = df['TempDiff'].fillna(0)

    # Сохраняем, если указано

    df.to_csv(output_csv, index=False)

    return df
```
И выведем на график разницу темепратур от времени
```
def plot_temperature_on_time(csv_filename):
    df = pd.read_csv(csv_filename)

    df['Date'] = pd.to_datetime(df['Time'], unit='s')  # Предполагаем, что Time в секундах с 1970-01-01

    plt.figure(figsize=(12, 6))
    plt.plot(df['Date'], df['TempDiff'], label='Изменение Температуры (T)', color='blue')
    plt.xlabel('Дата и время')
    plt.ylabel('Разница Температура (°C)')
    plt.title('График Изменения температуры от времени')
    plt.xticks(rotation=45)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()
```
![img_21.png](img_21.png)

Ужас. Нестационнарность осталось в каком то смысле, только теперь это похоже на шум.  
Честно, не знаю, что с этим делать даже.
Поэтому проведу исследование на десезонных прогнозах  
Что было до этого:
```
Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.91653	0.91998
    ...
    87 	 0.44953	0.63127

 SmartLSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 82 loss 0.62898
Sample mean error = 6.023

Basic prediction MSE:[3.32070322 4.42918975 4.98948714]
Best RNN prediction MSE:[3.04876023 3.72016364 4.1307674 ]
Error Improvement:[0.27194299 0.70902611 0.85871974]
```
Что тепреь:
```
    Train 500 epoches
 Epoch	 Train_loss	Val_loss
    1 	 0.95577	0.98795
    ...
    62 	 0.50563	0.67768

 SmartLSTMModel num features = 10
Optimizer Adam, lr = 0.002
best epoch 57 loss 0.67388
Sample mean error = 3.073

Basic prediction MSE:[3.32118414 4.42536055 4.98035483]
Best RNN prediction MSE:[2.84336583 3.78294218 4.2533615 ]
Error Improvement:[0.47781831 0.64241838 0.72699334]

```

![img_22.png](img_22.png)
В целом не сказать, что стало сильно лучше, оДнако Еррор импрувмент на 1 дне неплохо вырос, но  потом упал.
По графику неплохо до 3 дня