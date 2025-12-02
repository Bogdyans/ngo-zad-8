import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit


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


def create_deseasonalized_csv(input_filename, output_filename, A, B, C):
    df = pd.read_csv(input_filename)

    period = 365.25 * 24 * 3600  # примерно 31557600 секунд

    min_time = df['Time'].min()
    t = 2 * np.pi * (df['Time'] - min_time) / period

    seasonal = A * np.sin(t - B) - C

    df['T'] = df['T'] - seasonal

    df.to_csv(output_filename, index=False)
    print(f"Новый CSV сохранён как {output_filename}")


A, B, C = ABC('data/csv/Wthr17-08-24_22-07-06.csv')
# plot(A, B, C, 'data/csv/Wthr17-08-24_22-07-06.csv')
# create_deseasonalized_csv('data/csv/Wthr17-08-24_22-07-06.csv', 'data/csv/deseasonalized_weather17.csv', A, B, C)
#plot_temperature_on_time('data/csv/Wthr17-08-24_22-07-06.csv')
plot_temperature_on_time('data/csv/deseasonalized_weather17.csv')