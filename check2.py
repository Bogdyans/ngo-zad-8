import pandas as pd
from matplotlib import pyplot as plt


def add_temp_diff(input_csv, output_csv):
    df = pd.read_csv(input_csv)

    # Считаем разницу с предыдущим значением
    df['TempDiff'] = df['T'].diff()

    # 0 in first row
    df['TempDiff'] = df['TempDiff'].fillna(0)

    # Сохраняем, если указано

    df.to_csv(output_csv, index=False)

    return df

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


#df = add_temp_diff('data/csv/Wthr17-08-24_22-07-06.csv', 'data/csv_diff/Wthr17-08-24_22-07-06.csv')
#print(df.head(10))
plot_temperature_on_time('data/csv_diff/Wthr17-08-24_22-07-06.csv')