#импорт библиотек
import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime
import os
import config

#функция загрузки данных
def load_data():
    #работает, пока работает интернет
    try:
        folder_path = os.path.join('data', 'raw')
        file_path = os.path.join(folder_path, f"{config.TICKER}.csv")
        #загрузка при отсутствии данных в папке
        if not os.path.exists(file_path):
            data = yf.download(
                tickers=config.TICKER,
                start=config.START_DATE,
                end=config.END_DATE,
                progress=False,
                auto_adjust=False,
                threads=False,
                ignore_tz=True
            )
            if data.empty:
                print("данные не загрузились")
                return None
            data.columns = data.columns.get_level_values(0)
            os.makedirs(folder_path, exist_ok=True)
            data.to_csv(file_path)
            #загрузка при готовых данных в папке
        else:
            files = os.listdir(folder_path)
            first_file = files[-1]
            file_path = os.path.join(folder_path, first_file)
            data = pd.read_csv(file_path, index_col=0, parse_dates=True)
        print(f"загружено {len(data)} строк")
        return data
    #ошибка интернета
    except Exception as e:
        print(f"проблемы с интернетом {e}")
        return None

#подготовка данных
def prepare_data(data):
    df = data.copy()
    df.columns = df.columns.get_level_values(0)
    #среднее скользящее
    df['return_t1'] = df['Close'].shift(-1) / df['Close'] - 1
    df['volume_ma'] = df['Volume'].rolling(window=config.LOOKBACK, min_periods=1).mean()
    #проверка на аномальность
    df['is_anomaly'] = df['Volume'] < (df['volume_ma'] * config.VOLUME_THRESHOLD)
    df['signal'] = df['is_anomaly'].astype(int)
    df = df.dropna(subset=['return_t1'])
    return df

#статистическая проверка
def test_hypothesis(df):
    #разбиение на группы
    group_a = df[df['is_anomaly'] == True]['return_t1'].dropna()
    group_b = df[df['is_anomaly'] == False]['return_t1'].dropna()
    #получение данных
    t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=False)
    pvaa = p_value < config.ALPHA
    mean_anomaly = group_a.mean()
    mean_normal = group_b.mean()
    diff = mean_anomaly - mean_normal
    #вывод и возврат данных
    print(f"средняя доходность аномальной {mean_anomaly} и нормальной {mean_normal}")
    print(f"разница {diff}")
    print(p_value)
    print(f"вердикт: {"статистически значимо" if pvaa else "статистически незначимо"}")
    return {
        'mean_anomaly': mean_anomaly,
        'mean_normal': mean_normal,
        'difference': diff,
        'p_value': p_value,
        'is_significant': pvaa,
        'interpretation': (
            f"P-value = {p_value:.5f} | "
            f"{'ЗНАЧИМО' if pvaa else 'НЕ ЗНАЧИМО'} | "
            f"Разница = {diff:.4%} | "
            f"Аномалий: {len(group_a)}"
        )
    }
#расчет эффективности
def backtest(data):
    df = data.copy()
    #подсчет значений
    df['strategy_return'] = df['signal'] * df['return_t1']
    df['equity_curve'] = (1 + df['strategy_return']).cumprod()
    sharpe = np.sqrt(252) * (df['strategy_return'].mean() / df['strategy_return'].std())
    drawdown = (df['equity_curve'].expanding().max() - df['equity_curve']) / df['equity_curve'].expanding().max()
    max_drawdown = drawdown.max()
    signalsum = df['signal'].sum()
    #вывод и возврат значений
    print("доходность стратегии", df['strategy_return'])
    print("кумулятивная доходность", df['equity_curve'])
    print("годовой шарп ратио", sharpe)
    print("максимальная просадка", max_drawdown)
    print("количество сделок", signalsum)
    return df

#визуализация
def create_plots(df):
    #первый график
    fig, (ax1, ax2) = plt.subplots(nrows=2, ncols=1, figsize=(14, 10))
    ax1.plot(df.index, df['Close'], color='blue')
    ax1.set_title('верхний график цены')
    ax1.set_ylabel('цена')
    anomaly_dates = df[df['is_anomaly'] == True].index
    anomaly_prices = df.loc[anomaly_dates, 'Close']
    ax1.scatter(anomaly_dates, anomaly_prices, color='red', s=30, label='Аномальный объём', zorder=5)
    ax2.plot(df.index, df['volume_ma'], color='blue')
    ax2.set_title('нижний график объема')
    ax2.set_ylabel('объем')
    ax2.set_xlabel('время')
    ax2.bar(df.index, df['Volume'], color='red', alpha=0.7)
    porog = df['Volume'].mean() * config.VOLUME_THRESHOLD
    ax2.axhline(y=porog, color='red', label='порог')
    plt.tight_layout()
    plt.savefig('reports/figures/priceav.png', dpi=300)
    plt.close()
    #вторая график
    sns.boxplot(data=df, x='is_anomaly', y='return_t1')
    plt.axhline(y=0, color='red')
    plt.tight_layout()
    plt.savefig('reports/figures/profitability.png', dpi=300)
    plt.close()
    #третий график
    plt.plot(df.index, df['equity_curve'], color='blue')
    plt.title("кривая капитала")
    plt.xlabel("время")
    plt.ylabel("кумулятивная доходность")
    plt.axhline(y=1, color='red')
    plt.tight_layout()
    plt.savefig('reports/figures/cumret.png', dpi=300)
    return True

#сборка пазла
def main():
    print("запуск исследования")
    df = load_data()
    if df is not None:
        data = prepare_data(df)
        test1 = test_hypothesis(data)
        test2 = backtest(data)
        create_plots(test2)
        print("исследование завершено! результаты в папке reports/")
        print(df, data, test1, test2)
    else:
        print("данные не загружены!")

#вызов главной функции
if __name__ == "__main__":
    main()