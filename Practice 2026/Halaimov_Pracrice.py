# -*- coding: utf-8 -*-
# Учебная практика. Проект SimpleAnalysis.
# Халаимов С.С., группа о.ИВДтс 30.1/Б5-25

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from decimal import Decimal, ROUND_HALF_UP


def run_tests(data):

    assert len(data) == 1000, "Ошибка: количество элементов не равно 1000"
    print("Тест 1 пройден: количество элементов")

    assert np.issubdtype(data.dtype, np.integer), (
        "Ошибка: данные не являются целыми числами"
    )
    print("Тест 2 пройден: тип данных")

    assert np.all(data >= -10000) and np.all(data <= 10000), (
        "Ошибка: обнаружены значения за пределами диапазона"
    )
    print("Тест 3 пройден: диапазон значений")

    assert not pd.isna(data).any(), "Ошибка: обнаружены пропущенные значения"
    print("Тест 4 пройден: отсутствие пропусков")

    test_series = pd.Series(data)
    assert test_series.min() == np.min(data)
    assert test_series.max() == np.max(data)
    assert test_series.sum() == np.sum(data)
    print("Тест 5 пройден: статистические характеристики")

    mean_value = np.mean(data)
    std_numpy = np.std(data, ddof=0)
    std_manual = math.sqrt(sum((x - mean_value) ** 2 for x in data) / len(data))
    assert math.isclose(std_numpy, std_manual, rel_tol=1e-9)
    print("Тест 6 пройден: стандартное отклонение")

    sorted_up = np.sort(data)
    sorted_down = np.sort(data)[::-1]

    assert np.all(sorted_up[:-1] <= sorted_up[1:])
    assert np.all(sorted_down[:-1] >= sorted_down[1:])
    print("Тест 7 пройден: сортировка")


np.random.seed(42)
raw_data = np.random.randint(-10000, 10001, size=1000)
run_tests(raw_data)
series = pd.Series(raw_data, name="values")

# шаг 1 - смотрим, что получилось
print("Всего элементов:", len(series))
print("Первые 10:", series.head(10).tolist())
print("Последние 10:", series.tail(10).tolist())

# шаг 2 - характеристики
print("\nМинимум:", series.min())
print("Максимум:", series.max())
print("Сумма:", series.sum())

# повторы: считаю двумя способами, чтобы сравнить
counts = series.value_counts()
repeat_unique = (counts > 1).sum()
repeat_entries = len(series) - series.nunique()
print("Уникальных значений, которые повторяются:", repeat_unique)
print("Всего повторяющихся вхождений:", repeat_entries)

# СКО: выборочное, генеральное и проверка через math
std_sample = series.std(ddof=1)
std_pop = np.std(series.to_numpy(), ddof=0)
mean_val = series.mean()
var_manual = sum((x - mean_val) ** 2 for x in series) / len(series)
std_manual = math.sqrt(var_manual)

print("\nСКО выборочное:", round(std_sample, 4))
print("СКО генеральное:", round(std_pop, 4))
print("СКО проверка через math:", round(std_manual, 4))
print("Среднее:", round(mean_val, 4))

# шаг 3 - линейный график
plt.figure(figsize=(12, 5))
plt.plot(series.index, series.values, linewidth=0.8, color="steelblue")
plt.title("Линейный график исходного набора данных")
plt.xlabel("Порядковый номер элемента")
plt.ylabel("Значение")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("line_plot_raw.png", dpi=150)
plt.show()


# округление до сотен по математическому правилу (не банковское!)
def round_to_100(x):
    d = Decimal(str(x)) / Decimal("100")
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_UP)) * 100


rounded = series.apply(round_to_100)

# гистограмма по округлённым значениям
plt.figure(figsize=(12, 5))
bin_edges = np.arange(rounded.min(), rounded.max() + 100, 100)
plt.hist(rounded, bins=bin_edges, color="darkorange", edgecolor="black", alpha=0.85)
plt.title("Гистограмма значений, округлённых до сотен (half-up)")
plt.xlabel("Округлённое значение (шаг 100)")
plt.ylabel("Частота")
plt.grid(True, alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("histogram_rounded.png", dpi=150)
plt.show()

print("\nОкруглённые значения от", rounded.min(), "до", rounded.max())

# шаг 4 - DataFrame
df = pd.DataFrame(
    {
        "Исходные значения": series.values,
        "По возрастанию": series.sort_values().values,
        "По убыванию": series.sort_values(ascending=False).values,
    }
)

print("\nРазмер таблицы:", df.shape)
print(df.head(10).to_string())
print("...")
print(df.tail(10).to_string())

# шаг 5 - оба графика на одном plt
plt.figure(figsize=(12, 6))
plt.plot(
    df.index, df["По возрастанию"], label="По возрастанию", color="green", linewidth=1.2
)
plt.plot(df.index, df["По убыванию"], label="По убыванию", color="red", linewidth=1.2)
plt.title("Совместный график отсортированных значений")
plt.xlabel("Порядковый номер элемента")
plt.ylabel("Значение")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("sorted_plots.png", dpi=150)
plt.show()

print(
    "\nГотово. Сохранены файлы: line_plot_raw.png, histogram_rounded.png, sorted_plots.png"
)
