
import numpy as np
import matplotlib.pyplot as plt


# 1. 绘制净值曲线
def plot_nav(nav):

    plt.figure(figsize=(10, 5))

    plt.plot(nav, label="Portfolio NAV")

    plt.title("Portfolio NAV")
    plt.xlabel("Trading Days")
    plt.ylabel("NAV")

    plt.legend()
    plt.grid(True)

    plt.show()


# 2. 绘制回撤曲线
def plot_drawdown(nav):

    nav = np.asarray(nav, dtype=float)

    peak = np.maximum.accumulate(nav)

    drawdown = (nav - peak) / peak

    plt.figure(figsize=(10, 5))

    plt.plot(drawdown, label="Drawdown")

    plt.title("Portfolio Drawdown")
    plt.xlabel("Trading Days")
    plt.ylabel("Drawdown")

    plt.legend()
    plt.grid(True)

    plt.show()


# 3. 绘制收益率分布
def plot_return_distribution(returns):

    plt.figure(figsize=(10, 5))

    plt.hist(
        returns,
        bins=20,
        edgecolor="black"
    )

    plt.title("Return Distribution")
    plt.xlabel("Daily Returns")
    plt.ylabel("Frequency")

    plt.grid(True)

    plt.show()


# 4. 绘制相关性热力图
def plot_correlation(df):

    correlation = df.corr(numeric_only=True)

    plt.figure(figsize=(8, 6))

    plt.imshow(
        correlation,
        cmap="coolwarm",
        interpolation="nearest"
    )

    plt.colorbar()

    plt.xticks(
        range(len(correlation.columns)),
        correlation.columns,
        rotation=45
    )

    plt.yticks(
        range(len(correlation.columns)),
        correlation.columns
    )

    plt.title("Correlation Matrix")

    plt.tight_layout()

    plt.show()
