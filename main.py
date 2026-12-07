
from pathlib import Path

# ==============================
# 1. 导入项目模块
# ==============================

from database import (
    create_table,
    import_csv_to_db,
    get_stock_data
)

from analysis import analyze_portfolio

from visualization import (
    plot_nav,
    plot_drawdown,
    plot_return_distribution
)


# ==============================
# 2. 设置项目路径
# ==============================

# 获取 main.py 所在的文件夹
BASE_DIR = Path(__file__).resolve().parent

# CSV 文件路径
CSV_PATH = BASE_DIR / "data" / "stock_prices.csv"


# ==============================
# 3. 从数据库分析股票
# ==============================

def analyze_stock_from_db(symbol):

    # 从数据库读取股票数据
    df = get_stock_data(symbol)

    # 检查数据是否为空
    if df.empty:
        raise ValueError(f"没有查询到 {symbol} 的股票数据")

    # 获取收盘价
    close_prices = df["close"]

    # 计算每日收益率
    returns = close_prices.pct_change().dropna()

    # 检查收益率数据
    if len(returns) < 2:
        raise ValueError("有效收益率数据不足，至少需要三个收盘价")

    # 调用金融分析引擎
    result = analyze_portfolio(returns)

    return result, returns


# ==============================
# 4. 输出分析结果
# ==============================

def print_analysis_result(result):

    print("\n========== 金融分析结果 ==========")

    print(
        f"累计收益率：{result['total_return']:.2%}"
    )

    print(
        f"年化收益率：{result['annual_return']:.2%}"
    )

    print(
        f"最大回撤：{result['max_drawdown']:.2%}"
    )

    print(
        f"年化波动率：{result['annual_volatility']:.2%}"
    )

    print(
        f"夏普比率：{result['sharpe_ratio']:.4f}"
    )

    print("==================================")


# ==============================
# 5. 项目主程序
# ==============================

def main():

    print("========== 金融数据分析系统 ==========")

    # 第一步：检查 CSV 文件是否存在
    print("\n正在检查 CSV 文件...")

    print("CSV 文件路径：", CSV_PATH)

    if not CSV_PATH.exists():
        raise FileNotFoundError(
            f"找不到 CSV 文件：{CSV_PATH}"
        )

    print("CSV 文件检查通过！")

    # 第二步：创建数据库表
    print("\n正在初始化数据库...")

    create_table()

    print("数据库初始化完成！")

    # 第三步：导入 CSV 数据
    print("\n正在导入股票数据...")

    import_csv_to_db(CSV_PATH)

    print("股票数据导入完成！")

    # 第四步：分析股票
    symbol = "AAPL"

    print(f"\n正在分析股票：{symbol}")

    result, returns = analyze_stock_from_db(symbol)

    # 第五步：输出分析结果
    print_analysis_result(result)

    # 第六步：绘制净值曲线
    print("\n正在绘制净值曲线...")

    plot_nav(result["nav"])

    # 第七步：绘制回撤曲线
    print("\n正在绘制回撤曲线...")

    plot_drawdown(result["nav"])

    # 第八步：绘制收益率分布
    print("\n正在绘制收益率分布...")

    plot_return_distribution(returns)

    print("\n========== 项目运行完成 ==========")


# ==============================
# 6. 程序入口
# ==============================

if __name__ == "__main__":
    main()
