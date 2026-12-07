
import numpy as np


# 1. 计算净值
def calculate_nav(returns):
    # 1. 将输入转换为 NumPy 数组
    returns = np.asarray(returns, dtype=float)

    # 2. 检查收益率是否为一维数组
    if returns.ndim != 1:
        raise ValueError("收益率必须是一维数组")

    # 3. 检查是否包含缺失值或无穷大
    if not np.isfinite(returns).all():
        raise ValueError("收益率不能包含缺失值或无穷大")

    # 4. 检查收益率是否小于 -100%
    if np.any(returns < -1):
        raise ValueError("收益率不能小于-100%")

    # 5. 计算净值
    growth = 1 + returns
    nav = np.concatenate(([1.0], np.cumprod(growth)))

    return nav


# 2. 计算累计收益率
def calculate_total_return(returns):
    nav = calculate_nav(returns)

    total_return = nav[-1] - 1

    return total_return


# 3. 计算最大回撤
def calculate_max_drawdown(nav):
    nav = np.asarray(nav, dtype=float)

    # 1. 检查输入维度
    if nav.ndim != 1:
        raise ValueError("净值必须是一维数组")

    # 2. 检查空数组
    if len(nav) == 0:
        raise ValueError("净值序列不能为空")

    # 3. 检查缺失值和无穷大
    if not np.isfinite(nav).all():
        raise ValueError("净值不能包含缺失值或无穷大")

    # 4. 检查净值是否大于零
    if np.any(nav <= 0):
        raise ValueError("净值必须大于零")

    # 5. 计算最大回撤
    peak = np.maximum.accumulate(nav)
    drawdown = (nav - peak) / peak
    max_drawdown = -np.min(drawdown)

    return max_drawdown


# 4. 计算夏普比率
def calculate_sharpe_ratio(
    portfolio_returns,
    annual_rf=0.02,
    periods_per_year=252
):
    portfolio_returns = np.asarray(
        portfolio_returns, dtype=float
    )

    # 1. 检查维度
    if portfolio_returns.ndim != 1:
        raise ValueError("收益率必须是一维数组")

    # 2. 检查数据长度
    if len(portfolio_returns) < 2:
        raise ValueError("至少需要两个收益率数据")

    # 3. 检查非有限数值
    if not np.isfinite(portfolio_returns).all():
        raise ValueError("收益率不能包含缺失值或无穷大")

    # 4. 检查收益率是否合法
    if np.any(portfolio_returns < -1):
        raise ValueError("收益率不能小于-100%")

    # 5. 检查年化周期
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("年周期数必须是正数")

    # 6. 检查无风险利率
    if not np.isfinite(annual_rf) or annual_rf <= -1:
        raise ValueError("年化无风险利率必须大于-100%")

    # 7. 计算周期无风险利率
    period_rf = (
        (1 + annual_rf) ** (1 / periods_per_year) - 1
    )

    # 8. 计算超额收益率
    excess_returns = portfolio_returns - period_rf
    mean_excess_return = np.mean(excess_returns)

    # 9. 计算收益率标准差
    period_volatility = np.std(
        portfolio_returns, ddof=1
    )

    if period_volatility == 0:
        raise ValueError("收益率标准差为0，无法计算夏普比率")

    # 10. 计算夏普比率
    sharpe_ratio = (
        mean_excess_return / period_volatility
    ) * np.sqrt(periods_per_year)

    return sharpe_ratio


# 5. 计算年化波动率
def calculate_volatility(
    returns,
    periods_per_year=252
):
    returns = np.asarray(returns, dtype=float)

    # 1. 检查是否为一维数组
    if returns.ndim != 1:
        raise ValueError("收益率必须是一维数组")

    # 2. 至少需要两个收益率数据
    if len(returns) < 2:
        raise ValueError("至少需要两个收益率数据")

    # 3. 检查缺失值和无穷大
    if not np.isfinite(returns).all():
        raise ValueError("收益率不能包含缺失值或无穷大")

    # 4. 检查年化周期参数
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("年化周期必须是正数")

    # 5. 计算年化波动率
    daily_volatility = np.std(returns, ddof=1)

    annual_volatility = (
        daily_volatility * np.sqrt(periods_per_year)
    )

    return annual_volatility


# 6. 计算年化收益率
def calculate_annual_return(
    returns,
    periods_per_year=252
):
    returns = np.asarray(returns, dtype=float)

    # 1. 检查维度
    if returns.ndim != 1:
        raise ValueError("收益率必须是一维数组")

    # 2. 检查数据长度
    if len(returns) == 0:
        raise ValueError("收益率序列不能为空")

    # 3. 检查非有限数值
    if not np.isfinite(returns).all():
        raise ValueError("收益率不能包含缺失值或无穷大")

    # 4. 检查收益率是否小于 -100%
    if np.any(returns < -1):
        raise ValueError("收益率不能小于-100%")

    # 5. 检查年化周期
    if not np.isfinite(periods_per_year) or periods_per_year <= 0:
        raise ValueError("年化周期必须是正数")

    # 6. 计算年化收益率
    nav = calculate_nav(returns)
    total_return = nav[-1] - 1
    n = len(returns)

    annual_return = (
        (1 + total_return) ** (periods_per_year / n) - 1
    )

    return annual_return


# 7. 综合金融分析引擎
# 7. 综合金融分析引擎
def analyze_portfolio(
    returns,
    annual_rf=0.02,
    periods_per_year=252
):
    returns = np.asarray(returns, dtype=float)

    # 1. 输入校验
    if returns.ndim != 1:
        raise ValueError("收益率必须是一维数组")

    if len(returns) < 2:
        raise ValueError("至少需要两个收益率数据")

    if not np.isfinite(returns).all():
        raise ValueError("收益率包含缺失值或无穷大")

    if np.any(returns <= -1):
        raise ValueError("收益率不能小于或等于-100%")

    # 2. 计算各项指标
    nav = calculate_nav(returns)

    total_return = nav[-1] - 1

    max_drawdown = calculate_max_drawdown(nav)

    sharpe_ratio = calculate_sharpe_ratio(
        returns,
        annual_rf=annual_rf,
        periods_per_year=periods_per_year
    )

    annual_volatility = calculate_volatility(
        returns,
        periods_per_year=periods_per_year
    )

    annual_return = calculate_annual_return(
        returns,
        periods_per_year=periods_per_year
    )

    # 3. 汇总结果
    result = {
        "nav": nav,
        "total_return": total_return,
        "max_drawdown": max_drawdown,
        "sharpe_ratio": sharpe_ratio,
        "annual_volatility": annual_volatility,
        "annual_return": annual_return
    }

    return result
