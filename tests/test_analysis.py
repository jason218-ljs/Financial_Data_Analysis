import pytest
import numpy as np

from analysis import calculate_nav, calculate_total_return, calculate_max_drawdown, calculate_volatility, calculate_annual_return, calculate_sharpe_ratio, analyze_portfolio


# 测试1：基本收益率
def test_calculate_nav_basic():

    # 1. Arrange：准备测试数据
    returns = np.array([0.1, -0.05, 0.2])

    expected_nav = np.array([
        1.0,
        1.1,
        1.045,
        1.254
    ])

    # 2. Act：调用待测试函数
    actual_nav = calculate_nav(returns)

    # 3. Assert：验证结果
    np.testing.assert_allclose(
        actual_nav,
        expected_nav,
        rtol=1e-7,
        atol=1e-9
    )


# 测试2：负收益率
def test_calculate_nav_negative_returns():
    # 1. Arrange：准备测试数据
    returns = np.array([-0.1, -0.2, -0.05])

    expected_nav = np.array([
        1.0,
        0.9,
        0.72,
        0.684
    ])

    # 2. Act：调用待测试函数
    actual_nav = calculate_nav(returns)

    # 3. Assert：验证结果
    np.testing.assert_allclose(
        actual_nav,
        expected_nav,
        rtol=1e-7,
        atol=1e-9
    )


# 测试3：空数组
def test_calculate_nav_empty_returns():
    # 1. Arrange：准备测试数据
    returns = np.array([])
    expected_nav = np.array([1.0])

    # 2. Act：调用待测试函数
    actual_nav = calculate_nav(returns)

    # 3. Assert：验证结果
    np.testing.assert_allclose(
        actual_nav,
        expected_nav,
        rtol=1e-7,
        atol=1e-9
    )


# 测试4：-100%收益率
def test_calculate_nav_total_loss():
    # 1. Arrange：准备测试数据
    returns = np.array([-1.0])

    expected_nav = np.array([
        1.0,
        0.0,
    ])

    # 2. Act：调用待测试函数
    actual_nav = calculate_nav(returns)

    # 3. Assert：验证结果
    np.testing.assert_allclose(
        actual_nav,
        expected_nav,
        rtol=1e-7,
        atol=1e-9
    )


# 测试5：小于-100%的非法收益率
def test_calculate_nav_invalid_returns():
    returns = np.array([-1.2])

    with pytest.raises(ValueError):
        calculate_nav(returns)


def test_calculate_nav_2d_returns():
    returns = np.array([[0.1, 0.2, 0.3]])

    with pytest.raises(ValueError):
        calculate_nav(returns)


def test_calculate_nav_nan():
    returns = np.array([0.1, np.nan, 0.2])

    with pytest.raises(
        ValueError,
        match="收益率不能包含缺失值或无穷大"
    ):
        calculate_nav(returns)


def test_calculate_nav_positive_inf():
    returns = np.array([0.1, np.inf, 0.2])

    with pytest.raises(
        ValueError,
        match="收益率不能包含缺失值或无穷大"
    ):
        calculate_nav(returns)


def test_calculate_nav_negative_inf():
    returns = np.array([0.1, -np.inf, 0.2])

    with pytest.raises(
        ValueError,
        match="收益率不能包含缺失值或无穷大"
    ):
        calculate_nav(returns)


@pytest.mark.parametrize(
    "returns",
    [
        [-1.2],
        [-1.5, 0.1],
        [0.1, -2.0, 0.2]
    ]
)
def test_calculate_nav_invalid_returns(returns):
    returns = np.array(returns)

    with pytest.raises(
        ValueError,
        match="收益率不能小于-100%"
    ):
        calculate_nav(returns)



def test_calculate_total_return_basic():
    returns = np.array([0.1, -0.05, 0.2])

    expected = 0.254

    actual = calculate_total_return(returns)

    assert actual == pytest.approx(expected)


def test_calculate_total_return_negative():
    returns = np.array([-0.1, -0.2])

    expected = -0.28

    actual = calculate_total_return(returns)

    assert actual == pytest.approx(expected)


def test_calculate_total_return_empty():
    returns = np.array([])

    expected = 0.0

    actual = calculate_total_return(returns)

    assert actual == pytest.approx(expected)


def test_calculate_total_return_total_loss():
    returns = np.array([-1.0])

    expected = -1.0

    actual = calculate_total_return(returns)

    assert actual == pytest.approx(expected)


def test_calculate_total_return_invalid():
    returns = np.array([-1.2])

    with pytest.raises(ValueError):
        calculate_total_return(returns)


# 正常最大回撤
def test_calculate_max_drawdown_basic():
    nav = np.array([1.0, 1.2, 1.1, 1.3, 1.04, 1.4])

    expected = 0.2

    actual = calculate_max_drawdown(nav)

    assert actual == pytest.approx(expected)


# 没有回撤
def test_calculate_max_drawdown_no_drawdown():
    nav = np.array([1.0, 1.1, 1.2, 1.3])

    expected = 0.0

    actual = calculate_max_drawdown(nav)

    assert actual == pytest.approx(expected)


# 空数组
def test_calculate_max_drawdown_empty():
    nav = np.array([])

    with pytest.raises(ValueError):
        calculate_max_drawdown(nav)


# 二维数组
def test_calculate_max_drawdown_2d():
    nav = np.array([[1.0, 1.2, 1.1]])

    with pytest.raises(ValueError):
        calculate_max_drawdown(nav)


# 非法净值：零和负数
@pytest.mark.parametrize(
    "nav",
    [
        [1.0, 0.0, 1.2],
        [1.0, -0.5, 1.2]
    ]
)
def test_calculate_max_drawdown_non_positive(nav):
    with pytest.raises(ValueError):
        calculate_max_drawdown(nav)


# 非有限数值
@pytest.mark.parametrize(
    "nav",
    [
        [1.0, np.nan, 1.2],
        [1.0, np.inf, 1.2],
        [1.0, -np.inf, 1.2]
    ]
)
def test_calculate_max_drawdown_non_finite(nav):
    with pytest.raises(ValueError):
        calculate_max_drawdown(nav)


# 正常计算
def test_calculate_volatility_basic():
    returns = np.array([0.01, -0.02, 0.03, -0.01])
    expected = np.std(returns, ddof=1) * np.sqrt(252)

    actual = calculate_volatility(returns)

    assert actual == pytest.approx(expected)


# 自定义年化周期
def test_calculate_volatility_custom_periods():
    returns = np.array([0.01, -0.02, 0.03])
    expected = np.std(returns, ddof=1) * np.sqrt(12)

    actual = calculate_volatility(
        returns,
        periods_per_year=12
    )

    assert actual == pytest.approx(expected)


# 数据不足
@pytest.mark.parametrize(
    "returns",
    [
        [],
        [0.01]
    ]
)
def test_calculate_volatility_insufficient_data(returns):
    with pytest.raises(ValueError):
        calculate_volatility(returns)


# 二维数组
def test_calculate_volatility_2d():
    returns = np.array([[0.01, 0.02]])

    with pytest.raises(ValueError):
        calculate_volatility(returns)


# 非有限数值
@pytest.mark.parametrize(
    "returns",
    [
        [0.01, np.nan],
        [0.01, np.inf],
        [0.01, -np.inf]
    ]
)
def test_calculate_volatility_non_finite(returns):
    with pytest.raises(ValueError):
        calculate_volatility(returns)


# 非法年化周期
@pytest.mark.parametrize(
    "periods",
    [
        0,
        -252,
        np.inf,
        np.nan
    ]
)
def test_calculate_volatility_invalid_periods(periods):
    returns = np.array([0.01, -0.02, 0.03])

    with pytest.raises(ValueError):
        calculate_volatility(
            returns,
            periods_per_year=periods
        )




# 正常年化收益率
def test_calculate_annual_return_basic():
    returns = np.array([0.01, 0.02, -0.01])
    total_return = np.prod(1 + returns) - 1

    expected = (1 + total_return) ** (252 / 3) - 1
    actual = calculate_annual_return(returns)

    assert actual == pytest.approx(expected)


# 自定义年化周期
def test_calculate_annual_return_custom_periods():
    returns = np.array([0.01, 0.02, -0.01])

    total_return = np.prod(1 + returns) - 1
    expected = (1 + total_return) ** (12 / 3) - 1

    actual = calculate_annual_return(
        returns,
        periods_per_year=12
    )

    assert actual == pytest.approx(expected)


# 空数组
def test_calculate_annual_return_empty():
    with pytest.raises(ValueError):
        calculate_annual_return([])


# 二维数组
def test_calculate_annual_return_2d():
    returns = np.array([[0.01, 0.02]])

    with pytest.raises(ValueError):
        calculate_annual_return(returns)


# 非有限数值
@pytest.mark.parametrize(
    "returns",
    [
        [0.01, np.nan],
        [0.01, np.inf],
        [0.01, -np.inf]
    ]
)
def test_calculate_annual_return_non_finite(returns):
    with pytest.raises(ValueError):
        calculate_annual_return(returns)


# 小于 -100%
def test_calculate_annual_return_invalid_returns():
    with pytest.raises(ValueError):
        calculate_annual_return([0.01, -1.2])


# 总收益率为 -100%
def test_calculate_annual_return_total_loss():
    actual = calculate_annual_return([-1.0, 0.1])

    assert actual == pytest.approx(-1.0)


# 非法年化周期
@pytest.mark.parametrize(
    "periods",
    [
        0,
        -252,
        np.inf,
        np.nan
    ]
)
def test_calculate_annual_return_invalid_periods(periods):
    with pytest.raises(ValueError):
        calculate_annual_return(
            [0.01, 0.02],
            periods_per_year=periods
        )




# 正常计算
def test_calculate_sharpe_ratio_basic():
    returns = np.array([0.01, -0.02, 0.03, 0.02])

    period_rf = (1 + 0.02) ** (1 / 252) - 1
    expected = (
        (np.mean(returns) - period_rf)
        / np.std(returns, ddof=1)
    ) * np.sqrt(252)

    actual = calculate_sharpe_ratio(returns)

    assert actual == pytest.approx(expected)


# 自定义参数
def test_calculate_sharpe_ratio_custom_parameters():
    returns = np.array([0.01, -0.02, 0.03])

    actual = calculate_sharpe_ratio(
        returns,
        annual_rf=0.03,
        periods_per_year=12
    )

    period_rf = (1 + 0.03) ** (1 / 12) - 1
    expected = (
        (np.mean(returns) - period_rf)
        / np.std(returns, ddof=1)
    ) * np.sqrt(12)

    assert actual == pytest.approx(expected)


# 数据不足
@pytest.mark.parametrize(
    "returns",
    [
        [],
        [0.01]
    ]
)
def test_calculate_sharpe_ratio_insufficient_data(returns):
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(returns)


# 二维数组
def test_calculate_sharpe_ratio_2d():
    returns = np.array([[0.01, 0.02]])

    with pytest.raises(ValueError):
        calculate_sharpe_ratio(returns)


# 非有限数值
@pytest.mark.parametrize(
    "returns",
    [
        [0.01, np.nan],
        [0.01, np.inf],
        [0.01, -np.inf]
    ]
)
def test_calculate_sharpe_ratio_non_finite(returns):
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(returns)


# 收益率小于 -100%
def test_calculate_sharpe_ratio_invalid_returns():
    with pytest.raises(ValueError):
        calculate_sharpe_ratio([0.01, -1.2])


# 标准差为零
def test_calculate_sharpe_ratio_zero_volatility():
    with pytest.raises(ValueError):
        calculate_sharpe_ratio([0.01, 0.01, 0.01])


# 非法年化周期
@pytest.mark.parametrize(
    "periods",
    [
        0,
        -252,
        np.inf,
        np.nan
    ]
)
def test_calculate_sharpe_ratio_invalid_periods(periods):
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(
            [0.01, -0.02, 0.03],
            periods_per_year=periods
        )


# 非法无风险利率
@pytest.mark.parametrize(
    "rf",
    [
        -1.0,
        -1.2,
        np.inf,
        np.nan
    ]
)
def test_calculate_sharpe_ratio_invalid_rf(rf):
    with pytest.raises(ValueError):
        calculate_sharpe_ratio(
            [0.01, -0.02, 0.03],
            annual_rf=rf
        )



# 正常综合分析
def test_analyze_portfolio_basic():
    returns = np.array([0.01, -0.02, 0.03, 0.02])

    result = analyze_portfolio(returns)

    expected_keys = {
        "nav",
        "total_return",
        "max_drawdown",
        "sharpe_ratio",
        "annual_volatility",
        "annual_return"
    }

    assert set(result.keys()) == expected_keys

    assert result["nav"] == pytest.approx(
        calculate_nav(returns)
    )

    assert result["total_return"] == pytest.approx(
        np.prod(1 + returns) - 1
    )

    assert result["max_drawdown"] >= 0
    assert result["annual_volatility"] >= 0
    assert np.isfinite(result["sharpe_ratio"])
    assert np.isfinite(result["annual_return"])


# 自定义年化参数
def test_analyze_portfolio_custom_parameters():
    returns = np.array([0.01, -0.02, 0.03])

    result = analyze_portfolio(
        returns,
        annual_rf=0.03,
        periods_per_year=12
    )

    expected_volatility = (
        np.std(returns, ddof=1) * np.sqrt(12)
    )

    assert result["annual_volatility"] == pytest.approx(
        expected_volatility
    )


# 数据不足
@pytest.mark.parametrize(
    "returns",
    [
        [],
        [0.01]
    ]
)
def test_analyze_portfolio_insufficient_data(returns):
    with pytest.raises(ValueError):
        analyze_portfolio(returns)


# 二维数组
def test_analyze_portfolio_2d():
    returns = np.array([[0.01, 0.02]])

    with pytest.raises(ValueError):
        analyze_portfolio(returns)


# 非有限数值
@pytest.mark.parametrize(
    "returns",
    [
        [0.01, np.nan],
        [0.01, np.inf],
        [0.01, -np.inf]
    ]
)
def test_analyze_portfolio_non_finite(returns):
    with pytest.raises(ValueError):
        analyze_portfolio(returns)


# 收益率小于或等于 -100%
@pytest.mark.parametrize(
    "returns",
    [
        [0.01, -1.0],
        [0.01, -1.2]
    ]
)
def test_analyze_portfolio_invalid_returns(returns):
    with pytest.raises(ValueError):
        analyze_portfolio(returns)


# 非法年化周期
@pytest.mark.parametrize(
    "periods",
    [
        0,
        -252,
        np.inf,
        np.nan
    ]
)
def test_analyze_portfolio_invalid_periods(periods):
    with pytest.raises(ValueError):
        analyze_portfolio(
            [0.01, -0.02, 0.03],
            periods_per_year=periods
        )


# 非法无风险利率
@pytest.mark.parametrize(
    "rf",
    [
        -1.0,
        -1.2,
        np.inf,
        np.nan
    ]
)
def test_analyze_portfolio_invalid_rf(rf):
    with pytest.raises(ValueError):
        analyze_portfolio(
            [0.01, -0.02, 0.03],
            annual_rf=rf
        )


