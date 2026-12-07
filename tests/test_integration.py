import pandas as pd
import pytest

import database
from main import analyze_stock_from_db


@pytest.fixture
def integration_db(tmp_path, monkeypatch):
    # 创建独立临时数据库
    db_path = tmp_path / "integration.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)

    database.create_table()

    return db_path


def test_csv_to_analysis_pipeline(
    integration_db,
    tmp_path
):
    # 1. 创建测试 CSV
    csv_path = tmp_path / "stock_data.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL", "AAPL", "AAPL", "AAPL"],
        "date": [
            "2026-11-23",
            "2026-11-24",
            "2026-11-25",
            "2026-11-26"
        ],
        "open": [270, 272, 274, 273],
        "high": [273, 275, 276, 277],
        "low": [269, 271, 272, 272],
        "close": [272, 274, 273, 276],
        "volume": [
            50000000,
            52000000,
            48000000,
            55000000
        ]
    })

    df.to_csv(csv_path, index=False)

    # 2. 导入数据库
    database.import_csv_to_db(csv_path)

    # 3. 检查数据库数据
    stored_data = database.get_stock_data("AAPL")

    assert len(stored_data) == 4

    # 4. 执行金融分析
    # 4. 执行金融分析
    result, returns = analyze_stock_from_db("AAPL")

    # 5. 检查分析结果
    assert "nav" in result
    assert "total_return" in result
    assert "max_drawdown" in result
    assert "sharpe_ratio" in result
    assert "annual_volatility" in result
    assert "annual_return" in result

    assert len(result["nav"]) == 4
    assert len(returns) == 3