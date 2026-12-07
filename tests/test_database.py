import pytest
import pandas as pd
import database


@pytest.fixture
def test_db(tmp_path, monkeypatch):
    # 使用临时数据库，不修改真实 finance.db
    db_path = tmp_path / "test_finance.db"
    monkeypatch.setattr(database, "DB_PATH", db_path)

    database.create_table()

    return db_path


# 重复创建表不会报错
def test_create_table_twice(test_db):
    database.create_table()


# 正常插入数据
def test_insert_stock_data(test_db):
    data = [
        ("AAPL", "2026-11-23", 270, 273, 269, 272, 50000000),
        ("AAPL", "2026-11-24", 272, 275, 271, 274, 52000000)
    ]

    database.insert_stock_data(data)

    df = database.get_stock_data("AAPL")

    assert len(df) == 2
    assert df.iloc[0]["close"] == 272


# 重复数据不会重复插入
def test_insert_duplicate_data(test_db):
    data = [
        ("AAPL", "2026-11-23", 270, 273, 269, 272, 50000000)
    ]

    database.insert_stock_data(data)
    database.insert_stock_data(data)

    df = database.get_stock_data("AAPL")

    assert len(df) == 1


# 查询全部股票
def test_get_stock_data_all(test_db):
    data = [
        ("AAPL", "2026-11-24", 272, 275, 271, 274, 52000000),
        ("MSFT", "2026-11-23", 400, 405, 398, 403, 30000000)
    ]

    database.insert_stock_data(data)

    df = database.get_stock_data()

    assert len(df) == 2
    assert list(df.columns) == [
        "symbol", "date", "open", "high",
        "low", "close", "volume"
    ]

    # 检查是否按日期升序排列
    assert df.iloc[0]["date"] == "2026-11-23"


# 按股票代码查询
def test_get_stock_data_by_symbol(test_db):
    data = [
        ("AAPL", "2026-11-23", 270, 273, 269, 272, 50000000),
        ("MSFT", "2026-11-23", 400, 405, 398, 403, 30000000)
    ]

    database.insert_stock_data(data)

    df = database.get_stock_data("AAPL")

    assert len(df) == 1
    assert df.iloc[0]["symbol"] == "AAPL"


# 查询不存在的股票
def test_get_stock_data_empty(test_db):
    df = database.get_stock_data("UNKNOWN")

    assert df.empty


# 正常导入 CSV
def test_import_csv_to_db(test_db, tmp_path):
    csv_path = tmp_path / "stock_data.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL", "AAPL"],
        "date": ["2026-11-23", "2026-11-24"],
        "open": [270, 272],
        "high": [273, 275],
        "low": [269, 271],
        "close": [272, 274],
        "volume": [50000000, 52000000]
    })

    df.to_csv(csv_path, index=False)

    database.import_csv_to_db(csv_path)

    result = database.get_stock_data("AAPL")

    assert len(result) == 2
    assert result.iloc[0]["close"] == 272


# CSV 缺少必要字段
def test_import_csv_missing_column(test_db, tmp_path):
    csv_path = tmp_path / "invalid.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["2026-11-23"],
        "close": [272]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="缺少必要的数据字段"):
        database.import_csv_to_db(csv_path)


# CSV 包含格式错误的数据
def test_import_csv_invalid_numeric(test_db, tmp_path):
    csv_path = tmp_path / "invalid.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["2026-11-23"],
        "open": [270],
        "high": [273],
        "low": [269],
        "close": [272],
        "volume": ["invalid"]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="缺失值或格式错误"):
        database.import_csv_to_db(csv_path)


# OHLC 行情逻辑错误
def test_import_csv_invalid_ohlc(test_db, tmp_path):
    csv_path = tmp_path / "invalid.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["2026-11-23"],
        "open": [270],
        "high": [265],  # 最高价低于开盘价
        "low": [269],
        "close": [272],
        "volume": [50000000]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="OHLC"):
        database.import_csv_to_db(csv_path)



# CSV 日期格式错误
def test_import_csv_invalid_date(test_db, tmp_path):
    csv_path = tmp_path / "invalid_date.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["not-a-date"],
        "open": [270],
        "high": [273],
        "low": [269],
        "close": [272],
        "volume": [50000000]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="缺失值或格式错误"):
        database.import_csv_to_db(csv_path)


# CSV 存在空值
def test_import_csv_missing_value(test_db, tmp_path):
    csv_path = tmp_path / "missing_value.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["2026-11-23"],
        "open": [270],
        "high": [273],
        "low": [269],
        "close": [272],
        "volume": [None]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="缺失值或格式错误"):
        database.import_csv_to_db(csv_path)


# 成交量不能为负数
def test_import_csv_negative_volume(test_db, tmp_path):
    csv_path = tmp_path / "negative_volume.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["2026-11-23"],
        "open": [270],
        "high": [273],
        "low": [269],
        "close": [272],
        "volume": [-100]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="成交量"):
        database.import_csv_to_db(csv_path)


# 成交量不能是小数
def test_import_csv_fractional_volume(test_db, tmp_path):
    csv_path = tmp_path / "fractional_volume.csv"

    df = pd.DataFrame({
        "symbol": ["AAPL"],
        "date": ["2026-11-23"],
        "open": [270],
        "high": [273],
        "low": [269],
        "close": [272],
        "volume": [100.5]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="成交量"):
        database.import_csv_to_db(csv_path)


# 股票代码不能为空
def test_import_csv_empty_symbol(test_db, tmp_path):
    csv_path = tmp_path / "empty_symbol.csv"

    df = pd.DataFrame({
        "symbol": [""],
        "date": ["2026-11-23"],
        "open": [270],
        "high": [273],
        "low": [269],
        "close": [272],
        "volume": [50000000]
    })

    df.to_csv(csv_path, index=False)

    with pytest.raises(ValueError, match="股票代码"):
        database.import_csv_to_db(csv_path)


# CSV 文件不存在
def test_import_csv_file_not_found(test_db, tmp_path):
    csv_path = tmp_path / "not_exist.csv"

    with pytest.raises(FileNotFoundError):
        database.import_csv_to_db(csv_path)