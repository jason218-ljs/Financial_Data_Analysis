
import sqlite3
import pandas as pd
from pathlib import Path


# ==============================
# 1. 设置数据库路径
# ==============================

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "finance.db"


# ==============================
# 2. 获取数据库连接
# ==============================

def get_connection():

    return sqlite3.connect(DB_PATH)


# ==============================
# 3. 创建数据表
# ==============================

def create_table():

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.execute("""
        CREATE TABLE IF NOT EXISTS stock_prices (

            id INTEGER PRIMARY KEY AUTOINCREMENT,

            symbol TEXT NOT NULL,

            date TEXT NOT NULL,

            open REAL,

            high REAL,

            low REAL,

            close REAL,

            volume INTEGER,

            UNIQUE(symbol, date)

        )
        """)

        conn.commit()

        print("数据库表创建成功！")

    finally:

        conn.close()


# ==============================
# 4. 批量插入股票数据
# ==============================

def insert_stock_data(data):

    conn = get_connection()

    try:

        cursor = conn.cursor()

        cursor.executemany("""
        INSERT OR IGNORE INTO stock_prices
        (
            symbol,
            date,
            open,
            high,
            low,
            close,
            volume
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """, data)

        conn.commit()

        print("股票数据插入成功！")

    finally:

        conn.close()


# ==============================
# 5. 从 CSV 导入数据
# ==============================

def import_csv_to_db(file_path):

    # 1. 读取 CSV 文件
    df = pd.read_csv(file_path)

    # 2. 统一处理列名
    df.columns = (
        df.columns
        .str.strip()
        .str.replace("\ufeff", "", regex=False)
        .str.lower()
    )

    print("CSV读取到的字段：", df.columns.tolist())

    # 3. 检查必要字段
    required_columns = [
        "symbol", "date", "open", "high",
        "low", "close", "volume"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"CSV缺少必要的数据字段：{missing_columns}"
        )

    df = df[required_columns].copy()

    # 4. 检查股票代码
    df["symbol"] = df["symbol"].astype("string").str.strip()

    if df["symbol"].isna().any() or df["symbol"].eq("").any():
        raise ValueError("股票代码不能为空")

    # 5. 转换日期
    df["date"] = pd.to_datetime(
        df["date"],
        errors="coerce"
    ).dt.strftime("%Y-%m-%d")

    # 6. 转换数值字段
    numeric_columns = [
        "open", "high", "low", "close", "volume"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    # 7. 检查缺失值
    if df.isnull().any().any():
        raise ValueError(
            "CSV存在缺失值或格式错误，请检查原始数据"
        )

    # 8. 检查成交量
    if (df["volume"] < 0).any():
        raise ValueError("成交量不能为负数")

    if (df["volume"] % 1 != 0).any():
        raise ValueError("成交量必须为整数")

    # 9. 转换成交量为整数
    df["volume"] = df["volume"].astype(int)

    # 10. 检查 OHLC 逻辑
    invalid_ohlc = (
        (df["high"] < df[["open", "close"]].max(axis=1))
        |
        (df["low"] > df[["open", "close"]].min(axis=1))
        |
        (df["high"] < df["low"])
    )

    if invalid_ohlc.any():
        raise ValueError(
            "CSV中存在不符合逻辑的OHLC行情数据"
        )

    # 11. 转换为元组列表
    data = list(
        df.itertuples(index=False, name=None)
    )

    # 12. 插入数据库
    insert_stock_data(data)

    print(f"成功处理 {len(data)} 条股票行情数据！")


# ==============================
# 6. 查询股票数据
# ==============================

def get_stock_data(symbol=None):

    conn = get_connection()

    try:

        if symbol is None:

            sql = """
            SELECT
                symbol,
                date,
                open,
                high,
                low,
                close,
                volume
            FROM stock_prices
            ORDER BY date ASC
            """

            df = pd.read_sql_query(sql, conn)

        else:

            sql = """
            SELECT
                symbol,
                date,
                open,
                high,
                low,
                close,
                volume
            FROM stock_prices
            WHERE symbol = ?
            ORDER BY date ASC
            """

            df = pd.read_sql_query(
                sql,
                conn,
                params=(symbol,)
            )

        return df

    finally:

        conn.close()
