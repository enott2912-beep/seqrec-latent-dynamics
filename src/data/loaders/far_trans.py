from src.data.loaders.common import RAW, connect, extract_zip_files, save_events, sql_string

DATASET = "far_trans"
FILES = ("transactions.csv", "close_prices.csv", "asset_information.csv")


def prepare() -> None:
    raw = RAW / DATASET
    archive = raw / "FAR-Trans.zip"
    extract_zip_files(archive, tuple(f"FAR-Trans/{name}" for name in FILES))
    transactions, prices, assets = (sql_string(raw / name) for name in FILES)
    with connect() as db:
        db.execute(f"""
            CREATE TEMP TABLE daily_close AS
            SELECT ISIN, timestamp AS price_date, closePrice AS previous_close_eur
            FROM read_csv_auto({prices})
        """)
        db.execute(f"""
            CREATE TEMP TABLE asset_history AS
            SELECT ISIN, timestamp AS source_date,
                   CASE WHEN count(DISTINCT assetCategory) = 1 THEN min(assetCategory) END
                       AS category
            FROM read_csv_auto({assets}) GROUP BY 1, 2
        """)
        save_events(
            db,
            DATASET,
            f"""
            SELECT trades.customerID AS user_id, trades.ISIN AS item_id,
                   epoch(trades.timestamp)::BIGINT AS timestamp,
                   lower(trades.transactionType) AS action_type,
                   trades.transactionID AS source_order,
                   trades.totalValue AS total_eur, trades.units,
                   trades.channel, trades.marketID AS market_id,
                   asset_history.category, asset_history.source_date AS category_date,
                   daily_close.price_date, daily_close.previous_close_eur,
                   date_diff('day', daily_close.price_date, trades.timestamp) AS price_age_days
            FROM read_csv_auto({transactions}) AS trades
            ASOF LEFT JOIN daily_close
                ON trades.ISIN = daily_close.ISIN AND trades.timestamp > daily_close.price_date
            ASOF LEFT JOIN asset_history
                ON trades.ISIN = asset_history.ISIN
                AND trades.timestamp > asset_history.source_date
        """,
            [archive],
        )


if __name__ == "__main__":
    prepare()
