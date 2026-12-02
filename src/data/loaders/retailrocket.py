from src.data.loaders.common import RAW, connect, extract_zip_files, save_events, sql_string

DATASET = "retailrocket"


def prepare() -> None:
    raw = RAW / DATASET
    archive = raw / "ecommerce-dataset.zip"
    members = ("events.csv", "item_properties_part1.csv", "item_properties_part2.csv")
    extract_zip_files(archive, members)
    events = sql_string(raw / members[0])
    properties = "[" + ", ".join(sql_string(raw / name) for name in members[1:]) + "]"
    with connect() as db:
        save_events(
            db,
            DATASET,
            f"""
            WITH categories AS (
                SELECT itemid, timestamp, CASE WHEN count(DISTINCT value) = 1
                                               THEN min(value) END AS category
                FROM read_csv({properties}, header=true, auto_detect=false,
                              columns={{timestamp:'BIGINT',itemid:'BIGINT',
                                        property:'VARCHAR',value:'VARCHAR'}})
                WHERE property = 'categoryid' GROUP BY 1, 2
            )
            , timeline AS (
                SELECT itemid, timestamp, 0 AS row_kind,
                       struct_pack(label := category, observed_at := timestamp) AS snapshot,
                       NULL::BIGINT AS visitorid, NULL::VARCHAR AS action_type,
                       NULL::BIGINT AS transactionid
                FROM categories
                UNION ALL
                SELECT itemid, timestamp, 1, NULL, visitorid, event, transactionid
                FROM read_csv({events}, header=true, auto_detect=false,
                              columns={{timestamp:'BIGINT',visitorid:'BIGINT',event:'VARCHAR',
                                        itemid:'BIGINT',transactionid:'BIGINT'}})
            ), labeled AS (
                SELECT *, last_value(snapshot IGNORE NULLS) OVER (
                    PARTITION BY itemid ORDER BY timestamp, row_kind
                    ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW
                ) AS latest
                FROM timeline
            )
            SELECT visitorid::VARCHAR AS user_id, itemid::VARCHAR AS item_id,
                   timestamp // 1000 AS timestamp, timestamp AS timestamp_ms,
                   action_type, transactionid, latest.label AS category,
                   latest.observed_at AS category_timestamp_ms
            FROM labeled WHERE row_kind = 1
        """,
            [archive],
        )


if __name__ == "__main__":
    prepare()
