from src.data.loaders.common import RAW, connect, parquet, save_events


def prepare() -> None:
    events = RAW / "yambda" / "multi_event.parquet"
    artists = events.with_name("artist_item_mapping.parquet")
    artist_column = "NULL::VARCHAR"
    artist_join = ""
    if artists.is_file():
        artist_column = "artist_id::VARCHAR"
        artist_join = f"""
            LEFT JOIN (
                SELECT item_id, min(artist_id) AS artist_id
                FROM {parquet(artists)} GROUP BY item_id
            ) USING (item_id)
        """
    query = f"""
        SELECT uid::VARCHAR AS user_id, item_id::VARCHAR AS item_id,
               timestamp::BIGINT AS timestamp, event_type::VARCHAR AS action_type,
               is_organic::BOOLEAN AS is_organic, played_ratio_pct, track_length_seconds,
               {artist_column} AS category
        FROM {parquet(events)} {artist_join}
    """
    with connect() as db:
        save_events(db, "yambda", query, [events, artists] if artists.is_file() else [events])


if __name__ == "__main__":
    prepare()
