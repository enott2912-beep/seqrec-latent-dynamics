import pytest
from src.eda.metrics import (
    category_statistics,
    entropy,
    gini,
    install_ordered_view,
    popularity_statistics,
    session_lengths,
)
from src.eda.protocol import temporal_audit


@pytest.fixture
def database():
    duckdb = pytest.importorskip("duckdb")
    with duckdb.connect() as db:
        db.execute("""
            CREATE TABLE current_events AS
            SELECT * FROM (VALUES
                ('a', '1', 0, 'view', NULL::VARCHAR),
                ('a', '2', 300, 'view', NULL),
                ('a', '2', 300, 'view', NULL),
                ('a', '3', 601, 'view', NULL),
                ('b', '1', 601, 'view', NULL)
            ) AS events(actor, item_id, timestamp, action_type, category)
        """)
        yield db


def test_sessions_handle_ties_and_strict_threshold(database):
    install_ordered_view(database)
    results = session_lengths(database, thresholds=(5, 15))
    assert results["5"]["sessions"] == 3
    assert results["5"]["length_quantiles"][2] == 1
    assert results["15"]["sessions"] == 2


def test_temporal_audit_respects_inclusive_bounds(database):
    result = temporal_audit(database, (0, 300), gap_seconds=5)
    assert result["no_temporal_overlap"]
    assert [result["parts"][part]["events"] for part in ("train", "gap", "val", "test")] == [
        1,
        0,
        2,
        2,
    ]
    assert result["cold_actor_share"] == 0.5
    assert result["cold_item_share"] == 0.5


def test_gini():
    assert gini([]) is None
    assert gini([0]) is None
    assert gini([1, 1, 1]) == 0
    assert gini([0, 0, 3]) == pytest.approx(2 / 3)


def test_entropy():
    assert entropy([]) is None
    assert entropy(["a"]) == 0
    assert entropy(["a", "b", "b", "a"]) == 1
    assert entropy(["a", "b", "c", "d"]) == 2


def test_subsecond_timestamp_preserves_exact_session_threshold(database):
    database.execute("DELETE FROM current_events")
    database.execute("ALTER TABLE current_events ALTER timestamp TYPE DOUBLE")
    database.execute("""
        INSERT INTO current_events VALUES
        ('a', '1', 1661200010.123, 'click', NULL),
        ('a', '2', 1661200310.123, 'click', NULL),
        ('a', '3', 1661200610.124, 'click', NULL)
    """)
    install_ordered_view(database)
    assert session_lengths(database, thresholds=(5,))["5"]["sessions"] == 2



def test_window_entropy_and_popularity_use_the_same_definitions_as_scalar_metrics(database):
    database.execute("DELETE FROM current_events")
    database.execute("""
        INSERT INTO current_events
        SELECT 'a', CASE WHEN i % 2 = 0 THEN '1' ELSE '2' END,
               i, 'click', CASE WHEN i % 2 = 0 THEN 'x' ELSE 'y' END
        FROM range(21) AS source(i)
    """)
    install_ordered_view(database)
    dynamics, drift = category_statistics(database, "0")
    popularity, _ = popularity_statistics(database)
    assert not drift
    assert dynamics["entropy_windows"] == 2
    assert dynamics["mean_entropy_bits"] == entropy(["x", "y"] * 10)
    assert dynamics["change_share"] == 1
    assert popularity["gini"] == pytest.approx(gini([10, 11]))
