from app.database import engine


def test_database_engine_checks_connections_before_pool_checkout():
    assert engine.pool._pre_ping is True
