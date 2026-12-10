import os
from uuid import uuid4

import pytest

from agentmem_core.storage.factory import open_store


@pytest.fixture(params=["sqlite", "postgres"])
def workspace_store(request, tmp_path):
    if request.param == "sqlite":
        return lambda: open_store(tmp_path / "conversation.db")
    dsn = os.getenv("TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("TEST_POSTGRES_DSN is required for PostgreSQL integration")
    import psycopg
    from psycopg import sql
    from agentmem_core.storage.postgres import PostgresStore

    schema = "test_chat_" + uuid4().hex
    admin = psycopg.connect(dsn, autocommit=True)
    request.addfinalizer(admin.close)
    admin.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
    request.addfinalizer(lambda: admin.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema))))
    configured = psycopg.conninfo.make_conninfo(dsn, options=f"-csearch_path={schema},public")
    return lambda: PostgresStore(configured)
