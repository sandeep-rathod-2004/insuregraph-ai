from collections.abc import Generator
from urllib.parse import urlsplit

from sqlalchemy import create_engine, event
from sqlalchemy.engine import URL, make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.orm import Session, sessionmaker

from .config import DATABASE_URL, PGSSLMODE, PGSSLROOTCERT
from .db_models import Base


def _database_connect_args(
    database_url: URL,
    sslmode: str | None = None,
    sslrootcert: str | None = None,
) -> dict[str, object]:
    if sslmode is None:
        sslmode = PGSSLMODE
    if sslrootcert is None:
        sslrootcert = PGSSLROOTCERT

    backend = database_url.get_backend_name()
    if backend == "sqlite":
        return {"check_same_thread": False}
    if backend != "postgresql":
        return {}

    connect_args: dict[str, object] = {}
    url_options = {key.casefold() for key in database_url.query}
    if "sslmode" not in url_options and sslmode:
        connect_args["sslmode"] = sslmode
    if "sslrootcert" not in url_options and sslrootcert:
        connect_args["sslrootcert"] = sslrootcert
    return connect_args


def _create_database_engine(database_url: str):
    try:
        url = make_url(database_url)
        if url.get_backend_name() == "postgresql":
            parsed_url = urlsplit(database_url)
            hostname = parsed_url.hostname
            port = parsed_url.port
            if not hostname or (port is not None and not 1 <= port <= 65535):
                raise ValueError
    except (ArgumentError, ValueError):
        raise ValueError("DATABASE_URL must be a valid SQLAlchemy URL.") from None
    connect_args = _database_connect_args(url)
    engine = create_engine(url, pool_pre_ping=True, connect_args=connect_args)
    if url.get_backend_name() == "sqlite":
        @event.listens_for(engine, "connect")
        def enable_sqlite_foreign_keys(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=10000")
            cursor.close()
    return engine


engine = _create_database_engine(DATABASE_URL)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def initialize_database() -> None:
    Base.metadata.create_all(bind=engine)


def get_db() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
