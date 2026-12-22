from alembic import context
from sqlalchemy import create_engine
from sqlalchemy.pool import NullPool

from app.database import Base, database_url

url = context.config.get_main_option("sqlalchemy.url") or database_url()
engine = create_engine(url, poolclass=NullPool)

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata)
    with context.begin_transaction():
        context.run_migrations()
