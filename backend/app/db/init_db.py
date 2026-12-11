from app.db.base import Base
from app.db.postgres import engine
from app.models import entities


def init_db():
    Base.metadata.create_all(bind=engine)
    print("FinGraph database tables created successfully.")
    print("Tables:", ", ".join(sorted(Base.metadata.tables.keys())))


if __name__ == "__main__":
    init_db()
