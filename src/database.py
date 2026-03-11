from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from models import Base, PassportRecord, PassportData

engine = create_engine("sqlite:///passports.db", echo=False)
Base.metadata.create_all(engine)

def save_passport(data: PassportData) -> int:
    with Session(engine) as session:
        record = PassportRecord(**data.model_dump())
        session.add(record)
        session.commit()
        session.refresh(record)
        print(f"✅ Saved record ID {record.id}: {data.surname}, {data.given_names}")
        return record.id

def get_all_passports() -> list[PassportRecord]:
    with Session(engine) as session:
        return session.query(PassportRecord).all()