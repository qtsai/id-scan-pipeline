from pydantic import BaseModel
from typing import Optional
from sqlalchemy import Column, String, Integer, create_engine
from sqlalchemy.orm import DeclarativeBase

class PassportData(BaseModel):
    surname: Optional[str] = None
    given_names: Optional[str] = None
    nationality: Optional[str] = None
    date_of_birth: Optional[str] = None
    sex: Optional[str] = None
    date_of_expiry: Optional[str] = None
    passport_number: Optional[str] = None
    place_of_birth: Optional[str] = None
    personal_number: Optional[str] = None
    mrz_line1: Optional[str] = None
    mrz_line2: Optional[str] = None
    mrz_valid: bool = False

class Base(DeclarativeBase):
    pass

class PassportRecord(Base):
    __tablename__ = "passports"
    id               = Column(Integer, primary_key=True, autoincrement=True)
    surname          = Column(String)
    given_names      = Column(String)
    nationality      = Column(String)
    date_of_birth    = Column(String)
    sex              = Column(String)
    date_of_expiry   = Column(String)
    passport_number  = Column(String)
    place_of_birth   = Column(String)
    personal_number  = Column(String)
    mrz_line1        = Column(String)
    mrz_line2        = Column(String)
    mrz_valid        = Column(String)