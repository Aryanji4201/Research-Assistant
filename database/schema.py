from sqlalchemy import (
    Column,
    Integer,
    Text,
    String,
    DateTime,
    ForeignKey,
    func,
)
from sqlalchemy.orm import declarative_base, relationship
from pgvector.sqlalchemy import Vector

Base = declarative_base()


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True)

    title = Column(String(500), nullable=False)
    file_hash = Column(String(64), unique=True, nullable=True)

    source = Column(Text)

    document_type = Column(String(50))

    created_at = Column(
        DateTime,
        server_default=func.now()
    )

    chunks = relationship(
        "DocumentChunk",
        back_populates="document",
        cascade="all, delete-orphan"

    )


class DocumentChunk(Base):
    __tablename__ = "document_chunks"

    id = Column(Integer, primary_key=True)

    document_id = Column(
        Integer,
        ForeignKey("documents.id"),
        nullable=False
    )

    chunk_text = Column(Text, nullable=False)

    embedding = Column(Vector(384))

    page_number = Column(Integer)

    metadata_json = Column(Text)

    document = relationship(
        "Document",
        back_populates="chunks"
    )