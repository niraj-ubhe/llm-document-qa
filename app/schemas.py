from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class DocumentCreate(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str = Field(min_length=1, max_length=100)
    status: str = Field(default="pending", min_length=1, max_length=50)


class DocumentResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    filename: str
    content_type: str
    status: str
    created_at: datetime


class DocumentListResponse(DocumentResponse):
    chunk_count: int = Field(ge=0)


class DocumentDeleteResponse(BaseModel):
    id: int
    deleted: bool


class DocumentUploadResponse(BaseModel):
    id: int
    filename: str
    page_count: int
    character_count: int
    chunk_count: int
    status: str


class DocumentChunkResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    document_id: int
    chunk_index: int
    text: str
    page_number: int | None = None
    created_at: datetime


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)

    @field_validator("query")
    @classmethod
    def query_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Query cannot be blank.")
        return value


class SearchResult(BaseModel):
    document_id: int
    chunk_id: int
    chunk_index: int
    filename: str | None
    page_number: int | None = None
    similarity_score: float
    relevance_score: float
    text: str


class SearchResponse(BaseModel):
    results: list[SearchResult]
    reranked: bool = True


class AskSource(BaseModel):
    document_id: int
    chunk_id: int
    chunk_index: int
    filename: str | None
    page_number: int | None = None
    text: str


class AskResponse(BaseModel):
    query: str
    answer: str
    sources: list[AskSource]
    model: str


class EmbeddingBackfillResponse(BaseModel):
    document_id: int
    embedded_count: int
    already_embedded_count: int


class DocumentReprocessResponse(BaseModel):
    document_id: int
    chunk_count: int
    status: str
