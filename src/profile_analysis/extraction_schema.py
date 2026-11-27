from pydantic import BaseModel, Field


class ExtractedSkills(BaseModel):

    programming_languages: list[str] = Field(default_factory=list)

    frameworks_libraries: list[str] = Field(default_factory=list)

    databases: list[str] = Field(default_factory=list)

    technical_domains: list[str] = Field(default_factory=list)