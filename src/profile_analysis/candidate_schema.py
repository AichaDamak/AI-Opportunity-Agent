
from pydantic import BaseModel, Field


class Education(BaseModel):
    degree: str = ""
    specialty: str = ""
    institution: str = ""
    start_date: str = ""
    end_date: str = ""


class Experience(BaseModel):
    position: str = ""
    company: str = ""
    duration: str = ""
    description: str = ""
    technologies: list[str] = Field(default_factory=list)


class Project(BaseModel):
    name: str = ""
    description: str = ""
    role: str = ""
    technologies: list[str] = Field(default_factory=list)


class Certification(BaseModel):
    name: str = ""
    issuer: str = ""


class Language(BaseModel):
    name: str = ""
    level: str = ""


class CandidateProfile(BaseModel):
    name: str = ""
    email: str = ""
    phone: str = ""
    location: str = ""

    education: list[Education] = Field(default_factory=list)

    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)

    experience: list[Experience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)

    certifications: list[Certification] = Field(default_factory=list)
    languages: list[Language] = Field(default_factory=list)
