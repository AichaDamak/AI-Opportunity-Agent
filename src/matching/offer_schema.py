from pydantic import BaseModel, Field


class JobOffer(BaseModel):
    """Représentation structurée d'une offre de stage ou d'emploi."""

    id: str
    title: str
    company: str = ""
    location: str = ""
    contract_type: str = ""
    description: str = ""
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)


class MatchResult(BaseModel):
    """Résultat détaillé du matching entre un candidat et une offre."""

    offer_id: str
    title: str
    company: str = ""
    composite_score: float = Field(ge=0.0, le=1.0)
    score_percent: float = Field(ge=0.0, le=100.0)
    semantic_score: float = Field(ge=0.0, le=1.0)
    skill_match_score: float = Field(ge=0.0, le=1.0)
    matched_skills: list[str] = Field(default_factory=list)
    missing_skills: list[str] = Field(default_factory=list)
    missing_preferred_skills: list[str] = Field(default_factory=list)
    recommendations: list[str] = Field(default_factory=list)
