"""Pydantic data contracts for parsed resumes and grounding audits.

Validation is strict about types and shape, but tolerant of the harmless
deviations small models produce (``null`` for an empty list, extra keys).
"""

from __future__ import annotations

import math
from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

_NULL_STRINGS = {"", "null", "none", "n/a", "na", "unknown", "not specified"}


def _none_to_list(value: Any) -> Any:
    return [] if value is None else value


def _none_to_str(value: Any) -> Any:
    return "" if value is None else value


def _blank_to_none(value: Any) -> Any:
    if isinstance(value, str) and value.strip().lower() in _NULL_STRINGS:
        return None
    return value


def _clean_str_list(value: Any) -> Any:
    if value is None:
        return []
    if isinstance(value, list):
        return [v.strip() for v in value if isinstance(v, str) and v.strip()]
    return value


StrList = Annotated[list[str], BeforeValidator(_clean_str_list)]
Text = Annotated[str, BeforeValidator(_none_to_str)]
OptionalText = Annotated[str | None, BeforeValidator(_blank_to_none)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)


class ProjectItem(_Model):
    name: str
    summary: Text = ""
    technologies: StrList = Field(default_factory=list)


class ExperienceItem(_Model):
    role: Text
    organization: Text = ""
    duration: OptionalText = None
    highlights: StrList = Field(default_factory=list)


class ParsedResume(_Model):
    candidate_name: OptionalText = None
    email: OptionalText = None
    skills: StrList = Field(default_factory=list)
    years_of_experience: float | None = None
    education: StrList = Field(default_factory=list)
    projects: Annotated[list[ProjectItem], BeforeValidator(_none_to_list)] = Field(
        default_factory=list
    )
    experience: Annotated[list[ExperienceItem], BeforeValidator(_none_to_list)] = Field(
        default_factory=list
    )
    warnings: StrList = Field(default_factory=list)

    @field_validator("years_of_experience", mode="before")
    @classmethod
    def _parse_years(cls, value: Any) -> float | None:
        """Accept numbers or numeric strings; anything implausible becomes None."""
        if value is None or isinstance(value, bool):
            return None
        try:
            years = float(value)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(years) or not 0 <= years <= 60:
            return None
        return round(years, 1)


class GroundingAudit(_Model):
    grounded_skills: StrList = Field(default_factory=list)
    ungrounded_or_inferred_skills: StrList = Field(default_factory=list)
    injection_detected: bool = False
    grounding_score: int = Field(ge=0, le=100)
    audit_notes: Text = ""
