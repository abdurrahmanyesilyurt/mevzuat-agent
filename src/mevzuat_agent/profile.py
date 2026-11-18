"""The company profile an audit runs against (pydantic-validated, fictional companies only)."""

from __future__ import annotations

import json
import re
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_SHIFT = re.compile(r"^([01]\d|2[0-4]):[0-5]\d-([01]\d|2[0-4]):[0-5]\d$")


class HazardClass(StrEnum):
    """Tehlike sınıfı as used by 6331 and its regulations."""

    AZ_TEHLIKELI = "az tehlikeli"
    TEHLIKELI = "tehlikeli"
    COK_TEHLIKELI = "çok tehlikeli"


class PersonalData(BaseModel):
    model_config = ConfigDict(extra="forbid")

    processes: bool
    kinds: list[str] = Field(default_factory=list, description="what is processed, e.g. 'bordro'")
    special_categories: list[str] = Field(default_factory=list, description="özel nitelikli veriler")
    transfers_abroad: bool = False
    notes: str = ""

    @model_validator(mode="after")
    def _consistent(self) -> PersonalData:
        if not self.processes and (self.kinds or self.special_categories or self.transfers_abroad):
            raise ValueError("personal_data.processes is false but data kinds or transfers are listed")
        if self.processes and not self.kinds:
            raise ValueError("personal_data.kinds must list what is processed")
        return self


class CompanyProfile(BaseModel):
    """What the auditors know about the company. ``current_practices`` lets findings mark gaps."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=2, max_length=200)
    sector: str = Field(min_length=2, max_length=300)
    hazard_class: HazardClass
    employees: int = Field(ge=1, le=100_000)
    remote_employees: int = Field(default=0, ge=0)
    shifts: list[str] = Field(min_length=1, description='working hours per shift, "HH:MM-HH:MM"')
    personal_data: PersonalData
    waste: list[str] = Field(default_factory=list)
    emissions: list[str] = Field(default_factory=list)
    current_practices: list[str] = Field(min_length=1)

    @field_validator("shifts")
    @classmethod
    def _shift_format(cls, shifts: list[str]) -> list[str]:
        for shift in shifts:
            if not _SHIFT.match(shift):
                raise ValueError(f"shift {shift!r} must look like 08:00-16:00")
        return shifts

    @model_validator(mode="after")
    def _remote(self) -> CompanyProfile:
        if self.remote_employees > self.employees:
            raise ValueError("remote_employees cannot exceed employees")
        return self

    def to_prompt(self) -> str:
        """The profile as the agents see it (JSON, Turkish values)."""
        return json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2)


def load_profile(path: str | Path) -> CompanyProfile:
    return CompanyProfile.model_validate_json(Path(path).read_text(encoding="utf-8"))
