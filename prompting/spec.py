"""Typed, hashable prompt specifications."""

import hashlib
import string
from dataclasses import dataclass


def _variables(template):
    if not template:
        return set()
    return {
        field_name.split(".", 1)[0].split("[", 1)[0]
        for _, field_name, _, _ in string.Formatter().parse(template)
        if field_name
    }


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    version: str
    task: str
    user_template: str
    system_template: str | None = None

    @property
    def sha256(self):
        payload = f"{self.system_template or ''}\n---\n{self.user_template}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @property
    def required_variables(self):
        return tuple(sorted(_variables(self.system_template) | _variables(self.user_template)))

    def render_user(self, **variables):
        missing = set(_variables(self.user_template)) - set(variables)
        if missing:
            raise ValueError(f"Prompt '{self.prompt_id}' is missing variables: {sorted(missing)}")
        return self.user_template.format(**variables)

    def render_system(self, **variables):
        if self.system_template is None:
            return None
        missing = set(_variables(self.system_template)) - set(variables)
        if missing:
            raise ValueError(f"Prompt '{self.prompt_id}' is missing variables: {sorted(missing)}")
        return self.system_template.format(**variables)

    def manifest_entry(self):
        return {
            "id": self.prompt_id,
            "version": self.version,
            "sha256": self.sha256,
            "task": self.task,
        }
