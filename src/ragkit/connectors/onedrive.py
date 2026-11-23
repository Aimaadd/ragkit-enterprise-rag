"""OneDrive for Business connector: the SharePoint/Graph code path on users' personal drives.

Options: ``users: [upn, ...]`` plus the common Graph options (see docs/connectors/sharepoint.md).
"""

from __future__ import annotations

from pydantic import Field, model_validator

from ragkit.connectors.sharepoint import GraphOptions, SharePointConnector
from ragkit.core.registry import register


class OneDriveOptions(GraphOptions):
    users: list[str] = Field(default_factory=list)  # user principal names

    @model_validator(mode="after")
    def _need_users(self) -> OneDriveOptions:
        if not self.users:
            raise ValueError("users: set at least one user principal name")
        return self


@register("connector", "onedrive")
class OneDriveConnector(SharePointConnector):
    """Delta-driven sync of the OneDrive of each listed user."""

    source_system = "onedrive"
    options_model = OneDriveOptions
