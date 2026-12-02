"""Who may record: the can_use_filly permission, held in the session's facility.

The permission keeps the name the Filly frontend already checks. This plugin
replaces the care_filly backend, so the two must not be installed together.
"""

import enum

from care.security.authorization.base import (
    AuthorizationController,
    AuthorizationHandler,
)
from care.security.permissions.constants import Permission, PermissionContext
from care.security.roles.role import (
    ADMIN_ROLE,
    ADMINISTRATOR,
    DOCTOR_ROLE,
    FACILITY_ADMIN_ROLE,
    NURSE_ROLE,
    STAFF_ROLE,
)

SCRIBE_USER_ROLES = [
    DOCTOR_ROLE,
    NURSE_ROLE,
    STAFF_ROLE,
    ADMIN_ROLE,
    FACILITY_ADMIN_ROLE,
    ADMINISTRATOR,
]


class ScribePermissions(enum.Enum):
    can_use_filly = Permission(
        "Can Use Filly",
        "Allows recording an encounter and generating a filly draft",
        PermissionContext.FACILITY,
        SCRIBE_USER_ROLES,
    )


class ScribeAccess(AuthorizationHandler):
    def can_use_filly(self, user, facility) -> bool:
        return self.check_permission_in_facility_organization(
            [ScribePermissions.can_use_filly.name], user, facility=facility
        )


AuthorizationController.register_internal_controller(ScribeAccess)
