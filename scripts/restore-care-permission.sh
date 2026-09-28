#!/usr/bin/env bash
# CARE's sync_permissions_roles deletes every permission its code does not
# register, so the plug-owned can_use_filly grant is dropped on each deploy.
# Re-apply it after starting CARE. Idempotent; verifies through the real API.
set -euo pipefail

container="${CARE_BACKEND_CONTAINER:-care-backend-1}"
permission="${CARE_REQUIRED_PERMISSION:-can_use_filly}"
role_match="${CARE_SCRIBE_ROLE_MATCH:-Scribe}"

docker exec -i \
    -e SCRIBE_PERMISSION="$permission" \
    -e SCRIBE_ROLE_MATCH="$role_match" \
    "$container" python manage.py shell -c '
import os
import sys

from django.urls import resolve
from rest_framework.test import APIRequestFactory, force_authenticate

from care.emr.models.organization import FacilityOrganizationUser
from care.security.models import PermissionModel, RoleModel, RolePermission

slug = os.environ["SCRIBE_PERMISSION"]
role_match = os.environ["SCRIBE_ROLE_MATCH"]

permission, created = PermissionModel.objects.get_or_create(
    slug=slug,
    defaults={
        "name": "Can use Filly",
        "description": "Allows the user to use the Filly voice scribe in this facility",
        "context": PermissionModel.objects.get(slug="can_read_facility").context,
    },
)
print(f"permission {slug}: " + ("restored" if created else "already present"))

roles = list(RoleModel.objects.filter(name__icontains=role_match, is_system=False))
if not roles:
    sys.exit(f"No custom role matching {role_match!r}; grant it in CARE first.")
for role in roles:
    unused_mapping, added = RolePermission.objects.get_or_create(
        role=role, permission=permission
    )
    print(f"role {role.name}: " + ("grant restored" if added else "grant present"))

factory = APIRequestFactory()
memberships = FacilityOrganizationUser.objects.filter(role__in=roles).select_related(
    "user", "organization__facility"
)
denied = []
for membership in memberships:
    facility = membership.organization.facility
    path = f"/api/v1/facility/{facility.external_id}/"
    request = factory.get(path)
    force_authenticate(request, user=membership.user)
    response = resolve(path).func(request, **resolve(path).kwargs)
    granted = slug in (response.data.get("permissions") or [])
    print(f"verified {membership.user.username} @ {facility.name}: {granted}")
    if not granted:
        denied.append(membership.user.username)
if denied:
    sys.exit("Permission still missing for: " + ", ".join(denied))
'
