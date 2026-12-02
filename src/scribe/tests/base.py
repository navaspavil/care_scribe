"""Shared test setup.

Tests never see the real CARE_SCRIBE_* environment (no model call can reach a
provider by accident), keep audio in a temporary folder instead of Care's
bucket, and set plugin settings with `override_plugin`.
"""

import os
import shutil
import struct
import tempfile
import uuid
import wave
from contextlib import ContextDecorator
from io import BytesIO
from unittest.mock import patch

from care.utils.tests.base import CareAPITestBase
from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import override_settings

from scribe.apps import PLUGIN_NAME
from scribe.serializers import CreateSessionSerializer
from scribe.services import create_session, store_segment
from scribe.settings import ENV_PREFIX, plugin_settings
from scribe.storage import scribe_storage

ROOT = "/api/scribe/sessions"


def wav_bytes(samples=(100, 200), rate=16000):
    """16-bit mono PCM WAV."""
    buffer = BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(struct.pack(f"<{len(samples)}h", *samples))
    return buffer.getvalue()


def float_wav_bytes(samples):
    """32-bit float mono WAV, as Care's recorder writes it."""
    data = struct.pack(f"<{len(samples)}f", *samples)
    return (
        b"RIFF"
        + struct.pack("<I", 36 + len(data))
        + b"WAVEfmt "
        + struct.pack("<IHHIIHH", 16, 3, 1, 16000, 64000, 4, 32)
        + b"data"
        + struct.pack("<I", len(data))
        + data
    )


def audio_upload(data=b"synthetic-audio", name="audio.wav", content_type="audio/wav"):
    return SimpleUploadedFile(name, data, content_type)


class override_plugin(ContextDecorator):
    """Sets the plugin's settings on top of those already in effect."""

    def __init__(self, **values):
        self.values = values
        self.active = []

    def __enter__(self):
        configs = dict(getattr(settings, "PLUGIN_CONFIGS", {}))
        configs[PLUGIN_NAME] = {**configs.get(PLUGIN_NAME, {}), **self.values}
        override = override_settings(PLUGIN_CONFIGS=configs)
        override.enable()
        self.active.append(override)
        return self

    def __exit__(self, *exc_info):
        self.active.pop().disable()
        return False


class ScribeTestMixin:
    """Hermetic settings and storage. `plugin` holds class-wide settings."""

    plugin = {}

    def setUp(self):
        super().setUp()
        environment = {
            key: value
            for key, value in os.environ.items()
            if not key.startswith(ENV_PREFIX)
        }
        self.enterContext(patch.dict(os.environ, environment, clear=True))
        plugin_settings.reload()
        self.addCleanup(plugin_settings.reload)
        self.storage_root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.storage_root, True)
        previous = scribe_storage._wrapped
        scribe_storage._wrapped = FileSystemStorage(location=self.storage_root)
        self.addCleanup(setattr, scribe_storage, "_wrapped", previous)
        self.enterContext(override_plugin(**self.plugin))

    def new_session(
        self,
        *,
        outputs=None,
        language=None,
        mode="consultation",
        user_external_id=None,
        facility_external_id=None,
    ):
        data = {"outputs": outputs or [{"type": "transcript"}], "mode": mode}
        if language:
            data["language_hint"] = language
        serializer = CreateSessionSerializer(data=data)
        serializer.is_valid(raise_exception=True)
        return create_session(
            {**serializer.validated_data, "modality": "audio"},
            user_external_id=user_external_id or uuid.uuid4(),
            facility_external_id=facility_external_id or uuid.uuid4(),
        )

    def store(self, session, seq, data=b"synthetic-audio", **upload):
        """Stores one live segment, as the segments endpoint does."""
        return store_segment(session.pk, audio_upload(data, **upload), seq)


class ScribeAPITestCase(ScribeTestMixin, CareAPITestBase):
    """A signed-in user who holds can_use_filly in `self.facility`."""

    def setUp(self):
        super().setUp()
        self.user = self.create_user()
        self.facility, self.organization = self.facility_with_permission(self.user)
        self.client.force_authenticate(user=self.user)

    def facility_with_permission(self, user, permissions=("can_use_filly",)):
        facility = self.create_facility(user=self.create_user())
        organization = self.create_facility_organization(
            facility=facility, org_type="root"
        )
        role = self.create_role_with_permissions(list(permissions))
        self.attach_role_facility_organization_user(organization, user, role)
        return facility, organization

    def api_session(self, **kwargs):
        """A session owned by `self.user` in `self.facility`."""
        kwargs.setdefault("user_external_id", self.user.external_id)
        kwargs.setdefault("facility_external_id", self.facility.external_id)
        return self.new_session(**kwargs)

    def url(self, session, suffix=""):
        return f"{ROOT}/{session.external_id}/{suffix}"

    def upload(self, session, seq, data=b"synthetic-audio", **upload):
        return self.client.post(
            self.url(session, "audio/segments/"),
            {"seq": seq, "segment": audio_upload(data, **upload)},
            format="multipart",
        )
