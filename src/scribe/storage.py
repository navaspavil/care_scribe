"""Where audio is kept: Care's patient bucket, under care_scribe/.

The bucket and its credentials are Care's own (FILE_UPLOAD_BUCKET and the
FACILITY_S3_* settings, through care.utils.csp.config), so the plugin has no
storage settings. The bucket stays private: audio is never served by URL.
"""

from django.utils.functional import LazyObject

LOCATION = "care_scribe"


def patient_bucket_storage():
    from care.utils.csp.config import BucketType, get_client_config
    from storages.backends.s3 import S3Storage

    config, bucket_name = get_client_config(BucketType.PATIENT)
    return S3Storage(
        bucket_name=bucket_name,
        location=LOCATION,
        region_name=config.get("region_name"),
        access_key=config.get("aws_access_key_id"),
        secret_key=config.get("aws_secret_access_key"),
        endpoint_url=config.get("endpoint_url"),
        default_acl=None,
        querystring_auth=True,
        file_overwrite=False,
    )


class ScribeStorage(LazyObject):
    """Built on first use; tests put a temporary FileSystemStorage in `_wrapped`."""

    def _setup(self):
        self._wrapped = patient_bucket_storage()


scribe_storage = ScribeStorage()


def get_storage():
    """The FileFields' storage (a callable, so migrations refer to it by name)."""
    return scribe_storage
