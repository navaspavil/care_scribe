import hashlib
import secrets

from django.conf import settings
from django.db import models
from django.utils import timezone


class Account(models.Model):
    name = models.CharField(max_length=200)
    active = models.BooleanField(default=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name


class ApiToken(models.Model):
    account = models.ForeignKey(Account, on_delete=models.CASCADE)
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL
    )
    name = models.CharField(max_length=200, default="API token")
    digest = models.CharField(max_length=64, unique=True, editable=False)
    active = models.BooleanField(default=True)
    expires_at = models.DateTimeField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self):
        return self.name

    @classmethod
    def issue(cls, account, **kwargs):
        secret = f"msk_live_{secrets.token_urlsafe(32)}"
        token = cls.objects.create(
            account=account,
            digest=hashlib.sha256(secret.encode()).hexdigest(),
            **kwargs,
        )
        return token, secret

    @property
    def usable(self):
        return (
            self.active
            and self.account.active
            and (self.expires_at is None or self.expires_at > timezone.now())
        )
