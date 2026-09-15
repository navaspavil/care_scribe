from django.contrib import admin

from scribe.accounts.models import Account, ApiToken


@admin.register(Account)
class AccountAdmin(admin.ModelAdmin):
    list_display = ["id", "name", "active"]


@admin.register(ApiToken)
class ApiTokenAdmin(admin.ModelAdmin):
    list_display = ["id", "name", "account", "active", "expires_at"]
    fields = ["name", "account", "user", "active", "expires_at", "created_at"]
    readonly_fields = ["account", "user", "created_at"]

    def has_add_permission(self, request):
        return False
