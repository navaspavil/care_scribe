from django.core.management.base import BaseCommand, CommandError

from scribe.accounts.models import Account, ApiToken


class Command(BaseCommand):
    help = "Issue an account token once. Run privately; stdout contains a secret."

    def add_arguments(self, parser):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument("--account-id", type=int)
        group.add_argument("--new-account", type=str)
        parser.add_argument("--name", default="API token")

    def handle(self, *args, **options):
        if options["new_account"]:
            account = Account.objects.create(name=options["new_account"])
        else:
            try:
                account = Account.objects.get(pk=options["account_id"], active=True)
            except Account.DoesNotExist as error:
                raise CommandError("Active account not found") from error
        unused_token, secret = ApiToken.issue(account, name=options["name"])
        self.stdout.write(secret)
