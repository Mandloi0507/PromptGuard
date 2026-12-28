from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand


class Command(BaseCommand):
    help = "Idempotently create PromptGuard RBAC groups (USER, ADMIN, RESEARCH_OPERATOR)."

    def handle(self, *args, **options):
        for name in ("USER", "ADMIN", "RESEARCH_OPERATOR"):
            _, created = Group.objects.get_or_create(name=name)
            status = "created" if created else "exists"
            self.stdout.write(f"Group {name}: {status}")
