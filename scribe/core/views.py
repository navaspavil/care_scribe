from django.http import JsonResponse
from django.views.decorators.http import require_safe


@require_safe
def health(request):
    return JsonResponse({"status": "ok"})


@require_safe
def api_health(request):
    """Availability check for the CARE plugin; under /api/ so CORS applies."""
    return JsonResponse({"ok": True})
