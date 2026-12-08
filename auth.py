"""Доверенный контекст авторизации (ТЗ §2, §7).

- Идентичность пользователя берётся ТОЛЬКО из доверенного контекста авторизации,
  а не из аргумента LLM или тела запроса.
- dev_header (MVP/тесты): заголовок X-User-Id устанавливает backend-шлюз в dev-режиме.
- oidc (продакшн): проверка JWT/OIDC-токена (OAuth 2.0 / OIDC). В MVP-стабе
  выбрасывает AUTH_ERROR вместо тихой деградации — заглушка для интеграции IdP.
"""

from __future__ import annotations

from fastapi import HTTPException, Request

from mcp_server.registry import AuthContext


def get_auth_context(request: Request) -> AuthContext:
    settings = request.app.state.container.settings
    if settings.auth_mode == "oidc":
        # Продакшн-путь: валидация OIDC id/access token (issuer, audience, exp, scope).
        token = request.headers.get("Authorization", "")
        if not token.startswith("Bearer "):
            raise HTTPException(status_code=401, detail={"code": "AUTH_ERROR", "message": "Отсутствует Bearer-токен"})
        raise HTTPException(status_code=501, detail={"code": "AUTH_ERROR", "message": "OIDC-провайдер не настроен в MVP-стабе"})

    # dev_header: имитация доверенного шлюза
    user_id = request.headers.get("X-User-Id", "")
    if not user_id:
        raise HTTPException(status_code=401, detail={"code": "AUTH_ERROR", "message": "Не передан X-User-Id (dev_header)"})
    role = request.headers.get("X-User-Role", "user")
    return AuthContext(user_id=user_id, role=role)
