
import os

from fastapi import (
    APIRouter,
    Depends,
    HTTPException,
    Response,
    Request,
    status,
)

from backend.api.schemas import (
    RegisterRequest,
    LoginRequest,
    AuthResponse,
)
from backend.api.rate_limiter import rate_limit
from backend.auth.service import AuthService
from backend.auth.dependencies import get_current_user
from backend.auth.security import REFRESH_TOKEN_EXPIRE_DAYS
from backend.config import is_production


router = APIRouter(prefix="/auth", tags=["Authentication"])

REFRESH_COOKIE_NAME = "sago_refresh_token"

auth_rate_limiter = rate_limit(
    scope="auth",
    limit_env="RATE_LIMIT_AUTH_REQUESTS",
    default_limit=20,
    window_env="RATE_LIMIT_AUTH_WINDOW_SECONDS",
    default_window=60,
)


def _is_cookie_secure() -> bool:
    raw = os.getenv("COOKIE_SECURE")
    if raw is not None:
        return raw.strip().lower() == "true"
    return is_production()


def _get_cookie_samesite() -> str:
    raw = os.getenv("COOKIE_SAMESITE", "lax").strip().lower()
    return raw if raw in {"lax", "strict", "none"} else "lax"


def set_refresh_cookie(response: Response, token: str):
    response.set_cookie(
        key=REFRESH_COOKIE_NAME,
        value=token,
        httponly=True,
        secure=_is_cookie_secure(),
        samesite=_get_cookie_samesite(),
        max_age=REFRESH_TOKEN_EXPIRE_DAYS * 24 * 60 * 60,
        path="/auth",
    )


def clear_refresh_cookie(response: Response):
    response.delete_cookie(
        key=REFRESH_COOKIE_NAME,
        httponly=True,
        secure=_is_cookie_secure(),
        samesite=_get_cookie_samesite(),
        path="/auth",
    )


@router.post(
    "/register",
    response_model=AuthResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(auth_rate_limiter)],
)
def register(request: RegisterRequest, response: Response):
    try:
        result = AuthService.register(
            request.email,
            request.password,
        )

        set_refresh_cookie(response, result["refresh_token"])
        return result

    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        )


@router.post("/login", response_model=AuthResponse, dependencies=[Depends(auth_rate_limiter)])
def login(request: LoginRequest, response: Response):
    try:
        result = AuthService.login(
            request.email,
            request.password,
        )

        set_refresh_cookie(response, result["refresh_token"])
        return result

    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )


@router.post("/refresh", response_model=AuthResponse, dependencies=[Depends(auth_rate_limiter)])
def refresh(request: Request, response: Response):
    raw_token = request.cookies.get(REFRESH_COOKIE_NAME)

    if not raw_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Refresh token is missing.",
        )

    try:
        result = AuthService.refresh(raw_token)
        set_refresh_cookie(response, result["refresh_token"])
        return result

    except ValueError:
        clear_refresh_cookie(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired refresh token.",
        )


@router.post("/logout")
def logout(request: Request, response: Response):
    raw_token = request.cookies.get(REFRESH_COOKIE_NAME)

    AuthService.revoke_refresh_token(raw_token)
    clear_refresh_cookie(response)

    return {"message": "Logged out successfully."}


@router.get("/me")
def get_me(current_user: dict = Depends(get_current_user)):
    return current_user
