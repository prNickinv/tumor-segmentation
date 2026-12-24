import os
from datetime import UTC, datetime, timedelta
from secrets import compare_digest
from typing import Annotated

import jwt
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.security import OAuth2PasswordBearer, OAuth2PasswordRequestForm
from pydantic import BaseModel, ConfigDict, Field

from .schemas import Error, Token


class AuthSettings(BaseModel):
    model_config = ConfigDict(hide_input_in_errors=True)

    username: str = Field(min_length=1)
    password: str = Field(min_length=1, repr=False)
    secret: str = Field(min_length=32, repr=False)

    @classmethod
    def from_env(cls):
        return cls(
            username=os.environ["API_USERNAME"],
            password=os.environ["API_PASSWORD"],
            secret=os.environ["JWT_SECRET"],
        )


router = APIRouter()
oauth2 = OAuth2PasswordBearer(tokenUrl="token")


def unauthorized() -> HTTPException:
    return HTTPException(
        401, "Неверные учётные данные или токен", headers={"WWW-Authenticate": "Bearer"}
    )


@router.post("/token", summary="Получить JWT на 6 часов", responses={401: {"model": Error}})
def issue_token(request: Request, form: Annotated[OAuth2PasswordRequestForm, Depends()]) -> Token:
    auth: AuthSettings = request.app.state.auth
    password_ok = compare_digest(form.password.encode(), auth.password.encode())
    if form.username != auth.username or not password_ok:
        raise unauthorized()
    payload = {"sub": auth.username, "exp": datetime.now(UTC) + timedelta(hours=6)}
    return Token(access_token=jwt.encode(payload, auth.secret, algorithm="HS256"))


def require_token(request: Request, token: Annotated[str, Depends(oauth2)]) -> None:
    auth: AuthSettings = request.app.state.auth
    try:
        payload = jwt.decode(
            token, auth.secret, algorithms=["HS256"], options={"require": ["exp", "sub"]}
        )
    except jwt.InvalidTokenError as error:
        raise unauthorized() from error
    if payload["sub"] != auth.username:
        raise unauthorized()
