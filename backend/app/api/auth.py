"""
WatchNet — Auth API routes.
POST /api/auth/login
POST /api/auth/register
GET  /api/auth/me
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, EmailStr

from ..auth import (
    create_token, hash_password, verify_password,
    get_current_user, require_admin,
)
from ..database import get_conn

router = APIRouter(tags=["auth"])


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    name: str
    email: EmailStr
    password: str
    role: str = "viewer"  # admin can set any role; self-registration gets viewer


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: dict


@router.post("/login", response_model=TokenResponse)
def login(req: LoginRequest):
    with get_conn() as conn:
        row = conn.execute(
            "SELECT id, name, email, password_hash, role FROM users WHERE email=?",
            (req.email.strip().lower(),),
        ).fetchone()
    if row is None or not verify_password(req.password, row["password_hash"]):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password",
        )
    token = create_token(row["id"], row["role"])
    return {
        "access_token": token,
        "user": {
            "id": row["id"],
            "name": row["name"],
            "email": row["email"],
            "role": row["role"],
        },
    }


@router.post("/register", status_code=status.HTTP_201_CREATED)
def register(req: RegisterRequest):
    """
    Self-registration always creates a 'viewer' account.
    Admins can use the admin endpoint to create operator/admin accounts.
    """
    email = req.email.strip().lower()
    with get_conn() as conn:
        existing = conn.execute(
            "SELECT id FROM users WHERE email=?", (email,)
        ).fetchone()
        if existing:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Email already registered",
            )
        conn.execute(
            "INSERT INTO users (name, email, password_hash, role) VALUES (?,?,?,?)",
            (req.name.strip(), email, hash_password(req.password), "viewer"),
        )
    return {"message": "Account created. You can now log in."}


@router.get("/me")
def get_me(user: dict = Depends(get_current_user)):
    return user
