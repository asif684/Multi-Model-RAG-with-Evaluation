"""
Microsoft Entra ID (Azure AD) Authentication Module
====================================================

Provides authentication with Microsoft Entra ID (formerly Azure AD)
for the RAG application. Supports multiple authentication flows:

1. Client Credentials Flow (Service Principal) - for daemon/service apps
2. Authorization Code Flow - for web applications with user login
3. Device Code Flow - for CLI/headless applications
4. Managed Identity - for Azure resources (VM, App Service, AKS)
5. Azure CLI Credential - for local development

Supports token caching and automatic refresh.

Configuration (via config.yaml or environment variables):
- AZURE_TENANT_ID: Azure AD tenant ID
- AZURE_CLIENT_ID: Application (client) ID
- AZURE_CLIENT_SECRET: Client secret (for service principal)
- AZURE_AUTHORITY: Authority URL (default: login.microsoftonline.com)
"""

import os
import logging
from typing import Optional, List, Dict, Any, Set
from dataclasses import dataclass
from datetime import datetime, timedelta
from functools import lru_cache

from azure.identity import (
    DefaultAzureCredential,
    ClientSecretCredential,
    AuthorizationCodeCredential,
    InteractiveBrowserCredential,
    ManagedIdentityCredential,
    EnvironmentCredential,
    AzureCliCredential,
    ChainedTokenCredential,
    TokenCredential,
)
from msal import ConfidentialClientApplication, PublicClientApplication
import jwt
from jwt import PyJWKClient

from config import config


logger = logging.getLogger(__name__)


@dataclass
class EntraConfig:
    """Microsoft Entra ID configuration."""
    tenant_id: str
    client_id: str
    client_secret: Optional[str] = None
    authority: str = "https://login.microsoftonline.com"
    redirect_uri: Optional[str] = None
    scopes: List[str] = None

    def __post_init__(self):
        if self.scopes is None:
            self.scopes = ["https://management.azure.com/.default"]


@dataclass
class TokenInfo:
    """Token information with expiry tracking."""
    access_token: str
    expires_on: datetime
    token_type: str = "Bearer"
    scopes: List[str] = None

    def is_expired(self, buffer_seconds: int = 60) -> bool:
        """Check if token is expired or near expiry."""
        return datetime.utcnow() + timedelta(seconds=buffer_seconds) >= self.expires_on


class EntraAuth:
    """
    Microsoft Entra ID Authentication Manager.

    Provides unified authentication interface supporting multiple flows:
    - Service Principal (Client Credentials)
    - Interactive Browser (for local dev)
    - Device Code Flow (CLI/headless)
    - Managed Identity (Azure resources)
    - Azure CLI (local development)

    Automatically chains credentials for maximum compatibility.
    """

    def __init__(
        self,
        tenant_id: Optional[str] = None,
        client_id: Optional[str] = None,
        client_secret: Optional[str] = None,
        authority: Optional[str] = None,
        redirect_uri: Optional[str] = None,
        scopes: Optional[List[str]] = None,
    ):
        """
        Initialize Entra ID authentication manager.

        Args:
            tenant_id: Azure AD tenant ID (from config if not provided)
            client_id: Application (client) ID (from config if not provided)
            client_secret: Client secret (from config if not provided)
            authority: Authority URL (default: login.microsoftonline.com)
            redirect_uri: Redirect URI for auth code flow
            scopes: Default scopes for token requests
        """
        self.config = EntraConfig(
            tenant_id=tenant_id or config.get("azure", "tenant_id") or os.getenv("AZURE_TENANT_ID"),
            client_id=client_id or config.get("azure", "client_id") or os.getenv("AZURE_CLIENT_ID"),
            client_secret=client_secret or config.get("azure", "client_secret") or os.getenv("AZURE_CLIENT_SECRET"),
            authority=authority or config.get("azure", "authority") or os.getenv("AZURE_AUTHORITY", "https://login.microsoftonline.com"),
            redirect_uri=redirect_uri or config.get("azure", "redirect_uri") or os.getenv("AZURE_REDIRECT_URI"),
            scopes=scopes or config.get("azure", "scopes", ["https://management.azure.com/.default"]),
        )

        # Validate required config
        if not self.config.tenant_id or not self.config.client_id:
            raise ValueError("AZURE_TENANT_ID and AZURE_CLIENT_ID are required")

        # Build credential chain for maximum compatibility
        self.credential = self._build_credential_chain()

        # MSAL apps for interactive flows
        self._msal_confidential: Optional[ConfidentialClientApplication] = None
        self._msal_public: Optional[PublicClientApplication] = None

        # Token cache
        self._token_cache: Dict[str, TokenInfo] = {}

        logger.info(f"EntraAuth initialized for tenant: {self.config.tenant_id}")

    def _build_credential_chain(self) -> ChainedTokenCredential:
        """
        Build a chained credential for maximum compatibility.

        Tries credentials in order:
        1. EnvironmentCredential (AZURE_CLIENT_ID, AZURE_TENANT_ID, AZURE_CLIENT_SECRET)
        2. ManagedIdentityCredential (for Azure resources)
        3. AzureCliCredential (local development with az login)
        4. EnvironmentCredential (fallback)
        5. ClientSecretCredential (explicit service principal)
        6. InteractiveBrowserCredential (interactive fallback)

        Returns:
            ChainedTokenCredential for automatic fallback
        """
        credentials = []

        # 1. Environment variables (CI/CD, container env)
        credentials.append(EnvironmentCredential())

        # 2. Managed Identity (Azure VM, App Service, AKS, etc.)
        try:
            credentials.append(ManagedIdentityCredential())
        except Exception:
            pass

        # 3. Azure CLI (local development)
        try:
            credentials.append(AzureCliCredential())
        except Exception:
            pass

        # 4. Explicit client secret (if provided)
        if self.config.client_secret:
            credentials.append(ClientSecretCredential(
                tenant_id=self.config.tenant_id,
                client_id=self.config.client_id,
                client_secret=self.config.client_secret,
                authority=self.config.authority,
            ))

        # 5. Interactive browser (development)
        try:
            credentials.append(InteractiveBrowserCredential(
                tenant_id=self.config.tenant_id,
                client_id=self.config.client_id,
                redirect_uri=self.config.redirect_uri,
            ))
        except Exception:
            pass

        return ChainedTokenCredential(*credentials)

    # ==================== Token Acquisition ====================

    def get_token(
        self,
        scopes: Optional[List[str]] = None,
        tenant_id: Optional[str] = None,
    ) -> str:
        """
        Get an access token for the specified scopes.

        Uses the credential chain to automatically select the best
        available authentication method.

        Args:
            scopes: List of scopes (default: config scopes)
            tenant_id: Override tenant ID (for multi-tenant apps)

        Returns:
            Access token string

        Raises:
            Exception: If authentication fails
        """
        scopes = scopes or self.config.scopes

        try:
            token = self.credential.get_token(*scopes, tenant_id=tenant_id)
            return token.token
        except Exception as e:
            logger.error(f"Failed to get token: {e}")
            raise

    def get_token_sync(self, scopes: Optional[List[str]] = None) -> str:
        """Synchronous token acquisition."""
        return self.get_token(scopes)

    async def get_token_async(self, scopes: Optional[List[str]] = None) -> str:
        """Asynchronous token acquisition."""
        scopes = scopes or self.config.scopes
        try:
            token = await self.credential.get_token(*scopes)
            return token.token
        except Exception as e:
            logger.error(f"Failed to get token async: {e}")
            raise

    def get_token_for_resource(self, resource: str) -> str:
        """Get token for a specific resource (e.g., 'https://management.azure.com')."""
        return self.get_token([f"{resource}/.default"])

    def get_management_token(self) -> str:
        """Get token for Azure Management API."""
        return self.get_token_for_resource("https://management.azure.com")

    def get_graph_token(self) -> str:
        """Get token for Microsoft Graph API."""
        return self.get_token_for_resource("https://graph.microsoft.com")

    def get_storage_token(self) -> str:
        """Get token for Azure Storage."""
        return self.get_token_for_resource("https://storage.azure.com")

    def get_keyvault_token(self) -> str:
        """Get token for Azure Key Vault."""
        return self.get_token_for_resource("https://vault.azure.net")

    # ==================== Interactive Flows ====================

    def _get_confidential_app(self) -> ConfidentialClientApplication:
        """Get or create confidential MSAL app."""
        if self._msal_confidential is None:
            self._msal_confidential = ConfidentialClientApplication(
                client_id=self.config.client_id,
                client_credential=self.config.client_secret,
                authority=f"{self.config.authority}/{self.config.tenant_id}",
            )
        return self._msal_confidential

    def _get_public_app(self) -> PublicClientApplication:
        """Get or create public MSAL app."""
        if self._msal_public is None:
            self._msal_public = PublicClientApplication(
                client_id=self.config.client_id,
                authority=f"{self.config.authority}/{self.config.tenant_id}",
            )
        return self._msal_public

    def get_auth_url(
        self,
        scopes: Optional[List[str]] = None,
        state: Optional[str] = None,
        redirect_uri: Optional[str] = None,
    ) -> str:
        """
        Get authorization URL for authorization code flow.

        Args:
            scopes: Scopes to request
            state: State parameter for CSRF protection
            redirect_uri: Override redirect URI

        Returns:
            Authorization URL
        """
        app = self._get_confidential_app()
        scopes = scopes or self.config.scopes
        redirect_uri = redirect_uri or self.config.redirect_uri

        auth_url = app.get_authorization_request_url(
            scopes=scopes,
            state=state,
            redirect_uri=redirect_uri,
        )
        return auth_url

    def acquire_token_by_auth_code(
        self,
        code: str,
        scopes: Optional[List[str]] = None,
        redirect_uri: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Exchange authorization code for access token.

        Args:
            code: Authorization code from callback
            scopes: Requested scopes
            redirect_uri: Redirect URI used in auth request

        Returns:
            Token response dict
        """
        app = self._get_confidential_app()
        scopes = scopes or self.config.scopes
        redirect_uri = redirect_uri or self.config.redirect_uri

        result = app.acquire_token_by_authorization_code(
            code=code,
            scopes=scopes,
            redirect_uri=redirect_uri,
        )

        if "error" in result:
            raise Exception(f"Token acquisition failed: {result.get('error_description', result['error'])}")

        return result

    def acquire_token_by_device_code(
        self,
        scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Acquire token using device code flow (for CLI/headless).

        Args:
            scopes: Requested scopes

        Returns:
            Token response dict
        """
        app = self._get_public_app()
        scopes = scopes or self.config.scopes

        flow = app.initiate_device_flow(scopes=scopes)

        if "user_code" not in flow:
            raise Exception(f"Device flow failed: {flow.get('error_description', flow.get('error'))}")

        print(f"Please go to {flow['verification_uri']} and enter code: {flow['user_code']}")

        result = app.acquire_token_by_device_flow(flow)

        if "error" in result:
            raise Exception(f"Token acquisition failed: {result.get('error_description', result['error'])}")

        return result

    def acquire_token_interactive(
        self,
        scopes: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Acquire token interactively (opens browser).

        Args:
            scopes: Requested scopes

        Returns:
            Token response dict
        """
        app = self._get_public_app()
        scopes = scopes or self.config.scopes

        result = app.acquire_token_interactive(scopes=scopes)

        if "error" in result:
            raise Exception(f"Interactive auth failed: {result.get('error_description', result['error'])}")

        return result

    def acquire_token_silent(
        self,
        scopes: Optional[List[str]] = None,
        account: Optional[Dict] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Try to acquire token silently from cache.

        Args:
            scopes: Requested scopes
            account: Specific account to use

        Returns:
            Token response or None if not available
        """
        app = self._get_public_app()
        scopes = scopes or self.config.scopes

        accounts = app.get_accounts()
        if not accounts:
            return None

        if account is None:
            account = accounts[0]

        result = app.acquire_token_silent(scopes, account=account)
        return result

    # ==================== Token Validation ====================

    def validate_token(self, token: str, audience: Optional[str] = None) -> Dict[str, Any]:
        """
        Validate and decode a JWT token.

        Args:
            token: JWT access token
            audience: Expected audience (client_id)

        Returns:
            Decoded token claims

        Raises:
            jwt.InvalidTokenError: If token is invalid
        """
        # Get signing keys from Microsoft
        jwks_url = f"{self.config.authority}/{self.config.tenant_id}/discovery/v2.0/keys"
        jwk_client = PyJWKClient(jwks_url)
        signing_key = jwk_client.get_signing_key_from_jwt(token)

        # Decode and validate
        claims = jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=audience or self.config.client_id,
            issuer=f"https://sts.windows.net/{self.config.tenant_id}/",
            options={"verify_exp": True, "verify_aud": True},
        )

        return claims

    def get_token_claims(self, token: str) -> Dict[str, Any]:
        """Get token claims without validation (for inspection only)."""
        # Decode without verification (for inspection)
        return jwt.decode(token, options={"verify_signature": False})

    def is_token_expired(self, token: str, buffer_seconds: int = 60) -> bool:
        """Check if token is expired."""
        claims = self.get_token_claims(token)
        exp = claims.get("exp", 0)
        return datetime.utcfromtimestamp(exp) <= datetime.utcnow() + timedelta(seconds=buffer_seconds)

    def get_token_expiry(self, token: str) -> Optional[datetime]:
        """Get token expiration time."""
        claims = self.get_token_claims(token)
        exp = claims.get("exp")
        if exp:
            return datetime.utcfromtimestamp(exp)
        return None

    # ==================== Role-Based Access Control ====================

    def get_user_roles(self, token: str) -> List[str]:
        """
        Extract roles from token claims.

        Args:
            token: JWT access token

        Returns:
            List of role names
        """
        claims = self.validate_token(token)
        roles = claims.get("roles", [])
        if isinstance(roles, str):
            return [roles]
        return roles if isinstance(roles, list) else []

    def get_user_groups(self, token: str) -> List[str]:
        """Get user groups from token."""
        claims = self.validate_token(token)
        groups = claims.get("groups", [])
        if isinstance(groups, str):
            return [groups]
        return groups if isinstance(groups, list) else []

    def get_user_id(self, token: str) -> Optional[str]:
        """Get user object ID from token."""
        claims = self.validate_token(token)
        return claims.get("oid") or claims.get("sub")

    def get_user_name(self, token: str) -> Optional[str]:
        """Get user display name from token."""
        claims = self.validate_token(token)
        return claims.get("name") or claims.get("preferred_username")

    def get_user_email(self, token: str) -> Optional[str]:
        """Get user email from token."""
        claims = self.validate_token(token)
        return claims.get("email") or claims.get("preferred_username")

    def has_role(self, token: str, role: str) -> bool:
        """Check if user has a specific role."""
        roles = self.get_user_roles(token)
        return role in roles

    def has_any_role(self, token: str, roles: List[str]) -> bool:
        """Check if user has any of the specified roles."""
        user_roles = self.get_user_roles(token)
        return any(role in user_roles for role in roles)

    def has_all_roles(self, token: str, roles: List[str]) -> bool:
        """Check if user has all specified roles."""
        user_roles = self.get_user_roles(token)
        return all(role in user_roles for role in roles)

    def is_in_group(self, token: str, group_id: str) -> bool:
        """Check if user is member of a group."""
        groups = self.get_user_groups(token)
        return group_id in groups

    def require_role(self, token: str, role: str) -> bool:
        """
        Require a specific role, raise if not present.

        Raises:
            PermissionError: If user doesn't have the role
        """
        if not self.has_role(token, role):
            raise PermissionError(f"Required role '{role}' not found in token")
        return True

    def require_any_role(self, token: str, roles: List[str]) -> bool:
        """Require at least one of the specified roles."""
        if not self.has_any_role(token, roles):
            raise PermissionError(f"Required one of roles: {roles}")
        return True

    def require_all_roles(self, token: str, roles: List[str]) -> bool:
        """Require all specified roles."""
        if not self.has_all_roles(token, roles):
            raise PermissionError(f"Required all roles: {roles}")
        return True

    # ==================== Permissions ====================

    def get_permissions(self, token: str) -> Set[str]:
        """
        Get all permissions from token (roles + groups + scopes).

        Returns:
            Set of permission strings
        """
        permissions = set()

        # Add roles
        for role in self.get_user_roles(token):
            permissions.add(f"role:{role}")

        # Add groups
        for group in self.get_user_groups(token):
            permissions.add(f"group:{group}")

        # Add scopes
        claims = self.get_token_claims(token)
        scopes = claims.get("scp", "")
        for scope in scopes.split():
            permissions.add(f"scope:{scope}")

        return permissions

    def check_permission(self, token: str, permission: str) -> bool:
        """Check if user has a specific permission."""
        permissions = self.get_permissions(token)
        return permission in permissions

    # ==================== Utility ====================

    def get_user_info(self, token: str) -> Dict[str, Any]:
        """Get comprehensive user info from token."""
        claims = self.validate_token(token)
        return {
            "user_id": self.get_user_id(token),
            "name": self.get_user_name(token),
            "email": self.get_user_email(token),
            "roles": self.get_user_roles(token),
            "groups": self.get_user_groups(token),
            "permissions": list(self.get_permissions(token)),
            "tenant_id": self.config.tenant_id,
        }

    @property
    def credential(self) -> TokenCredential:
        """Get the underlying Azure credential for SDK usage."""
        return self.credential

    def get_credential_for_resource(self, resource: str) -> TokenCredential:
        """Get a credential configured for a specific resource."""
        return self.credential


# ==================== Global Instance ====================

_entra_auth: Optional[EntraAuth] = None


def get_entra_auth(
    tenant_id: Optional[str] = None,
    client_id: Optional[str] = None,
    client_secret: Optional[str] = None,
) -> EntraAuth:
    """Get or create the global EntraAuth instance."""
    global _entra_auth

    if _entra_auth is None:
        _entra_auth = EntraAuth(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret,
        )
    return _entra_auth


def init_entra_auth(
    tenant_id: str,
    client_id: str,
    client_secret: Optional[str] = None,
    **kwargs,
) -> EntraAuth:
    """Initialize the global EntraAuth instance."""
    global _entra_auth
    _entra_auth = EntraAuth(
        tenant_id=tenant_id,
        client_id=client_id,
        client_secret=client_secret,
        **kwargs,
    )
    return _entra_auth


# ==================== FastAPI/Flask Integration ====================

def create_entra_middleware(entra_auth: EntraAuth):
    """
    Create ASGI middleware for FastAPI/Starlette to validate tokens.

    Usage:
        app = FastAPI()
        app.add_middleware(EntraAuthMiddleware, entra_auth=entra_auth)
    """
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse

    class EntraAuthMiddleware(BaseHTTPMiddleware):
        def __init__(self, app, entra_auth: EntraAuth, exclude_paths: List[str] = None):
            super().__init__(app)
            self.entra_auth = entra_auth
            self.exclude_paths = exclude_paths or ["/health", "/docs", "/openapi.json", "/metrics"]

        async def dispatch(self, request: Request, call_next):
            # Skip excluded paths
            if request.url.path in self.exclude_paths:
                return await call_next(request)

            # Extract token
            auth_header = request.headers.get("Authorization")
            if not auth_header or not auth_header.startswith("Bearer "):
                return JSONResponse(
                    status_code=401,
                    content={"detail": "Missing or invalid Authorization header"},
                )

            token = auth_header.split(" ")[1]

            try:
                # Validate token
                claims = self.entra_auth.validate_token(token)

                # Add user info to request state
                request.state.user = {
                    "user_id": self.entra_auth.get_user_id(token),
                    "name": self.entra_auth.get_user_name(token),
                    "email": self.entra_auth.get_user_email(token),
                    "roles": self.entra_auth.get_user_roles(token),
                    "groups": self.entra_auth.get_user_groups(token),
                    "claims": claims,
                }
            except Exception as e:
                return JSONResponse(
                    status_code=401,
                    content={"detail": f"Invalid token: {str(e)}"},
                )

            return await call_next(request)

    return EntraAuthMiddleware


def require_roles(*roles: str):
    """
    FastAPI dependency to require specific roles.

    Usage:
        @app.get("/admin")
        async def admin_endpoint(user: dict = Depends(require_roles("Admin"))):
            return {"message": "Admin access"}
    """
    from fastapi import Depends, HTTPException, Request

    async def role_checker(request: Request):
        user = getattr(request.state, "user", None)
        if not user:
            raise HTTPException(status_code=401, detail="Not authenticated")

        user_roles = user.get("roles", [])
        required_roles = set(roles)
        user_roles_set = set(user.get("roles", []))

        if not required_roles.intersection(user_roles_set):
            raise HTTPException(
                status_code=403,
                detail=f"Required roles: {', '.join(roles)}",
            )

        return user

    return Depends(role_checker)


def require_permission(permission: str):
    """Require a specific permission."""
    from fastapi import Depends, HTTPException, Request

    async def permission_checker(request: Request):
        user = getattr(request.state, "user", None)
        if not user:
            raise HTTPException(status_code=401, detail="Not authenticated")

        permissions = set()
        for role in user.get("roles", []):
            permissions.add(f"role:{role}")
        for group in user.get("groups", []):
            permissions.add(f"group:{group}")

        if permission not in permissions:
            raise HTTPException(
                status_code=403,
                detail=f"Required permission: {permission}",
            )

        return user

    return Depends(permission_checker)