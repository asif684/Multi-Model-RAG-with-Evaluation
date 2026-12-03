"""
Azure Role-Based Access Control (RBAC) Module
==============================================

Provides Azure RBAC integration for managing access control
on Azure resources using Microsoft Entra ID.

Features:
- Role assignment management (create, list, delete)
- Built-in and custom role definitions
- Scope management (subscription, resource group, resource)
- Service principal management
- Conditional access policies
- Privileged Identity Management (PIM) integration

Azure RBAC Concepts:
- Security Principal: User, group, service principal, managed identity
- Role Definition: Collection of permissions (built-in or custom)
- Scope: Resource hierarchy level (management group, subscription, RG, resource)
- Role Assignment: Links principal + role definition + scope

Dependencies:
- azure-mgmt-authorization: Authorization management
- azure-mgmt-resource: Resource management
- azure-identity: Authentication

Usage:
    from azure.rbac import AzureRBAC, get_rbac_manager

    rbac = get_rbac_manager()

    # Assign role to service principal
    rbac.assign_role(
        principal_id=sp_object_id,
        role_name="Contributor",
        scope="/subscriptions/.../resourceGroups/my-rg"
    )

    # Check permissions
    if rbac.check_permission(user_id, "Microsoft.Storage/storageAccounts/write", scope):
        # Has write access
        pass
"""

import os
import logging
from typing import Optional, List, Dict, Any, Set, Union
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from uuid import UUID

from azure.identity import DefaultAzureCredential
from azure.mgmt.authorization import AuthorizationManagementClient
from azure.mgmt.authorization.models import (
    RoleAssignmentCreateParameters,
    RoleDefinition,
    RoleDefinitionProperties,
    Permission,
)
from azure.mgmt.resource import ResourceManagementClient
from azure.core.exceptions import ResourceNotFoundError, HttpResponseError
from azure.identity import DefaultAzureCredential

from config import config
from azure.auth import EntraAuth, get_entra_auth


logger = logging.getLogger(__name__)


class BuiltInRole(str, Enum):
    """Common Azure built-in roles."""
    OWNER = "Owner"
    CONTRIBUTOR = "Contributor"
    READER = "Reader"
    USER_ACCESS_ADMIN = "User Access Administrator"

    # AI/ML specific
    COGNITIVE_SERVICES_USER = "Cognitive Services User"
    COGNITIVE_SERVICES_CONTRIBUTOR = "Cognitive Services Contributor"
    MACHINE_LEARNING_USER = "Machine Learning User"
    MACHINE_LEARNING_CONTRIBUTOR = "Machine Learning Contributor"

    # Storage
    STORAGE_BLOB_DATA_OWNER = "Storage Blob Data Owner"
    STORAGE_BLOB_DATA_CONTRIBUTOR = "Storage Blob Data Contributor"
    STORAGE_BLOB_DATA_READER = "Storage Blob Data Reader"
    STORAGE_QUEUE_DATA_CONTRIBUTOR = "Storage Queue Data Contributor"
    STORAGE_QUEUE_DATA_READER = "Storage Queue Data Reader"
    STORAGE_TABLE_DATA_CONTRIBUTOR = "Storage Table Data Contributor"
    STORAGE_TABLE_DATA_READER = "Storage Table Data Reader"

    # Key Vault
    KEY_VAULT_ADMINISTRATOR = "Key Vault Administrator"
    KEY_VAULT_SECRETS_OFFICER = "Key Vault Secrets Officer"
    KEY_VAULT_SECRETS_USER = "Key Vault Secrets User"
    KEY_VAULT_CERTIFICATE_OFFICER = "Key Vault Certificate Officer"
    KEY_VAULT_CERTIFICATE_USER = "Key Vault Certificate User"
    KEY_VAULT_READER = "Key Vault Reader"

    # Container/Registry
    ACROPUSH = "AcrPush"
    ACRPULL = "AcrPull"
    ACRDELETE = "AcrDelete"

    # AI Services
    AI_SERVICES_USER = "AI Services User"
    AI_SERVICES_CONTRIBUTOR = "AI Services Contributor"

    # Search
    SEARCH_SERVICE_CONTRIBUTOR = "Search Service Contributor"
    SEARCH_INDEX_DATA_CONTRIBUTOR = "Search Index Data Contributor"
    SEARCH_INDEX_DATA_READER = "Search Index Data Reader"

    # Cosmos DB
    COSMOS_DB_ACCOUNT_READER_ROLE = "Cosmos DB Account Reader Role"
    COSMOS_DB_BUILT_IN_DATA_CONTRIBUTOR = "Cosmos DB Built-in Data Contributor"
    COSMOS_DB_BUILT_IN_DATA_READER = "Cosmos DB Built-in Data Reader"

    # Network
    NETWORK_CONTRIBUTOR = "Network Contributor"
    PRIVATE_DNS_ZONE_CONTRIBUTOR = "Private DNS Zone Contributor"

    # Monitoring
    MONITORING_READER = "Monitoring Reader"
    MONITORING_CONTRIBUTOR = "Monitoring Contributor"
    LOG_ANALYTICS_CONTRIBUTOR = "Log Analytics Contributor"
    LOG_ANALYTICS_READER = "Log Analytics Reader"


class ScopeType(Enum):
    """RBAC scope types."""
    MANAGEMENT_GROUP = "managementGroup"
    SUBSCRIPTION = "subscription"
    RESOURCE_GROUP = "resourceGroup"
    RESOURCE = "resource"


@dataclass
class RoleAssignmentInfo:
    """Role assignment information."""
    id: str
    role_definition_id: str
    role_name: str
    principal_id: str
    principal_type: str  # User, Group, ServicePrincipal, ManagedIdentity
    scope: str
    created_at: Optional[datetime] = None
    created_by: Optional[str] = None
    condition: Optional[str] = None
    condition_version: Optional[str] = None


@dataclass
class RoleDefinitionInfo:
    """Role definition information."""
    id: str
    name: str
    description: str
    role_type: str  # BuiltInRole, CustomRole
    permissions: List[Dict[str, Any]]
    assignable_scopes: List[str]
    is_custom: bool = False


class AzureRBAC:
    """
    Azure Role-Based Access Control Manager.

    Provides comprehensive RBAC management for Azure resources
    including role assignments, custom roles, and permission checking.

    Features:
    - Role assignment CRUD operations
    - Built-in and custom role management
    - Permission validation
    - Scope-based access control
    - Conditional role assignments
    - Privileged Identity Management (PIM) support

    Common Scopes:
    - Subscription: /subscriptions/{subscriptionId}
    - Resource Group: /subscriptions/{subId}/resourceGroups/{rgName}
    - Resource: /subscriptions/{subId}/resourceGroups/{rgName}/providers/{provider}/{resourceType}/{resourceName}
    - Management Group: /providers/Microsoft.Management/managementGroups/{mgName}

    Example:
        rbac = AzureRBAC(subscription_id="...")

        # Assign Contributor role to service principal
        rbac.assign_role(
            principal_id="sp-object-id",
            role_name=BuiltInRole.CONTRIBUTOR,
            scope="/subscriptions/xxx/resourceGroups/my-rg"
        )

        # Check if user has permission
        if rbac.check_permission(user_id, "Microsoft.Storage/storageAccounts/write", scope):
            # Has permission
            pass
    """

    def __init__(
        self,
        subscription_id: Optional[str] = None,
        credential: Optional[Any] = None,
        entra_auth: Optional[Any] = None,
    ):
        """
        Initialize Azure RBAC manager.

        Args:
            subscription_id: Azure subscription ID (from config if not provided)
            credential: Azure credential (from config if not provided)
            entra_auth: EntraAuth instance for token validation
        """
        self.subscription_id = subscription_id or config.get("azure", "subscription_id") or os.getenv("AZURE_SUBSCRIPTION_ID")
        self.credential = credential or DefaultAzureCredential()
        self.entra_auth = entra_auth or get_entra_auth()

        if not self.subscription_id:
            raise ValueError("AZURE_SUBSCRIPTION_ID is required")

        # Initialize management clients
        self.auth_client = AuthorizationManagementClient(
            credential=self.credential,
            subscription_id=self.subscription_id,
        )

        self.resource_client = ResourceManagementClient(
            credential=self.credential,
            subscription_id=self.subscription_id,
        )

        # Cache for role definitions
        self._role_definition_cache: Dict[str, RoleDefinitionInfo] = {}
        self._cache_ttl = timedelta(hours=1)
        self._cache_timestamp: Optional[datetime] = None

        logger.info(f"AzureRBAC initialized for subscription: {self.subscription_id}")

    # ==================== Role Assignment Management ====================

    def assign_role(
        self,
        principal_id: str,
        role_name: Union[str, BuiltInRole],
        scope: str,
        condition: Optional[str] = None,
        condition_version: str = "2.0",
        description: Optional[str] = None,
    ) -> RoleAssignmentInfo:
        """
        Assign a role to a principal at a specific scope.

        Args:
            principal_id: Object ID of user, group, or service principal
            role_name: Role name (BuiltInRole enum or custom role name)
            scope: Scope for assignment (subscription, RG, resource)
            condition: Optional ABAC condition (e.g., "@Resource[Microsoft.Storage/storageAccounts/blobServices/containers:ContainerName] StringEquals 'mycontainer'")
            condition_version: Condition version (default: "2.0")
            description: Optional description

        Returns:
            RoleAssignmentInfo of the created assignment

        Example:
            rbac.assign_role(
                principal_id="sp-object-id",
                role_name=BuiltInRole.CONTRIBUTOR,
                scope="/subscriptions/xxx/resourceGroups/my-rg"
            )
        """
        # Resolve role definition ID
        role_definition_id = self._resolve_role_definition(role_name, scope)

        # Build assignment properties
        properties = RoleAssignmentCreateParameters(
            role_definition_id=role_definition_id,
            principal_id=principal_id,
            condition=condition,
            condition_version=condition_version,
            description=description,
        )

        # Create assignment
        try:
            assignment = self.auth_client.role_assignments.create(
                scope=scope,
                role_assignment_name=str(uuid.uuid4()),
                parameters=properties,
            )

            logger.info(f"Assigned role {role_name} to {principal_id} at scope {scope}")

            return RoleAssignmentInfo(
                id=assignment.id,
                role_definition_id=assignment.role_definition_id,
                role_name=self._get_role_name(assignment.role_definition_id),
                principal_id=assignment.principal_id,
                principal_type=assignment.principal_type,
                scope=scope,
                created_at=datetime.utcnow(),
            )
        except HttpResponseError as e:
            logger.error(f"Failed to assign role: {e}")
            raise

    def delete_role_assignment(self, assignment_id: str, scope: str) -> bool:
        """
        Delete a role assignment.

        Args:
            assignment_id: Role assignment ID (name/GUID)
            scope: Scope where assignment was created

        Returns:
            True if deleted successfully
        """
        try:
            self.auth_client.role_assignments.delete(
                scope=scope,
                role_assignment_name=assignment_id,
            )
            logger.info(f"Deleted role assignment {assignment_id} at scope {scope}")
            return True
        except ResourceNotFoundError:
            logger.warning(f"Role assignment {assignment_id} not found")
            return False
        except HttpResponseError as e:
            logger.error(f"Failed to delete role assignment: {e}")
            raise

    def list_role_assignments(
        self,
        scope: Optional[str] = None,
        principal_id: Optional[str] = None,
        role_name: Optional[str] = None,
    ) -> List[RoleAssignmentInfo]:
        """
        List role assignments with optional filters.

        Args:
            scope: Scope to list assignments (default: subscription)
            principal_id: Filter by principal ID
            role_name: Filter by role name

        Returns:
            List of RoleAssignmentInfo
        """
        scope = scope or f"/subscriptions/{self.subscription_id}"
        assignments = []

        try:
            for assignment in self.auth_client.role_assignments.list_for_scope(
                scope=scope,
                filter=f"principalId eq '{principal_id}'" if principal_id else None,
            ):
                role_name = self._get_role_name(assignment.role_definition_id)

                if role_name and role_name.lower() == role_name.lower():
                    continue

                assignments.append(RoleAssignmentInfo(
                    id=assignment.id,
                    role_definition_id=assignment.role_definition_id,
                    role_name=role_name,
                    principal_id=assignment.principal_id,
                    principal_type=assignment.principal_type,
                    scope=assignment.scope,
                    condition=assignment.condition,
                    condition_version=assignment.condition_version,
                ))
        except HttpResponseError as e:
            logger.error(f"Failed to list role assignments: {e}")
            raise

        return assignments

    def get_role_assignments_for_principal(
        self,
        principal_id: str,
        scope: Optional[str] = None,
    ) -> List[RoleAssignmentInfo]:
        """Get all role assignments for a principal."""
        return self.list_role_assignments(
            scope=scope,
            principal_id=principal_id,
        )

    # ==================== Role Definition Management ====================

    def _resolve_role_definition(self, role_name: Union[str, BuiltInRole], scope: str) -> str:
        """Resolve role name to role definition ID."""
        if isinstance(role_name, BuiltInRole):
            role_name = role_name.value

        # Check cache first
        cache_key = f"{role_name}:{scope}"
        if cache_key in self._role_definition_cache:
            cached = self._role_definition_cache[cache_key]
            if self._cache_timestamp and datetime.now() - self._cache_timestamp < self._cache_ttl:
                return cached.id

        # Search for role definition
        for role_def in self.auth_client.role_definitions.list(scope=scope):
            if role_def.role_name.lower() == role_name.lower():
                role_info = RoleDefinitionInfo(
                    id=role_def.id,
                    name=role_def.role_name,
                    description=role_def.description,
                    role_type=role_def.role_type,
                    permissions=[p.as_dict() for p in role_def.permissions],
                    assignable_scopes=role_def.assignable_scopes,
                    is_custom=role_def.role_type == "CustomRole",
                )
                self._role_definition_cache[cache_key] = role_info
                return role_info.id

        raise ValueError(f"Role '{role_name}' not found in scope {scope}")

    def _get_role_name(self, role_definition_id: str) -> str:
        """Get role name from definition ID."""
        # Extract role name from ID
        parts = role_definition_id.split("/")
        return parts[-1] if parts else role_definition_id

    def list_role_definitions(
        self,
        scope: Optional[str] = None,
        role_type: Optional[str] = None,
    ) -> List[RoleDefinitionInfo]:
        """
        List available role definitions.

        Args:
            scope: Scope to list roles (default: subscription)
            role_type: Filter by "BuiltInRole" or "CustomRole"

        Returns:
            List of RoleDefinitionInfo
        """
        scope = scope or f"/subscriptions/{self.subscription_id}"
        roles = []

        try:
            for role_def in self.auth_client.role_definitions.list(
                scope=scope,
                filter=f"roleType eq '{role_type}'" if role_type else None,
            ):
                roles.append(RoleDefinitionInfo(
                    id=role_def.id,
                    name=role_def.role_name,
                    description=role_def.description,
                    role_type=role_def.role_type,
                    permissions=[p.as_dict() for p in role_def.permissions],
                    assignable_scopes=role_def.assignable_scopes,
                    is_custom=role_def.role_type == "CustomRole",
                ))
        except HttpResponseError as e:
            logger.error(f"Failed to list role definitions: {e}")
            raise

        return roles

    def create_custom_role(
        self,
        name: str,
        description: str,
        permissions: List[Dict[str, Any]],
        assignable_scopes: List[str],
        scope: str,
    ) -> RoleDefinitionInfo:
        """
        Create a custom role definition.

        Args:
            name: Custom role name
            description: Role description
            permissions: List of permission dicts with 'actions', 'notActions', 'dataActions', 'notDataActions'
            assignable_scopes: List of scopes where role can be assigned
            scope: Scope to create role (management group or subscription)

        Returns:
            RoleDefinitionInfo of created role
        """
        from azure.mgmt.authorization.models import RoleDefinitionCreateParameters

        # Build permissions
        permissions = []
        for perm in permissions:
            permissions.append(Permission(
                actions=perm.get("actions", []),
                not_actions=perm.get("notActions", []),
                data_actions=perm.get("dataActions", []),
                not_data_actions=perm.get("notDataActions", []),
            ))

        properties = RoleDefinitionProperties(
            role_name=name,
            description=description,
            type="CustomRole",
            permissions=permissions,
            assignable_scopes=assignable_scopes,
        )

        parameters = RoleDefinitionCreateParameters(properties=properties)

        try:
            role_def = self.auth_client.role_definitions.create_or_update(
                scope=scope,
                role_definition_id=str(uuid.uuid4()),
                parameters=parameters,
            )

            logger.info(f"Created custom role: {name}")

            return RoleDefinitionInfo(
                id=role_def.id,
                name=role_def.role_name,
                description=role_def.description,
                role_type=role_def.role_type,
                permissions=[p.as_dict() for p in role_def.permissions],
                assignable_scopes=role_def.assignable_scopes,
                is_custom=True,
            )
        except HttpResponseError as e:
            logger.error(f"Failed to create custom role: {e}")
            raise

    def delete_custom_role(self, role_definition_id: str, scope: str) -> bool:
        """Delete a custom role definition."""
        try:
            self.auth_client.role_definitions.delete(
                scope=scope,
                role_definition_id=role_definition_id,
            )
            logger.info(f"Deleted custom role: {role_definition_id}")
            return True
        except ResourceNotFoundError:
            logger.warning(f"Custom role {role_definition_id} not found")
            return False
        except HttpResponseError as e:
            logger.error(f"Failed to delete custom role: {e}")
            raise

    # ==================== Permission Checking ====================

    def check_permission(
        self,
        principal_id: str,
        action: str,
        scope: str,
    ) -> bool:
        """
        Check if a principal has a specific permission at a scope.

        Args:
            principal_id: Principal object ID
            action: Action to check (e.g., "Microsoft.Storage/storageAccounts/write")
            scope: Scope to check

        Returns:
            True if principal has permission
        """
        assignments = self.get_role_assignments_for_principal(principal_id, scope)

        for assignment in assignments:
            role_def = self._get_role_definition(assignment.role_definition_id)
            if self._has_action_in_role(action, role_def):
                return True

        return False

    def _has_action_in_role(self, action: str, role_def: RoleDefinitionInfo) -> bool:
        """Check if an action is allowed by a role definition."""
        for permission in role_def.permissions:
            actions = permission.get("actions", [])
            not_actions = permission.get("notActions", [])
            data_actions = permission.get("dataActions", [])
            not_data_actions = permission.get("notDataActions", [])

            # Check allow lists
            if action in actions or action in data_actions:
                # Check deny lists
                if action not in not_actions and action not in not_data_actions:
                    return True

        return False

    def get_permissions_for_principal(
        self,
        principal_id: str,
        scope: Optional[str] = None,
    ) -> Set[str]:
        """
        Get all permissions for a principal at a scope.

        Returns:
            Set of action strings
        """
        assignments = self.get_role_assignments_for_principal(principal_id, scope)
        permissions = set()

        for assignment in assignments:
            role_def = self._get_role_definition(assignment.role_definition_id)
            for permission in role_def.permissions:
                permissions.update(permission.get("actions", []))
                permissions.update(permission.get("dataActions", []))

        return permissions

    # ==================== Conditional Access / ABAC ====================

    def create_conditional_assignment(
        self,
        principal_id: str,
        role_name: Union[str, BuiltInRole],
        scope: str,
        condition: str,
        condition_version: str = "2.0",
    ) -> RoleAssignmentInfo:
        """
        Create a conditional role assignment (ABAC).

        Example condition:
            "@Resource[Microsoft.Storage/storageAccounts/blobServices/containers:ContainerName] StringEquals 'mycontainer'"

        Args:
            principal_id: Principal object ID
            role_name: Role name
            scope: Assignment scope
            condition: ABAC condition expression
            condition_version: Condition version (default: "2.0")
        """
        return self.assign_role(
            principal_id=principal_id,
            role_name=role_name,
            scope=scope,
            condition=condition,
            condition_version=condition_version,
        )

    def list_conditional_assignments(self, scope: str) -> List[RoleAssignmentInfo]:
        """List all conditional role assignments at a scope."""
        assignments = self.list_role_assignments(scope=scope)
        return [a for a in assignments if a.condition]

    # ==================== Scope Helpers ====================

    @staticmethod
    def build_subscription_scope(subscription_id: str) -> str:
        """Build subscription scope."""
        return f"/subscriptions/{subscription_id}"

    @staticmethod
    def build_resource_group_scope(subscription_id: str, rg_name: str) -> str:
        """Build resource group scope."""
        return f"/subscriptions/{subscription_id}/resourceGroups/{rg_name}"

    @staticmethod
    def build_resource_scope(
        subscription_id: str,
        rg_name: str,
        resource_provider: str,
        resource_type: str,
        resource_name: str,
    ) -> str:
        """Build resource scope."""
        return f"/subscriptions/{subscription_id}/resourceGroups/{rg_name}/providers/{resource_provider}/{resource_type}/{resource_name}"

    @staticmethod
    def build_management_group_scope(mg_name: str) -> str:
        """Build management group scope."""
        return f"/providers/Microsoft.Management/managementGroups/{mg_name}"

    def parse_scope(self, scope: str) -> Dict[str, Any]:
        """Parse scope string into components."""
        parts = scope.strip("/").split("/")

        result = {"type": "unknown", "components": {}}

        if parts[0] == "subscriptions":
            result["type"] = "subscription"
            result["components"]["subscription_id"] = parts[1]

            if len(parts) > 2 and parts[2] == "resourceGroups":
                result["type"] = "resourceGroup"
                result["components"]["resource_group"] = parts[3]

                if len(parts) > 4 and parts[4] == "providers":
                    result["type"] = "resource"
                    result["components"]["provider"] = parts[5]
                    result["components"]["resource_type"] = parts[6]
                    result["components"]["resource_name"] = "/".join(parts[7:])

        elif parts[0] == "providers" and parts[1] == "Microsoft.Management":
            result["type"] = "managementGroup"
            result["components"]["management_group"] = parts[3]

        return result

    # ==================== Service Principal Management ====================

    def create_service_principal(
        self,
        display_name: str,
        description: Optional[str] = None,
        years_valid: int = 2,
    ) -> Dict[str, Any]:
        """
        Create a service principal (app registration + service principal).

        Note: This requires Microsoft Graph API permissions.
        For full implementation, use azure-graph or msgraph SDK.

        Args:
            display_name: Application display name
            description: Optional description
            years_valid: Credential validity in years

        Returns:
            Dict with app_id, object_id, client_secret
        """
        # This requires Microsoft Graph API
        # Placeholder for implementation with msgraph-sdk
        logger.warning("Service principal creation requires Microsoft Graph API. Use Azure CLI or Portal.")
        return {
            "message": "Use Azure CLI: az ad sp create-for-rbac --name <name> --role <role> --scope <scope>",
        }

    def rotate_sp_credential(
        self,
        app_id: str,
        years_valid: int = 2,
    ) -> Dict[str, Any]:
        """Rotate service principal credential."""
        # Requires Microsoft Graph API
        logger.warning("Credential rotation requires Microsoft Graph API.")
        return {
            "message": "Use Azure CLI: az ad sp credential reset --id <app-id>",
        }

    # ==================== Utility Methods ====================

    def get_role_definition(self, role_definition_id: str) -> RoleDefinitionInfo:
        """Get role definition by ID (with caching)."""
        if role_definition_id in self._role_definition_cache:
            return self._role_definition_cache[role_definition_id]

        # Try to get from subscription scope
        try:
            role_def = self.auth_client.role_definitions.get(
                scope=f"/subscriptions/{self.subscription_id}",
                role_definition_id=role_definition_id,
            )
            info = RoleDefinitionInfo(
                id=role_def.id,
                name=role_def.role_name,
                description=role_def.description,
                role_type=role_def.role_type,
                permissions=[p.as_dict() for p in role_def.permissions],
                assignable_scopes=role_def.assignable_scopes,
                is_custom=role_def.role_type == "CustomRole",
            )
            self._role_definition_cache[role_definition_id] = info
            return info
        except Exception:
            # Return minimal info
            return RoleDefinitionInfo(
                id=role_definition_id,
                name=role_definition_id.split("/")[-1],
                description="",
                role_type="Unknown",
                permissions=[],
                assignable_scopes=[],
            )

    def get_effective_permissions(
        self,
        principal_id: str,
        scope: str,
    ) -> Dict[str, Any]:
        """
        Get effective permissions for a principal at a scope.

        Returns combined permissions from all role assignments.
        """
        assignments = self.get_role_assignments_for_principal(principal_id, scope)

        all_permissions = {
            "actions": set(),
            "notActions": set(),
            "dataActions": set(),
            "notDataActions": set(),
        }

        role_details = []

        for assignment in assignments:
            role_def = self._get_role_definition(assignment.role_definition_id)
            role_details.append({
                "role_name": assignment.role_name,
                "role_id": assignment.role_definition_id,
                "scope": assignment.scope,
                "condition": assignment.condition,
            })

            for perm in role_def.permissions:
                for key in ["actions", "notActions", "dataActions", "notDataActions"]:
                    if key in perm:
                        all_permissions[key].update(perm[key])

        return {
            "principal_id": principal_id,
            "scope": scope,
            "role_assignments": role_details,
            "effective_permissions": {k: list(v) for k, v in all_permissions.items()},
        }


# ==================== Factory ====================

def get_rbac_manager(
    subscription_id: Optional[str] = None,
    credential: Optional[Any] = None,
) -> AzureRBAC:
    """Factory function to create AzureRBAC instance."""
    return AzureRBAC(subscription_id=subscription_id, credential=credential)


# ==================== Permission Helpers ====================

def require_azure_permission(*actions: str, scope: str = None):
    """
    FastAPI dependency to require Azure permissions.

    Usage:
        @app.get("/storage/write")
        async def write_blob(user: dict = Depends(require_azure_permission(
            "Microsoft.Storage/storageAccounts/blobServices/containers/write",
            scope="/subscriptions/.../resourceGroups/my-rg"
        ))):
            return {"message": "Has write permission"}
    """
    from fastapi import Depends, HTTPException, Request

    def permission_checker(request: Request):
        rbac = get_rbac_manager()
        user = getattr(request.state, "user", None)

        if not user:
            raise HTTPException(status_code=401, detail="Not authenticated")

        principal_id = user.get("user_id")
        if not principal_id:
            raise HTTPException(status_code=401, detail="User ID not found")

        scope_to_check = scope or f"/subscriptions/{rbac.subscription_id}"

        for action in actions:
            if not rbac.check_permission(principal_id, action, scope_to_check):
                raise HTTPException(
                    status_code=403,
                    detail=f"Missing required permission: {action}",
                )

        return True

    return Depends(permission_checker)