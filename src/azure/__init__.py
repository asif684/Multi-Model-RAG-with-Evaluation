"""
Azure integration module for Multi-Model RAG.

Provides Azure cloud integration including:
- Entra ID (Azure AD) authentication
- Role-Based Access Control (RBAC)
- Azure Container Registry (ACR) management
- Virtual Machine / VM Scale Set deployment
"""

from .auth import EntraAuth, get_entra_auth, init_entra_auth
from .rbac import AzureRBAC, BuiltInRole, get_rbac_manager
from .acr import ACRManager, create_acr_manager
from .vm import VMManager, VMConfig, NetworkConfig, VMScaleSetConfig, get_vm_manager

__all__ = [
    # Auth
    "EntraAuth",
    "get_entra_auth",
    "init_entra_auth",
    # RBAC
    "AzureRBAC",
    "BuiltInRole",
    "get_rbac_manager",
    # ACR
    "ACRManager",
    "create_acr_manager",
    # VM/VMSS
    "VMManager",
    "VMConfig",
    "NetworkConfig",
    "VMScaleSetConfig",
    "get_vm_manager",
]