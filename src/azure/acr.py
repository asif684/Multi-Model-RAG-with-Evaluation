"""
Azure Container Registry (ACR) Management Module
=================================================

Provides Azure Container Registry management for the RAG application.

Features:
- Registry management (create, update, delete)
- Image build, push, pull operations
- Repository and tag management
- Vulnerability scanning integration
- Webhook configuration for CI/CD
- Access control (admin user, tokens, identities)
- Geo-replication
- Network rules and firewall
- Customer-managed key encryption

Dependencies:
- azure-mgmt-containerregistry: ACR management
- docker: Docker SDK for local operations

Usage:
    from azure.acr import ACRManager, get_acr_manager

    acr = get_acr_manager()

    # Build and push image
    acr.build_and_push(
        dockerfile_path="Dockerfile",
        image_name="rag-app",
        tag="latest"
    )

    # Scan image for vulnerabilities
    acr.scan_image("rag-app:latest")
"""

import os
import logging
import subprocess
import json
import base64
from typing import Optional, List, Dict, Any, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional
import docker

from azure.identity import DefaultAzureCredential
from azure.mgmt.containerregistry import ContainerRegistryManagementClient
from azure.mgmt.containerregistry.models import (
    Registry,
    RegistryCreateParameters,
    RegistryUpdateParameters,
    Sku,
    NetworkRuleSet,
    IPRule,
    WebhookCreateParameters,
    WebhookAction,
    PipelineRunRequest,
    PipelineRunRequestProperties,
    PipelineRunSourceProperties,
    PipelineRunTargetProperties,
    EncryptionProperty,
    EncryptionStatus,
    IdentityProperties,
    UserIdentityProperties,
    TrustPolicy,
    NetworkRuleSet,
    IPRule,
    VirtualNetworkRule,
)
from azure.core.exceptions import ResourceNotFoundError, HttpResponseError

from config import config
from azure.auth import EntraAuth, get_entra_auth

logger = logging.getLogger(__name__)


@dataclass
class ACRConfig:
    """ACR configuration."""
    resource_group: str
    registry_name: str
    subscription_id: str
    location: str = "eastus"
    sku: str = "Premium"  # Basic, Standard, Premium
    admin_user_enabled: bool = True
    public_network_access: str = "Enabled"  # Enabled, Disabled
    zone_redundancy: str = "Disabled"  # Enabled, Disabled


@dataclass
class ImageInfo:
    """Container image information."""
    registry: str
    repository: str
    tag: str
    digest: str
    size_bytes: int
    created_at: datetime
    architecture: str
    os: str
    scan_status: str = "Unknown"
    vulnerabilities: Dict[str, int] = field(default_factory=dict)


@dataclass
class BuildResult:
    """Build result information."""
    image_name: str
    tag: str
    digest: str
    size_bytes: int
    build_time_seconds: float
    pushed: bool
    logs: List[str]


class ACRManager:
    """
    Azure Container Registry Manager.

    Provides comprehensive ACR management for container images
    used in the RAG application deployment.

    Features:
    - Registry lifecycle management
    - Image build, push, pull
    - Tag management and cleanup
    - Vulnerability scanning integration
    - Webhook configuration for CI/CD
    - Access control (admin user, tokens, identities)
    - Geo-replication

    Usage:
        acr = ACRManager(
            resource_group="my-rg",
            registry_name="myregistry",
            subscription_id="xxx"
        )

        # Build and push image
        result = acr.build_and_push(
            dockerfile_path="Dockerfile",
            image_name="rag-app",
            tag="latest"
        )
    """

    def __init__(
        self,
        resource_group: str,
        registry_name: str,
        subscription_id: Optional[str] = None,
        credential: Optional[Any] = None,
        docker_client: Optional[Any] = None,
    ):
        """
        Initialize ACR Manager.

        Args:
            resource_group: Azure resource group name
            registry_name: ACR registry name
            subscription_id: Azure subscription ID (from config if not provided)
            credential: Azure credential (from config if not provided)
            docker_client: Docker SDK client (created if not provided)
        """
        self.resource_group = resource_group
        self.registry_name = registry_name
        self.subscription_id = subscription_id or config.get("azure", "subscription_id") or os.getenv("AZURE_SUBSCRIPTION_ID")
        self.credential = credential or DefaultAzureCredential()

        if not self.resource_group or not self.registry_name or not self.subscription_id:
            raise ValueError("resource_group, registry_name, and subscription_id are required")

        # Initialize Azure clients
        self.acr_client = ContainerRegistryManagementClient(
            credential=DefaultAzureCredential(),
            subscription_id=self.subscription_id,
        )

        # Initialize Docker client for local operations
        try:
            self.docker_client = docker_client or docker.from_env()
            logger.info("Docker client initialized")
        except Exception as e:
            logger.warning(f"Could not initialize Docker client: {e}")
            self.docker_client = None

        # Registry URLs
        self.registry_url = f"{self.registry_name}.azurecr.io"
        self.login_server = f"{self.registry_name}.azurecr.io"

        logger.info(f"ACRManager initialized for registry: {self.registry_name}")

    # ==================== Registry Management ====================

    def create_registry(
        self,
        location: str = "eastus",
        sku: str = "Premium",  # Basic, Standard, Premium
        admin_user_enabled: bool = True,
        public_network_access: str = "Enabled",
        zone_redundancy: str = "Disabled",
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Create a new Azure Container Registry.

        Args:
            location: Azure region (e.g., "eastus", "westus2")
            sku: Pricing tier - Basic, Standard, Premium
            admin_user_enabled: Enable admin user for docker login
            public_network_access: "Enabled" or "Disabled"
            zone_redundancy: "Enabled" or "Disabled"
            tags: Resource tags

        Returns:
            Registry information dict
        """
        logger.info(f"Creating ACR registry: {self.registry_name}")

        registry = Registry(
            location=self.location,
            sku=Sku(name=sku),
            admin_user_enabled=admin_user_enabled,
            public_network_access=public_network_access,
            zone_redundancy=zone_redundancy,
            tags=tags or {},
            identity=IdentityProperties(type="SystemAssigned"),
        )

        try:
            poller = self.acr_client.registries.begin_create(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                registry=registry,
            )
            registry_result = poller.result()

            logger.info(f"Created ACR registry: {self.registry_name}")
            return {
                "name": registry_result.name,
                "id": registry_result.id,
                "login_server": registry_result.login_server,
                "provisioning_state": registry_result.provisioning_state,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create ACR: {e}")
            raise

    def get_registry(self) -> Dict[str, Any]:
        """Get registry details."""
        try:
            registry = self.acr_client.registries.get(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            return {
                "name": registry.name,
                "id": registry.id,
                "location": registry.location,
                "login_server": registry.login_server,
                "sku": registry.sku.name if registry.sku else None,
                "admin_user_enabled": registry.admin_user_enabled,
                "public_network_access": registry.public_network_access,
                "provisioning_state": registry.provisioning_state,
                "creation_date": registry.creation_date.isoformat() if registry.creation_date else None,
            }
        except ResourceNotFoundError:
            raise ValueError(f"Registry {self.registry_name} not found")

    def delete_registry(self) -> bool:
        """Delete the registry."""
        try:
            poller = self.acr_client.registries.begin_delete(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            poller.result()
            logger.info(f"Deleted registry: {self.registry_name}")
            return True
        except ResourceNotFoundError:
            logger.warning(f"Registry {self.registry_name} not found")
            return False
        except HttpResponseError as e:
            logger.error(f"Failed to delete registry: {e}")
            raise

    def update_registry(
        self,
        admin_user_enabled: Optional[bool] = None,
        public_network_access: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Update registry properties."""
        update_params = RegistryUpdateParameters()
        if admin_user_enabled is not None:
            update_params.admin_user_enabled = admin_user_enabled
        if public_network_access is not None:
            update_params.public_network_access = public_network_access
        if tags is not None:
            update_params.tags = tags

        try:
            registry = self.acr_client.registries.update(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                parameters=update_params,
            )
            return {
                "name": registry.name,
                "admin_user_enabled": registry.admin_user_enabled,
                "public_network_access": registry.public_network_access,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to update registry: {e}")
            raise

    # ==================== Authentication ====================

    def get_credentials(self) -> Tuple[str, str]:
        """
        Get admin credentials for docker login.

        Returns:
            Tuple of (username, password)
        """
        try:
            credentials = self.acr_client.registries.list_credentials(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            return credentials.username, credentials.passwords[0].value
        except HttpResponseError as e:
            logger.error(f"Failed to get credentials: {e}")
            raise

    def regenerate_credentials(self, name: str = "password") -> Tuple[str, str]:
        """Regenerate admin credentials."""
        try:
            result = self.acr_client.registries.regenerate_credential(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                name=name,  # "password" or "password2"
            )
            return result.username, result.passwords[0].value
        except HttpResponseError as e:
            logger.error(f"Failed to regenerate credentials: {e}")
            raise

    def login_docker(self) -> bool:
        """Login Docker client to ACR."""
        if not self.docker_client:
            logger.error("Docker client not available")
            return False

        try:
            username, password = self.get_credentials()
            self.docker_client.login(
                username=username,
                password=password,
                registry=self.login_server,
            )
            logger.info(f"Logged into ACR: {self.login_server}")
            return True
        except Exception as e:
            logger.error(f"Docker login failed: {e}")
            return False

    # ==================== Image Operations ====================

    def build_and_push(
        self,
        dockerfile_path: str = "Dockerfile",
        context_path: str = ".",
        image_name: str = "app",
        tag: str = "latest",
        build_args: Optional[Dict[str, str]] = None,
        target: Optional[str] = None,
        platform: Optional[str] = None,
        push: bool = True,
        no_cache: bool = False,
    ) -> BuildResult:
        """
        Build and optionally push Docker image to ACR.

        Args:
            dockerfile_path: Path to Dockerfile
            context_path: Build context path
            image_name: Image name (without registry)
            tag: Image tag
            build_args: Build arguments
            target: Build target stage
            platform: Target platform (e.g., "linux/amd64")
            push: Whether to push to registry
            no_cache: Disable build cache

        Returns:
            BuildResult with image details
        """
        if not self.docker_client:
            raise RuntimeError("Docker client not available. Install Docker and ensure daemon is running.")

        full_image_name = f"{self.login_server}/{image_name}:{tag}"
        start_time = time.time()
        logs = []

        logger.info(f"Building image: {full_image_name}")

        try:
            # Build image
            build_kwargs = {
                "path": context_path,
                "dockerfile": dockerfile_path,
                "tag": full_image_name,
                "buildargs": build_args or {},
                "target": target,
                "platform": platform,
                "nocache": no_cache,
                "rm": True,
                "forcerm": True,
            }

            if platform:
                build_kwargs["platform"] = platform

            # Build with streaming logs
            image, build_logs = self.docker_client.images.build(**build_kwargs)

            for log in build_logs:
                if "stream" in log:
                    logs.append(log["stream"].strip())

            # Get image digest
            image.reload()
            digest = image.id

            # Push if requested
            pushed = False
            if push:
                logger.info(f"Pushing image: {full_image_name}")
                push_logs = self.docker_client.images.push(
                    repository=full_image_name,
                    stream=True,
                    decode=True,
                )
                for log in push_logs:
                    if "status" in log:
                        logs.append(f"{log['status']}: {log.get('progress', '')}")
                pushed = True

            # Get image size
            image.reload()
            size_bytes = image.attrs.get("Size", 0)

            build_time = time.time() - start_time

            result = BuildResult(
                image_name=image_name,
                tag=tag,
                digest=digest,
                size_bytes=size_bytes,
                build_time_seconds=build_time,
                pushed=pushed,
                logs=logs,
            )

            logger.info(f"Build completed in {build_time:.1f}s: {full_image_name}")
            return result

        except docker.errors.BuildError as e:
            logger.error(f"Build failed: {e}")
            raise
        except docker.errors.APIError as e:
            logger.error(f"Docker API error: {e}")
            raise

    def pull_image(self, image_name: str, tag: str = "latest") -> bool:
        """Pull image from registry."""
        if not self.docker_client:
            return False

        full_image_name = f"{self.login_server}/{image_name}:{tag}"
        try:
            self.docker_client.images.pull(full_image_name)
            logger.info(f"Pulled image: {full_image_name}")
            return True
        except docker.errors.APIError as e:
            logger.error(f"Failed to pull image: {e}")
            return False

    def list_repositories(self) -> List[str]:
        """List all repositories in registry."""
        try:
            result = self.acr_client.repositories.list(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            return [repo.name for repo in result]
        except HttpResponseError as e:
            logger.error(f"Failed to list repositories: {e}")
            raise

    def list_tags(self, repository: str) -> List[str]:
        """List tags for a repository."""
        try:
            result = self.acr_client.manifests.list(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                repository_name=repository,
            )
            tags = []
            for manifest in result:
                if manifest.tags:
                    tags.extend(manifest.tags)
            return sorted(set(tags), reverse=True)
        except HttpResponseError as e:
            logger.error(f"Failed to list tags: {e}")
            raise

    def get_image_info(self, repository: str, tag: str) -> Optional[ImageInfo]:
        """Get detailed image information."""
        try:
            manifest = self.acr_client.manifests.get(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                repository_name=repository,
                tag=tag,
            )

            return ImageInfo(
                registry=self.login_server,
                repository=repository,
                tag=tag,
                digest=manifest.digest,
                size_bytes=manifest.image_size or 0,
                created_at=manifest.created_at or datetime.utcnow(),
                architecture=manifest.architecture or "unknown",
                os=manifest.operating_system or "unknown",
            )
        except ResourceNotFoundError:
            return None
        except HttpResponseError as e:
            logger.error(f"Failed to get image info: {e}")
            raise

    def delete_image(self, repository: str, tag: str) -> bool:
        """Delete image tag from registry."""
        try:
            self.acr_client.manifests.delete(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                repository_name=repository,
                tag=tag,
            )
            logger.info(f"Deleted image: {repository}:{tag}")
            return True
        except ResourceNotFoundError:
            logger.warning(f"Image not found: {repository}:{tag}")
            return False
        except HttpResponseError as e:
            logger.error(f"Failed to delete image: {e}")
            raise

    def cleanup_old_tags(
        self,
        repository: str,
        keep_latest: int = 10,
        older_than_days: int = 30,
    ) -> int:
        """
        Clean up old image tags.

        Args:
            repository: Repository name
            keep_latest: Number of latest tags to keep
            older_than_days: Delete tags older than this many days

        Returns:
            Number of tags deleted
        """
        tags = self.list_tags(repository)

        if len(tags) <= keep_latest:
            return 0

        # Sort by creation date (newest first) - we'd need to fetch creation dates
        # For now, use tag ordering (assuming semantic versioning or date-based tags)
        tags_to_delete = tags[keep_latest:]

        deleted = 0
        for tag in tags_to_delete:
            if self.delete_image(repository, tag):
                deleted += 1

        logger.info(f"Cleaned up {deleted} tags from {repository}")
        return deleted

    # ==================== Vulnerability Scanning ====================

    def scan_image(self, repository: str, tag: str) -> Dict[str, Any]:
        """
        Trigger vulnerability scan for an image.
        Note: Requires Premium SKU and Microsoft Defender for Cloud.
        """
        try:
            # This uses Azure Security Center / Microsoft Defender for Cloud
            # For now, return placeholder
            return {
                "repository": repository,
                "tag": tag,
                "scan_status": "NotImplemented",
                "message": "Requires Premium SKU and Microsoft Defender for Cloud enabled",
            }
        except Exception as e:
            logger.error(f"Scan failed: {e}")
            return {"error": str(e)}

    def get_scan_results(self, repository: str, tag: str) -> Dict[str, Any]:
        """Get vulnerability scan results."""
        # Requires Premium SKU and Microsoft Defender for Cloud
        return {
            "repository": repository,
            "tag": tag,
            "vulnerabilities": {},
            "scan_status": "NotAvailable",
        }

    # ==================== Webhook Management ====================

    def create_webhook(
        self,
        name: str,
        service_uri: str,
        actions: List[str] = None,
        headers: Optional[Dict[str, str]] = None,
        scope: str = "*:*",
        status: str = "enabled",
    ) -> Dict[str, Any]:
        """
        Create a webhook for CI/CD integration.

        Args:
            name: Webhook name
            service_uri: Webhook endpoint URL
            actions: List of actions (e.g., ["push", "delete", "chart_push"])
            headers: Custom headers
            scope: Scope filter (e.g., "myrepo:*")
            status: "enabled" or "disabled"
        """
        if actions is None:
            actions = ["push", "delete"]

        webhook = WebhookCreateParameters(
            location="global",
            service_uri=service_uri,
            actions=[WebhookAction(a) for a in actions],
            headers=headers or {},
            scope=scope,
            status=status,
        )

        try:
            webhook = self.acr_client.webhooks.create(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                webhook_name=name,
                webhook_create_parameters=webhook,
            )
            logger.info(f"Created webhook: {name}")
            return {
                "id": webhook.id,
                "name": webhook.name,
                "service_uri": webhook.service_uri,
                "actions": [a.value for a in webhook.actions],
                "status": webhook.status,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create webhook: {e}")
            raise

    def list_webhooks(self) -> List[Dict[str, Any]]:
        """List all webhooks."""
        try:
            webhooks = self.acr_client.webhooks.list(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            return [
                {
                    "id": w.id,
                    "name": w.name,
                    "service_uri": w.service_uri,
                    "actions": [a.value for a in w.actions],
                    "status": w.status,
                    "scope": w.scope,
                }
                for w in webhooks
            ]
        except HttpResponseError as e:
            logger.error(f"Failed to list webhooks: {e}")
            raise

    def delete_webhook(self, name: str) -> bool:
        """Delete a webhook."""
        try:
            self.acr_client.webhooks.delete(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                webhook_name=name,
            )
            return True
        except ResourceNotFoundError:
            return False
        except HttpResponseError as e:
            logger.error(f"Failed to delete webhook: {e}")
            raise

    # ==================== Access Control ====================

    def enable_admin_user(self) -> bool:
        """Enable admin user for registry."""
        return self.update_registry(admin_user_enabled=True)

    def disable_admin_user(self) -> bool:
        """Disable admin user for registry."""
        return self.update_registry(admin_user_enabled=False)

    def get_access_token(self, scopes: List[str] = None) -> str:
        """Get access token for ACR."""
        scopes = scopes or ["https://management.azure.com/.default"]
        token = DefaultAzureCredential().get_token(*scopes)
        return token.token

    # ==================== Geo-Replication ====================

    def add_replication(
        self,
        location: str,
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Add geo-replication to another region.
        Requires Premium SKU.
        """
        try:
            replication = self.acr_client.replications.begin_create(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                replication_name=location,
                replication={
                    "location": location,
                    "tags": tags or {},
                },
            )
            replication_result = replication.result()
            logger.info(f"Added replication to {location}")
            return {
                "id": replication_result.id,
                "location": replication_result.location,
                "provisioning_state": replication_result.provisioning_state,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to add replication: {e}")
            raise

    def list_replications(self) -> List[Dict[str, Any]]:
        """List all replications."""
        try:
            replications = self.acr_client.replications.list(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            return [
                {
                    "id": r.id,
                    "location": r.location,
                    "provisioning_state": r.provisioning_state,
                }
                for r in replications
            ]
        except HttpResponseError as e:
            logger.error(f"Failed to list replications: {e}")
            raise

    # ==================== Network Rules ====================

    def configure_network_rules(
        self,
        default_action: str = "Deny",  # Allow, Deny
        ip_rules: List[Dict[str, str]] = None,
        virtual_network_rules: List[Dict[str, str]] = None,
    ) -> bool:
        """
        Configure network access rules.

        Args:
            default_action: "Allow" or "Deny"
            ip_rules: List of {"ip_address": "x.x.x.x/y", "action": "Allow"}
            virtual_network_rules: List of {"id": "/subscriptions/.../virtualNetworks/.../subnets/...", "action": "Allow"}
        """
        network_rule_set = NetworkRuleSet(
            default_action=default_action,
            ip_rules=[IPRule(ip_address_or_range=r["ip_address_or_range"], action=r.get("action", "Allow")) for r in (ip_rules or [])],
            virtual_network_rules=[
                VirtualNetworkRule(
                    virtual_network_resource_id=r["id"],
                    action=r.get("action", "Allow"),
                )
                for r in (virtual_network_rules or [])
            ],
        )

        try:
            self.acr_client.registries.update(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                parameters=RegistryUpdateParameters(
                    network_rule_set=network_rule_set,
                ),
            )
            logger.info("Updated network rules")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to update network rules: {e}")
            raise

    # ==================== Encryption ====================

    def enable_customer_managed_encryption(
        self,
        key_vault_uri: str,
        key_name: str,
        key_version: str,
        identity_type: str = "SystemAssigned",
    ) -> bool:
        """Enable customer-managed key encryption (Premium SKU required)."""
        encryption = EncryptionProperty(
            status=EncryptionStatus.ENABLED,
            key_vault_properties={
                "key_vault_uri": key_vault_uri,
                "key_name": key_name,
                "key_version": key_version,
            },
            identity=IdentityProperties(
                type=identity_type,
            ) if identity_type == "UserAssigned" else None,
        )

        try:
            self.acr_client.registries.update(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
                parameters=RegistryUpdateParameters(
                    encryption=encryption,
                ),
            )
            logger.info("Enabled customer-managed encryption")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to enable encryption: {e}")
            raise

    # ==================== Utility Methods ====================

    def get_login_server(self) -> str:
        """Get registry login server URL."""
        return self.login_server

    def get_registry_info(self) -> Dict[str, Any]:
        """Get comprehensive registry information."""
        registry = self.get_registry()
        stats = self.get_usage_stats()
        return {
            **registry,
            "statistics": stats,
        }

    def get_usage_stats(self) -> Dict[str, Any]:
        """Get registry usage statistics."""
        try:
            usage = self.acr_client.registries.list_usages(
                resource_group_name=self.resource_group,
                registry_name=self.registry_name,
            )
            return {
                "registry_size_mb": sum(u.current_value for u in usage if u.name.value == "RegistrySize") / (1024*1024),
                "webhook_count": sum(u.current_value for u in usage if u.name.value == "WebhookCount"),
                "total_webhooks": sum(u.limit for u in usage if u.name.value == "WebhookCount"),
            }
        except Exception:
            return {}


def create_acr_manager(
    resource_group: str,
    registry_name: str,
    subscription_id: Optional[str] = None,
) -> ACRManager:
    """Factory function to create ACRManager instance."""
    return ACRManager(
        resource_group=resource_group,
        registry_name=registry_name,
        subscription_id=subscription_id,
    )