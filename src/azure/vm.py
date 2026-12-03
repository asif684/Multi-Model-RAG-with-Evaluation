"""
Azure Virtual Machine Deployment Module
=======================================

Provides Azure Virtual Machine deployment for the RAG application.

Features:
- VM creation with custom images or marketplace images
- VMSS (Virtual Machine Scale Sets) for auto-scaling
- Network configuration (VNet, Subnet, NSG, Public IP)
- Managed disks and encryption
- Extensions (Custom Script, Docker, Monitoring)
- Availability sets and zones
- Spot instances for cost optimization
- SSH key management

Dependencies:
- azure-mgmt-compute: Compute management
- azure-mgmt-network: Network management
- azure-mgmt-resource: Resource management

Usage:
    from azure.vm import VMManager, get_vm_manager

    vm = get_vm_manager()

    # Create VM for RAG app
    vm.create_vm(
        name="rag-app-vm",
        resource_group="my-rg",
        size="Standard_D4s_v3",
        image="Ubuntu2204",
        admin_username="azureuser",
        ssh_key_path="~/.ssh/id_rsa.pub"
    )

    # Or create VMSS for auto-scaling
    vm.create_vmss(
        name="rag-app-vmss",
        resource_group="my-rg",
        instance_count=3,
        max_instances=10
    )
"""

import os
import logging
import subprocess
import json
import base64
import time
from typing import Optional, List, Dict, Any, Union
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

from azure.identity import DefaultAzureCredential
from azure.mgmt.compute import ComputeManagementClient
from azure.mgmt.compute.models import (
    VirtualMachine,
    VirtualMachineScaleSet,
    VirtualMachineScaleSetVM,
    HardwareProfile,
    OSProfile,
    NetworkProfile,
    StorageProfile,
    ImageReference,
    OSDisk,
    DiskCreateOptionTypes,
    NetworkInterfaceReference,
    SubResource,
    VirtualMachineScaleSetOSProfile,
    VirtualMachineScaleSetStorageProfile,
    VirtualMachineScaleSetNetworkProfile,
    VirtualMachineScaleSetIPConfiguration,
    Subnet,
    SubResource,
    VirtualMachineScaleSetExtension,
    VirtualMachineExtension,
    RunCommandInputParameter,
    RunCommandDocument,
    OSProfile,
    LinuxConfiguration,
    SSHConfiguration,
    SSHPublicKey,
    NetworkInterface,
    NetworkInterfaceIPConfiguration,
    PublicIPAddress,
    PublicIPAddressSku,
    PublicIPAllocationMethod,
    NetworkSecurityGroup,
    SecurityRule,
    Access,
    Direction,
    Subnet,
    VirtualNetwork,
    AddressSpace,
    NetworkSecurityGroup,
    SecurityRule,
    Access,
    Direction,
    AvailabilitySet,
    VirtualMachineScaleSetSku,
    VirtualMachineScaleSetProperties,
    VirtualMachineScaleSetUpgradePolicy,
    UpgradeMode,
    RollingUpgradePolicy,
    VirtualMachineExtension,
    VirtualMachineScaleSetExtension,
    Publisher,
    VirtualMachineExtensionInstanceView,
    InstanceViewStatus,
)
from azure.mgmt.network import NetworkManagementClient
from azure.mgmt.resource import ResourceManagementClient
from azure.core.exceptions import ResourceNotFoundError, HttpResponseError
from azure.identity import DefaultAzureCredential

from config import config
from azure.auth import EntraAuth, get_entra_auth

logger = logging.getLogger(__name__)


@dataclass
class VMConfig:
    """VM configuration."""
    name: str
    resource_group: str
    location: str = "eastus"
    vm_size: str = "Standard_D4s_v3"
    admin_username: str = "azureuser"
    ssh_key_path: Optional[str] = None
    admin_password: Optional[str] = None
    image_publisher: str = "Canonical"
    image_offer: str = "0001-com-ubuntu-server-jammy"
    image_sku: str = "22_04-lts-gen2"
    image_version: str = "latest"
    os_disk_size_gb: int = 128
    os_disk_type: str = "Premium_LRS"
    data_disks: List[Dict[str, Any]] = field(default_factory=list)
    network_interface_ids: List[str] = field(default_factory=list)
    availability_set_id: Optional[str] = None
    availability_zone: Optional[str] = None
    tags: Dict[str, str] = field(default_factory=dict)
    custom_data: Optional[str] = None  # cloud-init script


@dataclass
class NetworkConfig:
    """Network configuration for VM."""
    vnet_name: str
    subnet_name: str
    vnet_address_space: str = "10.0.0.0/16"
    subnet_address_prefix: str = "10.0.1.0/24"
    public_ip_name: Optional[str] = None
    public_ip_sku: str = "Standard"
    public_ip_allocation: str = "Static"
    nsg_name: Optional[str] = None
    nsg_rules: List[Dict[str, Any]] = field(default_factory=list)
    private_ip_allocation: str = "Dynamic"
    private_ip_address: Optional[str] = None
    enable_accelerated_networking: bool = False
    dns_servers: List[str] = field(default_factory=list)


@dataclass
class VMScaleSetConfig:
    """VM Scale Set configuration."""
    name: str
    resource_group: str
    location: str = "eastus"
    instance_count: int = 3
    min_instances: int = 1
    max_instances: int = 10
    vm_size: str = "Standard_D4s_v3"
    upgrade_policy_mode: str = "Automatic"
    single_placement_group: bool = True
    overprovision: bool = True
    platform_fault_domain_count: int = 5
    platform_update_domain_count: int = 5
    health_probe_path: str = "/health"
    health_probe_port: int = 8000
    health_probe_interval: int = 15
    unhealthy_threshold: int = 2


class VMManager:
    """
    Azure Virtual Machine Manager.

    Provides VM and VMSS management for deploying
    the RAG application on Azure Virtual Machines.

    Features:
    - VM creation with custom/cloud-init configuration
    - VMSS for auto-scaling
    - Network setup (VNet, Subnet, NSG, Public IP)
    - Managed disks with encryption
    - Extensions (Custom Script, Docker, Monitoring)
    - SSH key management
    - Spot instances for cost savings
    - Availability sets and zones

    Dependencies:
    - azure-mgmt-compute, azure-mgmt-network
    - paramiko for SSH operations

    Usage:
        vm = VMManager(
            subscription_id="xxx",
            resource_group="my-rg",
            location="eastus"
        )

        # Create network
        vm.create_network("my-vnet", "my-subnet")

        # Create VM
        vm.create_vm(
            name="rag-app",
            vm_size="Standard_D4s_v3",
            admin_username="azureuser",
            ssh_key_path="~/.ssh/id_rsa.pub"
        )
    """

    def __init__(
        self,
        subscription_id: Optional[str] = None,
        resource_group: Optional[str] = None,
        location: str = "eastus",
        credential: Optional[Any] = None,
    ):
        """
        Initialize VM Manager.

        Args:
            subscription_id: Azure subscription ID
            resource_group: Default resource group
            location: Azure region
            credential: Azure credential
        """
        self.subscription_id = subscription_id or config.get("azure", "subscription_id") or os.getenv("AZURE_SUBSCRIPTION_ID")
        self.resource_group = resource_group or config.get("azure", "resource_group") or os.getenv("AZURE_RESOURCE_GROUP")
        self.location = location or config.get("azure", "location") or os.getenv("AZURE_LOCATION", "eastus")
        self.credential = credential or DefaultAzureCredential()

        if not self.subscription_id:
            raise ValueError("AZURE_SUBSCRIPTION_ID is required")

        # Initialize management clients
        self.compute_client = ComputeManagementClient(
            credential=DefaultAzureCredential(),
            subscription_id=self.subscription_id,
        )

        self.network_client = NetworkManagementClient(
            credential=DefaultAzureCredential(),
            subscription_id=self.subscription_id,
        )

        self.resource_client = ResourceManagementClient(
            credential=DefaultAzureCredential(),
            subscription_id=self.subscription_id,
        )

        # Ensure resource group exists
        if self.resource_group:
            self._ensure_resource_group()

        logger.info(f"VMManager initialized for subscription: {self.subscription_id}")

    def _ensure_resource_group(self):
        """Ensure resource group exists."""
        try:
            self.resource_client.resource_groups.get(self.resource_group)
        except ResourceNotFoundError:
            logger.info(f"Creating resource group: {self.resource_group}")
            self.resource_client.resource_groups.create_or_update(
                self.resource_group,
                {"location": self.location},
            )

    # ==================== Network Management ====================

    def create_virtual_network(
        self,
        vnet_name: str,
        address_space: str = "10.0.0.0/16",
        subnet_configs: List[Dict[str, Any]] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """
        Create a Virtual Network with subnets.

        Args:
            vnet_name: VNet name
            address_space: CIDR for VNet
            subnet_configs: List of subnet configs with name, address_prefix
            tags: Resource tags

        Returns:
            VNet info dict
        """
        if subnet_configs is None:
            subnet_configs = [
                {"name": "default", "address_prefix": "10.0.1.0/24"}
            ]

        subnets = []
        for subnet_cfg in subnet_configs:
            subnet = Subnet(
                name=subnet_cfg["name"],
                address_prefix=subnet_cfg["address_prefix"],
                network_security_group=None,
            )
            subnets.append(subnet)

        vnet_params = VirtualNetwork(
            location=self.location,
            address_space=AddressSpace(address_prefixes=[address_space]),
            subnets=subnets,
            tags=tags or {},
        )

        try:
            poller = self.network_client.virtual_networks.begin_create_or_update(
                resource_group_name=self.resource_group,
                virtual_network_name=vnet_name,
                parameters=vnet_params,
            )
            vnet = poller.result()

            logger.info(f"Created VNet: {vnet_name}")
            return {
                "id": vnet.id,
                "name": vnet.name,
                "location": vnet.location,
                "address_space": vnet.address_space.address_prefixes,
                "subnets": [s.name for s in vnet.subnets] if vnet.subnets else [],
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create VNet: {e}")
            raise

    def get_subnet(self, vnet_name: str, subnet_name: str) -> Subnet:
        """Get subnet reference."""
        return self.network_client.subnets.get(
            resource_group_name=self.resource_group,
            virtual_network_name=vnet_name,
            subnet_name=subnet_name,
        )

    def create_network_security_group(
        self,
        nsg_name: str,
        rules: List[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Create Network Security Group with rules.

        Default rules allow SSH (22), HTTP (80), HTTPS (443), and app port (8000).
        """
        if rules is None:
            rules = [
                {
                    "name": "AllowSSH",
                    "priority": 1000,
                    "direction": "Inbound",
                    "access": "Allow",
                    "protocol": "Tcp",
                    "source_port_range": "*",
                    "destination_port_range": "22",
                    "source_address_prefix": "*",
                    "destination_address_prefix": "*",
                },
                {
                    "name": "AllowHTTP",
                    "priority": 1010,
                    "direction": "Inbound",
                    "access": "Allow",
                    "protocol": "Tcp",
                    "source_port_range": "*",
                    "destination_port_range": "80",
                    "source_address_prefix": "*",
                    "destination_address_prefix": "*",
                },
                {
                    "name": "AllowHTTPS",
                    "priority": 1020,
                    "direction": "Inbound",
                    "access": "Allow",
                    "protocol": "Tcp",
                    "source_port_range": "*",
                    "destination_port_range": "443",
                    "source_address_prefix": "*",
                    "destination_address_prefix": "*",
                },
                {
                    "name": "AllowAppPort",
                    "priority": 1030,
                    "direction": "Inbound",
                    "access": "Allow",
                    "protocol": "Tcp",
                    "source_port_range": "*",
                    "destination_port_range": "8000",
                    "source_address_prefix": "*",
                    "destination_address_prefix": "*",
                },
            ]

        security_rules = []
        for rule in rules:
            security_rules.append(SecurityRule(
                name=rule["name"],
                priority=rule["priority"],
                direction=rule["direction"],
                access=rule["access"],
                protocol=rule["protocol"],
                source_port_range=rule.get("source_port_range", "*"),
                destination_port_range=rule["destination_port_range"],
                source_address_prefix=rule.get("source_address_prefix", "*"),
                destination_address_prefix=rule.get("destination_address_prefix", "*"),
            ))

        nsg_params = NetworkSecurityGroup(
            location=self.location,
            security_rules=security_rules,
        )

        try:
            poller = self.network_client.network_security_groups.begin_create_or_update(
                resource_group_name=self.resource_group,
                network_security_group_name=nsg_name,
                parameters=nsg_params,
            )
            nsg = poller.result()
            logger.info(f"Created NSG: {nsg_name}")
            return {
                "id": nsg.id,
                "name": nsg.name,
                "location": nsg.location,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create NSG: {e}")
            raise

    def create_public_ip(
        self,
        pip_name: str,
        sku: str = "Standard",
        allocation_method: str = "Static",
        dns_label: Optional[str] = None,
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create Public IP address."""
        sku_obj = PublicIPAddressSku(name=sku) if sku else None

        pip_params = PublicIPAddress(
            location=self.location,
            sku=sku_obj,
            public_ip_allocation_method=allocation_method,
            dns_settings={"domain_name_label": dns_label} if dns_label else None,
            tags=tags or {},
        )

        try:
            poller = self.network_client.public_ip_addresses.begin_create_or_update(
                resource_group_name=self.resource_group,
                public_ip_address_name=pip_name,
                parameters=pip_params,
            )
            pip = poller.result()

            logger.info(f"Created Public IP: {pip_name}")
            return {
                "id": pip.id,
                "name": pip.name,
                "ip_address": pip.ip_address,
                "fqdn": pip.dns_settings.fqdn if pip.dns_settings else None,
                "allocation_method": pip.public_ip_allocation_method,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create Public IP: {e}")
            raise

    def create_network_interface(
        self,
        nic_name: str,
        subnet_id: str,
        public_ip_id: Optional[str] = None,
        nsg_id: Optional[str] = None,
        private_ip_address: Optional[str] = None,
        enable_accelerated_networking: bool = False,
        tags: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        """Create Network Interface."""

        ip_config = NetworkInterfaceIPConfiguration(
            name="ipconfig1",
            subnet=SubResource(id=subnet_id),
            private_ip_allocation_method="Dynamic",
            private_ip_address=private_ip_address,
            public_ip_address=SubResource(id=public_ip_id) if public_ip_id else None,
            primary=True,
        )

        nic_params = NetworkInterface(
            location=self.location,
            ip_configurations=[ip_config],
            network_security_group=SubResource(id=nsg_id) if nsg_id else None,
            enable_accelerated_networking=enable_accelerated_networking,
            tags=tags or {},
        )

        try:
            poller = self.network_client.network_interfaces.begin_create_or_update(
                resource_group_name=self.resource_group,
                network_interface_name=nic_name,
                parameters=nic_params,
            )
            nic = poller.result()

            logger.info(f"Created NIC: {nic_name}")
            return {
                "id": nic.id,
                "name": nic.name,
                "private_ip": nic.ip_configurations[0].private_ip_address if nic.ip_configurations else None,
                "public_ip": nic.ip_configurations[0].public_ip_address.ip_address if nic.ip_configurations and nic.ip_configurations[0].public_ip_address else None,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create NIC: {e}")
            raise

    def create_complete_network(
        self,
        vnet_name: str,
        subnet_name: str,
        public_ip_name: str,
        nsg_name: str,
        nic_name: str,
        vnet_config: Optional[Dict] = None,
        subnet_config: Optional[Dict] = None,
        public_ip_config: Optional[Dict] = None,
        nsg_rules: Optional[List[Dict]] = None,
    ) -> Dict[str, Any]:
        """
        Create complete network stack: VNet, Subnet, Public IP, NSG, NIC.
        """
        # Create VNet
        vnet = self.create_virtual_network(vnet_name, **(vnet_config or {}))

        # Create Subnet (handled by VNet creation)
        subnet = self.get_subnet(vnet_name, subnet_name)
        subnet_id = subnet.id

        # Create Public IP
        public_ip = self.create_public_ip(public_ip_name, **(public_ip_config or {}))

        # Create NSG
        nsg = self.create_network_security_group(nsg_name, nsg_rules)

        # Create NIC
        nic = self.create_network_interface(
            nic_name=nic_name,
            subnet_id=subnet_id,
            public_ip_id=public_ip["id"],
            nsg_id=nsg["id"],
        )

        return {
            "vnet": vnet,
            "subnet": {"id": subnet_id, "name": subnet_name},
            "public_ip": public_ip,
            "nsg": nsg,
            "nic": nic,
        }

    # ==================== VM Management ====================

    def create_vm(
        self,
        vm_config: VMConfig,
        network_interface_ids: List[str] = None,
        custom_data: Optional[str] = None,
        extensions: List[Dict] = None,
        wait: bool = True,
    ) -> Dict[str, Any]:
        """
        Create a Virtual Machine.

        Args:
            vm_config: VMConfig object with VM specifications
            network_interface_ids: List of NIC IDs to attach
            custom_data: Base64-encoded cloud-init script
            extensions: List of VM extensions to install
            wait: Wait for creation to complete

        Returns:
            VM info dict
        """
        # Prepare network profile
        network_profile = NetworkProfile(
            network_interfaces=[
                SubResource(id=nic_id) for nic_id in (network_interface_ids or vm_config.network_interface_ids)
            ],
        )

        # Prepare OS profile
        os_profile = OSProfile(
            computer_name=vm_config.name,
            admin_username=vm_config.admin_username,
            admin_password=vm_config.admin_password,
            linux_configuration=LinuxConfiguration(
                disable_password_authentication=True,
                ssh=SSHConfiguration(
                    public_keys=[
                        SSHPublicKey(
                            path=f"/home/{vm_config.admin_username}/.ssh/authorized_keys",
                            key_data=self._read_ssh_key(vm_config.ssh_key_path),
                        )
                    ]
                ) if vm_config.ssh_key_path else None,
            ),
            custom_data=custom_data,
        )

        # Prepare storage profile
        storage_profile = StorageProfile(
            image_reference=ImageReference(
                publisher=vm_config.image_publisher,
                offer=vm_config.image_offer,
                sku=vm_config.image_sku,
                version=vm_config.image_version,
            ),
            os_disk=OSDisk(
                name=f"{vm_config.name}-osdisk",
                create_option=DiskCreateOptionTypes.FROM_IMAGE,
                disk_size_gb=vm_config.os_disk_size_gb,
                managed_disk={"storage_account_type": vm_config.os_disk_type},
                os_type="Linux",
            ),
        )

        # Add data disks
        if vm_config.data_disks:
            storage_profile.data_disks = [
                {
                    "lun": i,
                    "create_option": DiskCreateOptionTypes.EMPTY,
                    "disk_size_gb": disk["size_gb"],
                    "managed_disk": {"storage_account_type": disk.get("type", "Premium_LRS")},
                }
                for i, disk in enumerate(vm_config.data_disks)
            ]

        # Build VM parameters
        vm_params = VirtualMachine(
            location=vm_config.location or self.location,
            os_profile=os_profile,
            storage_profile=storage_profile,
            network_profile=network_profile,
            hardware_profile=HardwareProfile(vm_size=vm_config.vm_size),
            availability_set=SubResource(id=vm_config.availability_set_id) if vm_config.availability_set_id else None,
            zones=[vm_config.availability_zone] if vm_config.availability_zone else None,
            tags=vm_config.tags,
        )

        try:
            poller = self.compute_client.virtual_machines.begin_create_or_update(
                resource_group_name=vm_config.resource_group or self.resource_group,
                vm_name=vm_config.name,
                parameters=vm_params,
            )

            if wait:
                vm = poller.result()
            else:
                vm = poller

            logger.info(f"Created VM: {vm_config.name}")

            # Install extensions if provided
            if extensions:
                self._install_extensions(vm_config.name, vm_config.resource_group or self.resource_group, extensions)

            return {
                "id": vm.id,
                "name": vm.name,
                "location": vm.location,
                "vm_size": vm.hardware_profile.vm_size,
                "provisioning_state": vm.provisioning_state,
                "private_ip": self._get_vm_private_ip(vm),
                "public_ip": self._get_vm_public_ip(vm),
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create VM: {e}")
            raise

    def _read_ssh_key(self, ssh_key_path: Optional[str]) -> str:
        """Read SSH public key from file."""
        if not ssh_key_path:
            return ""
        path = Path(ssh_key_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"SSH key not found: {ssh_key_path}")
        return path.read_text().strip()

    def _get_vm_private_ip(self, vm: VirtualMachine) -> Optional[str]:
        """Get VM private IP."""
        if vm.network_profile and vm.network_profile.network_interfaces:
            for nic_ref in vm.network_profile.network_interfaces:
                nic = self.network_client.network_interfaces.get(
                    resource_group_name=self.resource_group,
                    network_interface_name=nic_ref.id.split("/")[-1],
                )
                if nic.ip_configurations:
                    return nic.ip_configurations[0].private_ip_address
        return None

    def _get_vm_public_ip(self, vm: VirtualMachine) -> Optional[str]:
        """Get VM public IP."""
        if vm.network_profile and vm.network_profile.network_interfaces:
            for nic_ref in vm.network_profile.network_interfaces:
                nic = self.network_client.network_interfaces.get(
                    resource_group_name=self.resource_group,
                    network_interface_name=nic_ref.id.split("/")[-1],
                )
                if nic.ip_configurations:
                    for ip_config in nic.ip_configurations:
                        if ip_config.public_ip_address:
                            pip = self.network_client.public_ip_addresses.get(
                                resource_group_name=self.resource_group,
                                public_ip_address_name=ip_config.public_ip_address.id.split("/")[-1],
                            )
                            return pip.ip_address
        return None

    def _install_extensions(self, vm_name: str, resource_group: str, extensions: List[Dict]):
        """Install VM extensions."""
        for ext in extensions:
            ext_params = VirtualMachineExtension(
                location=self.location,
                publisher=ext.get("publisher"),
                type=ext.get("type"),
                type_handler_version=ext.get("version", "1.0"),
                settings=ext.get("settings", {}),
                protected_settings=ext.get("protected_settings", {}),
                auto_upgrade_minor_version=True,
            )

            try:
                poller = self.compute_client.virtual_machine_extensions.begin_create_or_update(
                    resource_group_name=resource_group,
                    vm_name=vm_name,
                    vm_extension_name=ext.get("name", ext.get("type")),
                    extension_parameters=ext_params,
                )
                poller.result()
                logger.info(f"Installed extension: {ext.get('type')}")
            except HttpResponseError as e:
                logger.warning(f"Failed to install extension {ext.get('type')}: {e}")

    def get_vm(self, vm_name: str, resource_group: Optional[str] = None) -> Dict[str, Any]:
        """Get VM details."""
        try:
            vm = self.compute_client.virtual_machines.get(
                resource_group_name=resource_group or self.resource_group,
                vm_name=vm_name,
            )
            return {
                "id": vm.id,
                "name": vm.name,
                "location": vm.location,
                "vm_size": vm.hardware_profile.vm_size if vm.hardware_profile else None,
                "provisioning_state": vm.provisioning_state,
                "power_state": self._get_power_state(vm),
            }
        except ResourceNotFoundError:
            return None
        except HttpResponseError as e:
            logger.error(f"Failed to get VM: {e}")
            raise

    def _get_power_state(self, vm: VirtualMachine) -> str:
        """Get VM power state."""
        try:
            instance_view = self.compute_client.virtual_machines.instance_view(
                resource_group_name=self.resource_group,
                vm_name=vm.name,
            )
            for status in instance_view.statuses:
                if status.code.startswith("PowerState/"):
                    return status.code.split("/")[-1]
        except Exception:
            pass
        return "Unknown"

    def start_vm(self, vm_name: str, resource_group: Optional[str] = None) -> bool:
        """Start a VM."""
        try:
            poller = self.compute_client.virtual_machines.begin_start(
                resource_group_name=resource_group or self.resource_group,
                vm_name=vm_name,
            )
            poller.result()
            logger.info(f"Started VM: {vm_name}")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to start VM: {e}")
            return False

    def stop_vm(self, vm_name: str, resource_group: Optional[str] = None) -> bool:
        """Stop (deallocate) a VM."""
        try:
            poller = self.compute_client.virtual_machines.begin_deallocate(
                resource_group_name=resource_group or self.resource_group,
                vm_name=vm_name,
            )
            poller.result()
            logger.info(f"Stopped VM: {vm_name}")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to stop VM: {e}")
            return False

    def restart_vm(self, vm_name: str, resource_group: Optional[str] = None) -> bool:
        """Restart a VM."""
        try:
            poller = self.compute_client.virtual_machines.begin_restart(
                resource_group_name=resource_group or self.resource_group,
                vm_name=vm_name,
            )
            poller.result()
            logger.info(f"Restarted VM: {vm_name}")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to restart VM: {e}")
            return False

    def delete_vm(self, vm_name: str, resource_group: Optional[str] = None) -> bool:
        """Delete a VM."""
        try:
            poller = self.compute_client.virtual_machines.begin_delete(
                resource_group_name=resource_group or self.resource_group,
                vm_name=vm_name,
            )
            poller.result()
            logger.info(f"Deleted VM: {vm_name}")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to delete VM: {e}")
            return False

    def run_command(
        self,
        vm_name: str,
        command: str,
        resource_group: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run command on VM using Run Command.

        Args:
            vm_name: VM name
            command: Command to run
            resource_group: Resource group

        Returns:
            Command output
        """
        try:
            run_command = RunCommandInputParameter(
                command_id="RunShellScript",
                script=[command],
            )

            result = self.compute_client.virtual_machines.run_command(
                resource_group_name=self.resource_group or resource_group,
                vm_name=vm_name,
                parameters=run_command,
            )

            output = ""
            for val in result.value:
                output += val.message + "\n"

            return {
                "output": output.strip(),
            }
        except HttpResponseError as e:
            logger.error(f"Failed to run command: {e}")
            raise

    def run_ssh_command(
        self,
        vm_name: str,
        command: str,
        username: str,
        ssh_key_path: str,
        resource_group: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run command via SSH (requires public IP and SSH access).
        """
        vm_info = self.get_vm(vm_name, resource_group)
        public_ip = vm_info.get("public_ip")

        if not public_ip:
            return {"error": "VM has no public IP"}

        try:
            key = paramiko.RSAKey.from_private_key_file(Path(ssh_key_path).expanduser())
            ssh = paramiko.SSHClient()
            ssh.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            ssh.connect(public_ip, username=username, pkey=key, timeout=30)

            stdin, stdout, stderr = ssh.exec_command(command)
            output = stdout.read().decode()
            error = stderr.read().decode()
            ssh.close()

            return {
                "stdout": output,
                "stderr": error,
                "exit_code": stdout.channel.recv_exit_status(),
            }
        except Exception as e:
            logger.error(f"SSH command failed: {e}")
            return {"error": str(e)}

    # ==================== VM Scale Sets ====================

    def create_vmss(
        self,
        config: VMScaleSetConfig,
        network_config: NetworkConfig,
        vm_config: VMConfig,
        custom_data: Optional[str] = None,
        extensions: List[Dict] = None,
    ) -> Dict[str, Any]:
        """
        Create a Virtual Machine Scale Set (VMSS).

        Args:
            config: VMScaleSetConfig
            network_config: NetworkConfig for VNet, Subnet, etc.
            vm_config: VMConfig for instance configuration
            custom_data: cloud-init script (base64 encoded)
            extensions: List of extensions to install

        Returns:
            VMSS info dict
        """
        # Create network resources first
        network_resources = self.create_complete_network(
            vnet_name=network_config.vnet_name,
            subnet_name=network_config.subnet_name,
            public_ip_name=network_config.public_ip_name or f"{config.name}-pip",
            nsg_name=network_config.nsg_name or f"{config.name}-nsg",
            nic_name=f"{config.name}-nic",
            vnet_config={"address_space": network_config.vnet_address_space},
            subnet_config={"address_prefix": network_config.subnet_address_prefix},
            public_ip_config={"dns_label": network_config.public_ip_name} if network_config.public_ip_name else None,
            nsg_rules=network_config.nsg_rules,
        )

        subnet_id = network_resources["subnet"]["id"]

        # Prepare VMSS parameters
        os_profile = VirtualMachineScaleSetOSProfile(
            computer_name_prefix=config.name[:10],
            admin_username=vm_config.admin_username,
            admin_password=vm_config.admin_password,
            linux_configuration=LinuxConfiguration(
                disable_password_authentication=True,
                ssh=SSHConfiguration(
                    public_keys=[
                        SSHPublicKey(
                            path=f"/home/{vm_config.admin_username}/.ssh/authorized_keys",
                            key_data=self._read_ssh_key(vm_config.ssh_key_path),
                        )
                    ]
                ) if vm_config.ssh_key_path else None,
            ),
            custom_data=custom_data,
        )

        storage_profile = VirtualMachineScaleSetStorageProfile(
            image_reference=ImageReference(
                publisher=vm_config.image_publisher,
                offer=vm_config.image_offer,
                sku=vm_config.image_sku,
                version=vm_config.image_version,
            ),
            os_disk=OSDisk(
                create_option=DiskCreateOptionTypes.FROM_IMAGE,
                disk_size_gb=vm_config.os_disk_size_gb,
                managed_disk={"storage_account_type": vm_config.os_disk_type},
                os_type="Linux",
            ),
        )

        network_profile = VirtualMachineScaleSetNetworkProfile(
            network_interface_configurations=[
                {
                    "name": f"{config.name}-nic",
                    "primary": True,
                    "ip_configurations": [
                        {
                            "name": "ipconfig1",
                            "subnet": {"id": self.get_subnet(vm_config.vnet_name, vm_config.subnet_name).id},
                            "private_ip_allocation_method": "Dynamic",
                            "public_ip_address_configuration": {
                                "name": f"{config.name}-pip",
                                "idle_timeout_in_minutes": 15,
                            } if network_config.public_ip_name else None,
                        }
                    ],
                    "enable_accelerated_networking": True,
                    "network_security_group": {"id": network_resources["nsg"]["id"]},
                }
            ],
        )

        vmss_params = VirtualMachineScaleSet(
            location=config.location,
            sku=VirtualMachineScaleSetSku(
                name=config.vm_size,
                tier="Standard",
                capacity=config.instance_count,
            ),
            upgrade_policy=VirtualMachineScaleSetUpgradePolicy(
                mode=config.upgrade_policy_mode,
                rolling_upgrade_policy=RollingUpgradePolicy(
                    max_batch_instance_percent=20,
                    max_unhealthy_instance_percent=20,
                    max_unhealthy_upgraded_instance_percent=20,
                ) if config.upgrade_policy_mode == "Rolling" else None,
            ),
            virtual_machine_profile={
                "os_profile": os_profile,
                "storage_profile": storage_profile,
                "network_profile": network_profile,
                "extension_profile": {
                    "extensions": [
                        {
                            "name": ext.get("name", ext.get("type")),
                            "publisher": ext.get("publisher"),
                            "type": ext.get("type"),
                            "type_handler_version": ext.get("version", "1.0"),
                            "settings": ext.get("settings", {}),
                            "protected_settings": ext.get("protected_settings", {}),
                        }
                        for ext in (extensions or [])
                    ]
                },
            },
            overprovision=config.overprovision,
            single_placement_group=config.single_placement_group,
            platform_fault_domain_count=config.platform_fault_domain_count,
            platform_update_domain_count=config.platform_update_domain_count,
        )

        try:
            poller = self.compute_client.virtual_machine_scale_sets.begin_create_or_update(
                resource_group_name=config.resource_group,
                vm_scale_set_name=config.name,
                parameters=vmss_params,
            )

            vmss = poller.result()

            logger.info(f"Created VMSS: {config.name}")

            return {
                "id": vmss.id,
                "name": vmss.name,
                "location": vmss.location,
                "sku": vmss.sku.name if vmss.sku else None,
                "capacity": vmss.sku.capacity if vmss.sku else None,
                "provisioning_state": vmss.provisioning_state,
            }
        except HttpResponseError as e:
            logger.error(f"Failed to create VMSS: {e}")
            raise

    def get_vmss(self, vmss_name: str, resource_group: Optional[str] = None) -> Optional[Dict[str, Any]]:
        """Get VMSS details."""
        try:
            vmss = self.compute_client.virtual_machine_scale_sets.get(
                resource_group_name=resource_group or self.resource_group,
                vm_scale_set_name=vmss_name,
            )
            return {
                "id": vmss.id,
                "name": vmss.name,
                "location": vmss.location,
                "capacity": vmss.sku.capacity if vmss.sku else None,
                "vm_size": vmss.sku.name if vmss.sku else None,
                "provisioning_state": vmss.provisioning_state,
            }
        except ResourceNotFoundError:
            return None

    def scale_vmss(self, vmss_name: str, capacity: int, resource_group: Optional[str] = None) -> bool:
        """Scale VMSS to desired capacity."""
        try:
            self.compute_client.virtual_machine_scale_sets.begin_update(
                resource_group_name=resource_group or self.resource_group,
                vm_scale_set_name=vmss_name,
                parameters={"sku": {"capacity": capacity}},
            ).result()
            logger.info(f"Scaled VMSS {vmss_name} to {capacity} instances")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to scale VMSS: {e}")
            return False

    def get_vmss_instances(self, vmss_name: str, resource_group: Optional[str] = None) -> List[Dict[str, Any]]:
        """Get list of VMSS instances."""
        try:
            instances = self.compute_client.virtual_machine_scale_set_vms.list(
                resource_group_name=resource_group or self.resource_group,
                vm_scale_set_name=vmss_name,
            )
            return [
                {
                    "instance_id": inst.instance_id,
                    "name": inst.name,
                    "location": inst.location,
                    "vm_size": inst.hardware_profile.vm_size if inst.hardware_profile else None,
                    "provisioning_state": inst.provisioning_state,
                    "power_state": self._get_vmss_instance_power_state(inst),
                }
                for inst in instances
            ]
        except HttpResponseError as e:
            logger.error(f"Failed to list VMSS instances: {e}")
            return []

    def _get_vmss_instance_power_state(self, instance) -> str:
        """Get VMSS instance power state."""
        try:
            instance_view = self.compute_client.virtual_machine_scale_set_vms.instance_view(
                resource_group_name=self.resource_group,
                vm_scale_set_name=instance.name.split("_")[-2] if "_" in instance.name else "unknown",
                instance_id=instance.instance_id,
            )
            for status in instance_view.statuses:
                if status.code.startswith("PowerState/"):
                    return status.code.split("/")[-1]
        except Exception:
            pass
        return "Unknown"

    def delete_vmss(self, vmss_name: str, resource_group: Optional[str] = None) -> bool:
        """Delete a VMSS."""
        try:
            poller = self.compute_client.virtual_machine_scale_sets.begin_delete(
                resource_group_name=resource_group or self.resource_group,
                vm_scale_set_name=vmss_name,
            )
            poller.result()
            logger.info(f"Deleted VMSS: {vmss_name}")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to delete VMSS: {e}")
            return False

    # ==================== Extensions ====================

    def install_extension(
        self,
        vm_name: str,
        extension_name: str,
        publisher: str,
        type: str,
        version: str = "1.0",
        settings: Dict = None,
        protected_settings: Dict = None,
        resource_group: Optional[str] = None,
    ) -> bool:
        """Install VM extension."""
        ext_params = VirtualMachineExtension(
            location=self.location,
            publisher=publisher,
            type=type,
            type_handler_version=version,
            settings=settings or {},
            protected_settings=protected_settings or {},
            auto_upgrade_minor_version=True,
        )

        try:
            poller = self.compute_client.virtual_machine_extensions.begin_create_or_update(
                resource_group_name=resource_group or self.resource_group,
                vm_name=vm_name,
                vm_extension_name=extension_name,
                extension_parameters=ext_params,
            )
            poller.result()
            logger.info(f"Installed extension: {extension_name} on {vm_name}")
            return True
        except HttpResponseError as e:
            logger.error(f"Failed to install extension: {e}")
            return False

    def install_docker_extension(self, vm_name: str, resource_group: Optional[str] = None) -> bool:
        """Install Docker extension on VM."""
        return self.install_extension(
            vm_name=vm_name,
            extension_name="DockerExtension",
            publisher="Microsoft.Azure.Extensions",
            type="DockerExtension",
            version="1.1",
            resource_group=resource_group,
        )

    def install_custom_script_extension(
        self,
        vm_name: str,
        script_url: str,
        command: str,
        resource_group: Optional[str] = None,
    ) -> bool:
        """Install Custom Script Extension."""
        return self.install_extension(
            vm_name=vm_name,
            extension_name="CustomScript",
            publisher="Microsoft.Azure.Extensions",
            type="CustomScript",
            version="2.1",
            settings={
                "fileUris": [script_url],
                "commandToExecute": command,
            },
            resource_group=resource_group,
        )

    def install_monitoring_extension(
        self,
        vm_name: str,
        workspace_id: str,
        workspace_key: str,
        resource_group: Optional[str] = None,
    ) -> bool:
        """Install Monitoring extension."""
        return self.install_extension(
            vm_name=vm_name,
            extension_name="OmsAgentForLinux",
            publisher="Microsoft.EnterpriseCloud.Monitoring",
            type="OmsAgentForLinux",
            version="1.13",
            settings={"workspaceId": workspace_id},
            protected_settings={"workspaceKey": workspace_key},
            resource_group=resource_group,
        )


# ==================== Factory ====================

def get_vm_manager(
    subscription_id: Optional[str] = None,
    resource_group: Optional[str] = None,
    location: str = "eastus",
) -> VMManager:
    """Factory function to create VMManager instance."""
    return VMManager(
        subscription_id=subscription_id,
        resource_group=resource_group,
        location=location,
    )