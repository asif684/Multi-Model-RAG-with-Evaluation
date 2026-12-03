# Terraform Configuration for Azure Infrastructure
# =================================================
# This provides an alternative to Bicep using Terraform

terraform {
  required_version = ">= 1.0"
  required_providers {
    azurerm = {
      source  = "hashicorp/azurerm"
      version = "~> 3.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.0"
    }
  }

  backend "azurerm" {
    resource_group_name  = "terraform-state-rg"
    storage_account_name = "terraformstate${random_integer.suffix.result}"
    container_name       = "tfstate"
    key                  = "rag-infra.tfstate"
  }
}

provider "azurerm" {
  features {}
  subscription_id = var.subscription_id
}

# Random suffix for unique names
resource "random_integer" "suffix" {
  min = 10000
  max = 99999
}

# ==================== Resource Group ====================
resource "azurerm_resource_group" "main" {
  name     = var.resource_group_name
  location = var.location
  tags = var.tags
}

# ==================== Key Vault ====================
resource "azurerm_key_vault" "main" {
  name                        = "kv-${var.resource_group_name}-${random_integer.suffix.result}"
  location                    = var.location
  resource_group_name         = azurerm_resource_group.main.name
  tenant_id                   = data.azurerm_client_config.current.tenant_id
  sku_name                    = "standard"
  purge_protection_enabled    = true
  soft_delete_retention_days  = 90

  access_policy {
    tenant_id = data.azurerm_client_config.current.tenant_id
    object_id = data.azurerm_client_config.current.object_id

    key_permissions = [
      "Get", "List", "Create", "Delete", "Recover", "Backup", "Restore"
    ]
    secret_permissions = [
      "Get", "List", "Set", "Delete", "Recover", "Backup", "Restore"
    ]
    certificate_permissions = [
      "Get", "List", "Create", "Delete", "Recover", "Backup", "Restore"
    ]
  }
}

# ==================== Azure Container Registry ====================
resource "azurerm_container_registry" "main" {
  name                     = "acr${random_integer.suffix.result}"
  location                 = var.location
  resource_group_name      = azurerm_resource_group.main.name
  sku                      = "Premium"
  admin_enabled            = true
  georeplication_locations = []
  admin_enabled            = true
  public_network_access_enabled = true
  zone_redundancy_enabled  = false

  # Encryption with customer-managed key
  # encryption {
  #   key_vault_key_id = azurerm_key_vault_key.encryption_key.id
  # }

  retention_policy {
    days = 30
    enabled = true
  }

  trust_policy {
    type   = "Notary"
    status = "enabled"
  }

  network_rule_set {
    default_action = "Allow"
    ip_rules       = []
    virtual_network_subnet_ids = []
  }

  # Trust policy for content trust
  trust_policy {
    type   = "Notary"
    status = "enabled"
  }
}

# ==================== Key Vault Key for ACR Encryption ====================
resource "azurerm_key_vault_key" "encryption_key" {
  name         = "acr-encryption-key"
  key_vault_id = azurerm_key_vault.main.id
  key_type     = "RSA"
  key_size     = 2048
  key_opts     = ["encrypt", "decrypt", "sign", "verify", "wrapKey", "unwrapKey"]
  expiration_date = timeadd(timestamp(), "8760h") # 1 year
}

# ==================== Virtual Network ====================
resource "azurerm_virtual_network" "main" {
  name                = "rag-vnet"
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name
  address_space       = ["10.0.0.0/16"]
  dns_servers         = ["168.63.129.16"]

  dns_servers = ["168.63.129.16"]
}

resource "azurerm_subnet" "main" {
  name                 = "rag-subnet"
  resource_group_name  = azurerm_resource_group.main.name
  virtual_network_name = azurerm_virtual_network.main.name
  address_prefixes     = ["10.0.1.0/24"]

  network_security_group_id = azurerm_network_security_group.main.id
  private_endpoint_network_policies     = "Enabled"
  private_link_service_network_policies = "Enabled"
}

# ==================== Network Security Group ====================
resource "azurerm_network_security_group" "main" {
  name                = "rag-nsg"
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name

  security_rule {
    name                       = "AllowSSH"
    priority                   = 1000
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "22"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }

  security_rule {
    name                       = "AllowHTTP"
    priority                   = 1010
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "80"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }

  security_rule {
    name                       = "AllowHTTPS"
    priority                   = 1020
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "443"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }

  security_rule {
    name                       = "AllowAppPort"
    priority                   = 1030
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "8000"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }

  security_rule {
    name                       = "AllowHealthCheck"
    priority                   = 1040
    direction                  = "Inbound"
    access                     = "Allow"
    protocol                   = "Tcp"
    source_port_range          = "*"
    destination_port_range     = "8080"
    source_address_prefix      = "*"
    destination_address_prefix = "*"
  }

  security_rule {
    name                       = "DenyAllInbound"
    priority                   = 4096
    direction                  = "Inbound"
    access                     = "Deny"
    protocol                   = "*"
    source_address_prefix      = "*"
    source_port_range          = "*"
    destination_address_prefix = "*"
    destination_port_range     = "*"
  }
}

# ==================== Public IP ====================
resource "azurerm_public_ip" "main" {
  name                = "rag-pip"
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name
  allocation_method   = "Static"
  sku                 = "Standard"
  domain_name_label   = "rag-app-${random_integer.suffix.result}"
}

# ==================== Load Balancer ====================
resource "azurerm_lb" "main" {
  name                = "rag-lb"
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name
  sku                 = "Standard"

  frontend_ip_configuration {
    name                 = "frontendIP"
    public_ip_address_id = azurerm_public_ip.main.id
  }

  backend_address_pool {
    name = "backendPool"
  }

  probe {
    name                = "healthProbe"
    protocol            = "Http"
    port                = 8080
    interval_in_seconds = 15
    number_of_probes    = 2
    request_path        = "/health"
  }

  load_balancing_rule {
    name                           = "httpRule"
    frontend_ip_configuration_name = "frontendIP"
    backend_address_pool_id        = azurerm_lb_backend_address_pool.main.id
    protocol                       = "Tcp"
    frontend_port                  = 80
    backend_port                   = 8000
    probe_id                       = azurerm_lb_probe.health.id
    idle_timeout_in_minutes        = 15
    enable_floating_ip             = false
    load_distribution              = "Default"
  }

  probe {
    name                = "healthProbe"
    protocol            = "Http"
    port                = 8080
    interval_in_seconds = 15
    number_of_probes    = 2
    request_path        = "/health"
  }

  backend_address_pool {
    name = "backendPool"
  }
}

resource "azurerm_lb_backend_address_pool" "main" {
  loadbalancer_id = azurerm_lb.main.id
  name            = "backendPool"
}

resource "azurerm_lb_probe" "health" {
  resource_group_name = azurerm_resource_group.main.name
  loadbalancer_id     = azurerm_lb.main.id
  name                = "healthProbe"
  protocol            = "Http"
  port                = 8080
  interval_in_seconds = 15
  number_of_probes    = 2
  request_path        = "/health"
}

# ==================== VM Scale Set ====================
resource "azurerm_linux_virtual_machine_scale_set" "main" {
  name                = "rag-vmss"
  location            = var.location
  resource_group_name = azurerm_resource_group.main.name
  sku                 = var.vm_size
  instances           = var.instance_count
  upgrade_policy_mode = "Automatic"
  overprovision       = true
  single_placement_group = true
  platform_fault_domain_count = 5
  platform_update_domain_count = 5

  upgrade_policy {
    mode = "Automatic"
  }

  os_profile {
    computer_name_prefix = "rag"
    admin_username       = "azureuser"
    linux_configuration {
      disable_password_authentication = true
      ssh_keys {
        path     = "/home/azureuser/.ssh/authorized_keys"
        key_data = var.ssh_public_key
      }
    }
    custom_data = base64encode(var.cloud_init_script)
  }

  storage_profile_os_disk {
    create_option        = "FromImage"
    disk_size_gb         = 128
    managed_disk_type    = "Premium_LRS"
    os_type              = "Linux"
  }

  storage_profile_image_reference {
    publisher = "Canonical"
    offer     = "0001-com-ubuntu-server-jammy"
    sku       = "22_04-lts-gen2"
    version   = "latest"
  }

  network_profile {
    network_interface_configuration {
      name                            = "nic"
      primary                         = true
      ip_configuration_name           = "ipconfig1"
      subnet_id                       = azurerm_subnet.main.id
      primary                         = true
      private_ip_address_version      = "IPv4"
      private_ip_address_allocation   = "Dynamic"
      public_ip_address_configuration {
        name    = "pipconfig"
        idle_timeout_in_minutes = 15
      }
    }
    enable_accelerated_networking = true
    network_security_group_id = azurerm_network_security_group.main.id
    primary = true
  }

  storage_profile_image_reference {
    publisher = "Canonical"
    offer     = "0001-com-ubuntu-server-jammy"
    sku       = "22_04-lts-gen2"
    version   = "latest"
  }

  storage_profile_os_disk {
    create_option        = "FromImage"
    disk_size_gb         = 128
    managed_disk_type    = "Premium_LRS"
    os_type              = "Linux"
  }

  storage_profile_data_disk {
    lun          = 0
    create_option = "Empty"
    disk_size_gb = 100
    managed_disk_type = "Premium_LRS"
  }

  extension {
    name                       = "CustomScript"
    publisher                  = "Microsoft.Azure.Extensions"
    type                       = "CustomScript"
    type_handler_version       = "2.1"
    auto_upgrade_minor_version = true
    settings = <<SETTINGS
{
  "fileUris": ["https://raw.githubusercontent.com/asif684/Multi-Model-RAG-with-Evaluation/main/scripts/vmss-setup.sh"],
  "commandToExecute": "bash vmss-setup.sh"
}
SETTINGS
    auto_upgrade_minor_version = true
  }

  extension {
    name                       = "DockerExtension"
    publisher                  = "Microsoft.Azure.Extensions"
    type                       = "DockerExtension"
    type_handler_version       = "1.1"
    auto_upgrade_minor_version = true
  }
}

# ==================== Variables ====================
variable "subscription_id" {
  description = "Azure subscription ID"
  type        = string
}

variable "resource_group_name" {
  description = "Resource group name"
  type        = string
  default     = "rag-rg"
}

variable "location" {
  description = "Azure region"
  type        = string
  default     = "eastus"
}

variable "vm_size" {
  description = "VM size for VMSS instances"
  type        = string
  default     = "Standard_D4s_v3"
}

variable "instance_count" {
  description = "Number of VMSS instances"
  type        = number
  default     = 3
}

variable "ssh_public_key" {
  description = "SSH public key for VM access"
  type        = string
}

variable "cloud_init_script" {
  description = "Cloud-init script for VMSS initialization"
  type        = string
  default     = <<-EOT
#cloud-config
package_update: true
package_upgrade: true
packages:
  - docker.io
  - docker-compose
  - nginx
  - certbot
  - python3-pip
  - python3-venv
  - git
  - curl
  - jq
  - htop
  - vim

runcmd:
  - systemctl enable docker
  - systemctl start docker
  - usermod -aG docker azureuser
  - mkdir -p /opt/rag-app
  - cd /opt/rag-app
  - git clone https://github.com/asif684/Multi-Model-RAG-with-Evaluation.git .
  - chown -R azureuser:azureuser /opt/rag-app
  - systemctl enable nginx
  - systemctl start nginx
EOT

variable "tags" {
  description = "Tags to apply to all resources"
  type        = map(string)
  default     = {
    project     = "multi-model-rag"
    environment = "production"
    managed_by  = "terraform"
  }
}

# ==================== Outputs ====================
output "acr_login_server" {
  value = azurerm_container_registry.main.login_server
}

output "vmss_name" {
  value = azurerm_linux_virtual_machine_scale_set.main.name
}

output "vnet_id" {
  value = azurerm_virtual_network.main.id
}

output "subnet_id" {
  value = azurerm_subnet.main.id
}

output "nsg_id" {
  value = azurerm_network_security_group.main.id
}

output "public_ip_id" {
  value = azurerm_public_ip.main.id
}

output "lb_id" {
  value = azurerm_lb.main.id
}

output "vmss_id" {
  value = azurerm_linux_virtual_machine_scale_set.main.id
}