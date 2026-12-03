@description('Azure subscription ID')
param subscriptionId string = subscription().subscriptionId

@description('Resource group name')
param resourceGroupName string = 'rag-rg'

@description('Azure region for resources')
param location string = 'eastus'

@description('ACR registry name (globally unique)')
param acrName string = uniqueString(resourceGroup().id, 'acr')

@description('VM Scale Set name')
param vmssName string = 'rag-vmss'

@description('Virtual Network name')
param vnetName string = 'rag-vnet'

@description('Subnet name')
param subnetName string = 'rag-subnet'

@description('Network Security Group name')
param nsgName string = 'rag-nsg'

@description('Public IP name')
param publicIpName string = 'rag-pip'

@description('Load Balancer name')
param lbName string = 'rag-lb'

@description('VMSS instance count')
param instanceCount int = 3

@description('VM size for VMSS instances')
param vmSize string = 'Standard_D4s_v3'

@description('ACR SKU')
@allowed([
  'Basic'
  'Standard'
  'Premium'
])
param acrSku string = 'Premium'

@description('Enable admin user on ACR')
param acrAdminUserEnabled bool = true

@description('SSH public key for VM access')
param sshPublicKey string

@description('Cloud-init script for VMSS initialization')
param cloudInitScript string = '''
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
'''

resource acr 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' = {
  name: acrName
  location: location
  sku: {
    name: acrSku
  }
  properties: {
    adminUserEnabled: acrAdminUserEnabled
    publicNetworkAccess: 'Enabled'
    networkRuleBypassOptions: 'AzureServices'
    networkRuleSet: {
      defaultAction: 'Allow'
      ipRules: []
      virtualNetworkRules: []
    }
    policies: {
      quarantinePolicy: {
        status: 'enabled'
      }
      trustPolicy: {
        type: 'Notary'
        status: 'enabled'
      }
      retentionPolicy: {
        days: 30
        status: 'enabled'
      }
    }
    encryption: {
      status: 'Enabled'
      keyVaultProperties: {
        keyIdentifier: keyVaultKeyId
      }
    }
  }
  identity: {
    type: 'SystemAssigned'
  }
}

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' existing = {
  name: keyVaultName
  scope: resourceGroup(keyVaultResourceGroup)
}

resource acr 'Microsoft.ContainerRegistry/registries@2023-01-01-preview' = {
  name: acrName
  location: location
  sku: {
    name: acrSku
  }
  properties: {
    adminUserEnabled: acrAdminUserEnabled
    publicNetworkAccess: 'Enabled'
    networkRuleBypassOptions: 'AzureServices'
    networkRuleSet: {
      defaultAction: 'Allow'
      ipRules: []
      virtualNetworkRules: []
    }
    policies: {
      quarantinePolicy: {
        status: 'enabled'
      }
      trustPolicy: {
        type: 'Notary'
        status: 'enabled'
      }
      retentionPolicy: {
        days: 30
        status: 'enabled'
      }
    }
    encryption: {
      status: 'Enabled'
      keyVaultProperties: {
        keyIdentifier: keyVaultKeyId
      }
    }
  }
  identity: {
    type: 'SystemAssigned'
  }
}

resource keyVault 'Microsoft.KeyVault/vaults@2023-07-01' existing = {
  name: keyVaultName
  scope: resourceGroup(keyVaultResourceGroup)
}

resource vnet 'Microsoft.Network/virtualNetworks@2023-09-01' = {
  name: vnetName
  location: location
  properties: {
    addressSpace: {
      addressPrefixes: [
        '10.0.0.0/16'
      ]
    }
    subnets: [
      {
        name: subnetName
        properties: {
          addressPrefix: '10.0.1.0/24'
          networkSecurityGroup: {
            id: nsg.id
          }
          privateEndpointNetworkPolicies: 'Enabled'
          privateLinkServiceNetworkPolicies: 'Enabled'
        }
      }
    ]
  }
}

resource nsg 'Microsoft.Network/networkSecurityGroups@2023-09-01' = {
  name: nsgName
  location: location
  properties: {
    securityRules: [
      {
        name: 'AllowSSH'
        properties: {
          priority: 1000
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '22'
        }
      }
      {
        name: 'AllowHTTP'
        properties: {
          priority: 1010
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '80'
        }
      }
      {
        name: 'AllowHTTPS'
        properties: {
          priority: 1020
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '443'
        }
      }
      {
        name: 'AllowAppPort'
        properties: {
          priority: 1030
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '8000'
        }
      }
      {
        name: 'AllowHealthCheck'
        properties: {
          priority: 1040
          protocol: 'Tcp'
          access: 'Allow'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '8080'
        }
      }
      {
        name: 'DenyAllInbound'
        properties: {
          priority: 4096
          protocol: '*'
          access: 'Deny'
          direction: 'Inbound'
          sourceAddressPrefix: '*'
          sourcePortRange: '*'
          destinationAddressPrefix: '*'
          destinationPortRange: '*'
        }
      }
    ]
  }
}

resource publicIp 'Microsoft.Network/publicIPAddresses@2023-09-01' = {
  name: publicIpName
  location: location
  sku: {
    name: 'Standard'
    tier: 'Regional'
  }
  properties: {
    publicIPAllocationMethod: 'Static'
    dnsSettings: {
      domainNameLabel: '${vmssName}-${uniqueString(resourceGroup().id)}'
    }
    publicIPAddressVersion: 'IPv4'
    idleTimeoutInMinutes: 15
  }
}

resource lb 'Microsoft.Network/loadBalancers@2023-09-01' = {
  name: lbName
  location: location
  sku: {
    name: 'Standard'
  }
  properties: {
    frontendIPConfigurations: [
      {
        name: 'frontendIP'
        properties: {
          publicIPAddress: {
            id: publicIp.id
          }
        }
      }
    ]
    backendAddressPools: [
      {
        name: 'backendPool'
      }
    ]
    loadBalancingRules: [
      {
        name: 'httpRule'
        properties: {
          frontendIPConfiguration: {
            id: '${lb.id}/frontendIPConfigurations/frontendIP'
          }
          backendAddressPool: {
            id: '${lb.id}/backendAddressPools/backendPool'
          }
          protocol: 'Tcp'
          frontendPort: 80
          backendPort: 8000
          idleTimeoutInMinutes: 15
          enableFloatingIP: false
          loadDistribution: 'Default'
          probe: {
            id: '${lb.id}/probes/healthProbe'
          }
        }
      }
      {
        name: 'httpsRule'
        properties: {
          frontendIPConfiguration: {
            id: '${lb.id}/frontendIPConfigurations/frontendIP'
          }
          backendAddressPool: {
            id: '${lb.id}/backendAddressPools/backendPool'
          }
          protocol: 'Tcp'
          frontendPort: 443
          backendPort: 8000
          idleTimeoutInMinutes: 15
          enableFloatingIP: false
          loadDistribution: 'Default'
          probe: {
            id: '${lb.id}/probes/healthProbe'
          }
        }
      }
    ]
    probes: [
      {
        name: 'healthProbe'
        properties: {
          protocol: 'Http'
          port: 8080
          intervalInSeconds: 15
          numberOfProbes: 2
          requestPath: '/health'
        }
      }
    ]
  }
}

resource vmss 'Microsoft.Compute/virtualMachineScaleSets@2023-09-01' = {
  name: vmssName
  location: location
  sku: {
    name: vmSize
    tier: 'Standard'
    capacity: instanceCount
  }
  properties: {
    upgradePolicy: {
      mode: 'Automatic'
    }
    overprovision: true
    singlePlacementGroup: true
    platformFaultDomainCount: 5
    platformUpdateDomainCount: 5
    virtualMachineProfile: {
      osProfile: {
        computerNamePrefix: 'rag'
        adminUsername: 'azureuser'
        linuxConfiguration: {
          disablePasswordAuthentication: true
          ssh: {
            publicKeys: [
              {
                path: '/home/azureuser/.ssh/authorized_keys'
                keyData: sshPublicKey
              }
            ]
          }
        }
        customData: base64(cloudInitScript)
      }
      storageProfile: {
        imageReference: {
          publisher: 'Canonical'
          offer: '0001-com-ubuntu-server-jammy'
          sku: '22_04-lts-gen2'
          version: 'latest'
        }
        osDisk: {
          createOption: 'FromImage'
          diskSizeGB: 128
          managedDisk: {
            storageAccountType: 'Premium_LRS'
          }
          osType: 'Linux'
        }
      }
      networkProfile: {
        networkInterfaceConfigurations: [
          {
            name: 'nic'
            properties: {
              primary: true
              ipConfigurations: [
                {
                  name: 'ipconfig1'
                  properties: {
                    subnet: {
                      id: '${vnet.id}/subnets/${subnetName}'
                    }
                    privateIPAddressVersion: 'IPv4'
                    privateIPAllocationMethod: 'Dynamic'
                    publicIPAddressConfiguration: {
                      name: 'pipconfig'
                      properties: {
                        idleTimeoutInMinutes: 15
                      }
                    }
                  }
                ]
              }
              networkSecurityGroup: {
                id: nsg.id
              }
              enableAcceleratedNetworking: true
              primary: true
            }
          ]
        }
        extensionProfile: {
          extensions: [
            {
              name: 'CustomScript'
              properties: {
                publisher: 'Microsoft.Azure.Extensions'
                type: 'CustomScript'
                typeHandlerVersion: '2.1'
                autoUpgradeMinorVersion: true
                settings: {
                  fileUris: [
                    'https://raw.githubusercontent.com/asif684/Multi-Model-RAG-with-Evaluation/main/scripts/vmss-setup.sh'
                  ]
                  commandToExecute: 'bash vmss-setup.sh'
                }
              }
            }
            {
              name: 'DockerExtension'
              properties: {
                publisher: 'Microsoft.Azure.Extensions'
                type: 'DockerExtension'
                typeHandlerVersion: '1.1'
                autoUpgradeMinorVersion: true
              }
            }
          ]
        }
      }
    }
    sku: {
      name: vmSize
      tier: 'Standard'
      capacity: instanceCount
    }
    upgradePolicy: {
      mode: 'Automatic'
    }
    overprovision: true
    singlePlacementGroup: true
    platformFaultDomainCount: 5
    platformUpdateDomainCount: 5
  }
}

@description('SSH public key for VM access')
param sshPublicKey string

@description('Cloud-init script for VMSS initialization')
param cloudInitScript string = '''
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
'''

output acrLoginServer string = acr.properties.loginServer
output acrName string = acr.name
output vmssName string = vmss.name
output vnetId string = vnet.id
output subnetId string = vnet::subnets[0].id
output nsgId string = nsg.id
output publicIpId string = publicIp.id
output lbId string = lb.id
output vmssId string = vmss.id