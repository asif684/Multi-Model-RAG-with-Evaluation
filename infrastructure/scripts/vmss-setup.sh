#!/bin/bash
set -euo pipefail

# VMSS Setup Script for RAG Application
# This script runs on each VMSS instance during initialization

set -euo pipefail

# Configuration
APP_DIR="/opt/rag-app"
REPO_URL="https://github.com/asif684/Multi-Model-RAG-with-Evaluation.git"
APP_USER="azureuser"
APP_GROUP="azureuser"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check if running as root
if [[ $EUID -ne 0 ]]; then
   log_error "This script must be run as root"
   exit 1
fi

log_info "Starting VMSS setup for RAG application..."

# Update system packages
log_info "Updating system packages..."
apt-get update -y
apt-get upgrade -y

# Install required packages
log_info "Installing required packages..."
apt-get install -y \
    docker.io \
    docker-compose \
    nginx \
    certbot \
    python3-pip \
    python3-venv \
    git \
    curl \
    jq \
    htop \
    vim

# Start and enable Docker
log_info "Starting Docker service..."
systemctl enable docker
systemctl start docker

# Add azureuser to docker group
usermod -aG docker azureuser

# Install Docker Compose if not present
if ! command -v docker-compose &> /dev/null; then
    log_info "Installing Docker Compose..."
    curl -L "https://github.com/docker/compose/releases/latest/download/docker-compose-$(uname -s)-$(uname -m)" -o /usr/local/bin/docker-compose
    chmod +x /usr/local/bin/docker-compose
fi

# Create application directory
log_info "Creating application directory..."
mkdir -p /opt/rag-app
chown -R azureuser:azureuser /opt/rag-app

# Clone repository
log_info "Cloning repository..."
cd /opt/rag-app
if [ ! -d ".git" ]; then
    sudo -u azureuser git clone https://github.com/asif684/Multi-Model-RAG-with-Evaluation.git .
else
    sudo -u azureuser git pull
fi

# Create virtual environment
log_info "Creating Python virtual environment..."
sudo -u azureuser python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# Create .env file from template
if [ ! -f .env ]; then
    log_info "Creating .env file from template..."
    cat > .env << 'EOF'
# Groq API Key (REQUIRED) - Get free key at https://console.groq.com/keys
GROQ_API_KEY=your_groq_api_key_here

# Hugging Face Token (OPTIONAL) - For gated models
HF_TOKEN=your_huggingface_token_here

# Qdrant Configuration
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Langfuse (Optional) - For observability
LANGFUSE_PUBLIC_KEY=
LANGFUSE_SECRET_KEY=
LANGFUSE_HOST=https://cloud.langfuse.com
EOF
    chown azureuser:azureuser .env
    log_warn "Please edit .env file with your actual API keys!"
fi

# Install Python dependencies
log_info "Installing Python dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Set up Nginx reverse proxy
log_info "Configuring Nginx reverse proxy..."
cat > /etc/nginx/sites-available/rag-app << 'EOF'
server {
    listen 80;
    server_name _;

    # Increase buffer sizes for large requests
    client_max_body_size 50M;
    proxy_buffer_size 128k;
    proxy_buffers 4 256k;
    proxy_busy_buffers_size 256k;

    location / {
        proxy_pass http://localhost:8000;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection 'upgrade';
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;
        proxy_cache_bypass $http_upgrade;
        proxy_read_timeout 300s;
        proxy_send_timeout 300s;
    }

    # Health check endpoint
    location /health {
        proxy_pass http://localhost:8000/health;
        access_log off;
    }

    # WebSocket support for streaming
    location /ws {
        proxy_pass http://localhost:8000/ws;
        proxy_http_version 1.1;
        proxy_set_header Upgrade $http_upgrade;
        proxy_set_header Connection "upgrade";
        proxy_set_header Host $host;
        proxy_read_timeout 86400;
    }
}
EOF

ln -sf /etc/nginx/sites-available/rag-app /etc/nginx/sites-enabled/
rm -f /etc/nginx/sites-enabled/default

# Test Nginx configuration
nginx -t && systemctl reload nginx

# Create systemd service for the RAG application
cat > /etc/systemd/system/rag-app.service << 'EOF'
[Unit]
Description=Multi-Model RAG Application
After=network.target docker.service
Requires=docker.service

[Service]
Type=simple
User=azureuser
WorkingDirectory=/opt/rag-app
Environment=PATH=/opt/rag-app/venv/bin:/usr/local/bin:/usr/bin:/bin
EnvironmentFile=/opt/rag-app/.env
ExecStart=/opt/rag-app/venv/bin/python -m src.cli.main serve
Restart=always
RestartSec=10
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
EOF

# Reload systemd and enable service
systemctl daemon-reload
systemctl enable rag-app.service

# Create health check script
cat > /opt/rag-app/health_check.sh << 'EOF'
#!/bin/bash
# Health check script for load balancer
curl -f http://localhost:8000/health || exit 1
EOF
chmod +x /opt/rag-app/health_check.sh
chown azureuser:azureuser /opt/rag-app/health_check.sh

# Set up log rotation
cat > /etc/logrotate.d/rag-app << 'EOF'
/var/log/rag-app/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
    create 644 azureuser azureuser
}
EOF

# Create management script for easy management
cat > /opt/rag-app/manage.sh << 'EOF'
#!/bin/bash
# Management script for RAG application

set -euo pipefail

APP_DIR="/opt/rag-app"
SERVICE_NAME="rag-app"

case "${1:-}" in
    start)
        echo "Starting RAG application..."
        systemctl start rag-app
        ;;
    stop)
        echo "Stopping RAG application..."
        systemctl stop rag-app
        ;;
    restart)
        echo "Restarting RAG application..."
        systemctl restart rag-app
        ;;
    status)
        systemctl status rag-app
        ;;
    logs)
        journalctl -u rag-app -f
        ;;
    update)
        echo "Updating application..."
        cd /opt/rag-app
        git pull
        source venv/bin/activate
        pip install -r requirements.txt
        systemctl restart rag-app
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status|logs|update}"
        exit 1
        ;;
esac
EOF
chmod +x /opt/rag-app/manage.sh
chown azureuser:azureuser /opt/rag-app/manage.sh

# Set up log rotation
cat > /etc/logrotate.d/rag-app << 'EOF'
/var/log/rag-app/*.log {
    daily
    rotate 7
    compress
    delaycompress
    missingok
    notifempty
    create 644 azureuser azureuser
}
EOF

# Create startup script for first boot
cat > /etc/systemd/system/rag-app-setup.service << 'EOF'
[Unit]
Description=RAG Application First Boot Setup
After=network.target docker.service
Requires=docker.service

[Service]
Type=oneshot
ExecStart=/opt/rag-app/first_boot.sh
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF

# Create first boot script for additional setup
cat > /opt/rag-app/first_boot.sh << 'EOF'
#!/bin/bash
# First boot setup script

set -euo pipefail

# Wait for network
until ping -c 1 8.8.8.8 &>/dev/null; do
    echo "Waiting for network..."
    sleep 5
done

# Pull latest Docker images
cd /opt/rag-app
docker-compose pull || true

# Start application
systemctl start rag-app

echo "First boot setup complete"
EOF
chmod +x /opt/rag-app/first_boot.sh
systemctl enable rag-app-setup.service

# Configure firewall
ufw allow 22/tcp   # SSH
ufw allow 80/tcp   # HTTP
ufw allow 443/tcp  # HTTPS
ufw allow 8000/tcp # App port (internal)
ufw allow 8080/tcp # Health check port
ufw --force enable

# Set up automatic security updates
apt-get install -y unattended-upgrades
dpkg-reconfigure -f noninteractive unattended-upgrades

# Create monitoring script
cat > /opt/rag-app/monitor.sh << 'EOF'
#!/bin/bash
# Monitoring script for health checks

HEALTH_ENDPOINT="http://localhost:8000/health"
LOG_FILE="/var/log/rag-app/monitor.log"

mkdir -p /var/log/rag-app

check_health() {
    if curl -f -s -o /dev/null --max-time 10 "$HEALTH_ENDPOINT"; then
        echo "$(date): Health check PASSED" >> "$LOG_FILE"
        return 0
    else
        echo "$(date): Health check FAILED" >> "$LOG_FILE"
        # Restart service if health check fails
        systemctl restart rag-app
        return 1
    fi
}

check_health
EOF
chmod +x /opt/rag-app/monitor.sh
chown azureuser:azureuser /opt/rag-app/monitor.sh

# Add cron job for monitoring
echo "*/5 * * * * root /opt/rag-app/monitor.sh" > /etc/cron.d/rag-app-monitor

# Final message
log_info "VMSS setup complete!"
log_info "Application will be available at http://<public-ip>:8000"
log_warn "Don't forget to:"
log_warn "1. Edit /opt/rag-app/.env with your API keys"
log_warn "2. Configure SSL certificates with certbot"
log_warn "3. Update DNS records to point to the load balancer"
log_warn "4. Test the application at http://<public-ip>:8000"
EOF
chmod +x /opt/rag-app/vmss-setup.sh
chown azureuser:azureuser /opt/rag-app/vmss-setup.sh