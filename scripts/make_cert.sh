#!/usr/bin/env bash
# Creates a self-signed certificate for the HTTPS server, so phones and other devices on the local network can use
# the camera (browsers only allow it on localhost or over HTTPS).
#
#   scripts/make_cert.sh                  # localhost + every IPv4 address of this machine
#   scripts/make_cert.sh 192.168.1.20     # extra names or IP addresses
#
# Writes certs/cert.pem and certs/key.pem (or $GNM_LIVE_CERTS). Browsers show a warning for self-signed
# certificates: accept it once per device.
set -euo pipefail
DIR="${GNM_LIVE_CERTS:-$(cd "$(dirname "$0")/.." && pwd)/certs}"
mkdir -p "$DIR"

san="DNS:localhost,IP:127.0.0.1"
if command -v hostname >/dev/null && hostname -I >/dev/null 2>&1; then
  ips=$(hostname -I)
else
  ips=$(ifconfig 2>/dev/null | awk '/inet / && $2 != "127.0.0.1" {print $2}')
fi
for ip in $ips; do [[ $ip == *.* ]] && san="$san,IP:$ip"; done
for extra in "$@"; do
  if [[ $extra =~ ^[0-9.]+$ ]]; then san="$san,IP:$extra"; else san="$san,DNS:$extra"; fi
done

openssl req -x509 -newkey rsa:2048 -nodes -days 825 -subj "/CN=GNM Live" \
  -keyout "$DIR/key.pem" -out "$DIR/cert.pem" -addext "subjectAltName=$san" 2>/dev/null
chmod 600 "$DIR/key.pem"
echo "Certificate written to $DIR (subjectAltName: $san)"
