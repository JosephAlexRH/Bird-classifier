# Shared Pi address lookup for the deploy/*.sh laptop scripts (source it).
#
# resolve_pi_address prints birdhub.local's IPv4 address if the name resolves (getent,
# then avahi-resolve), otherwise the LAN fallback below. WSL2 often can't resolve .local
# names, so the fallback matters there. Update PI_FALLBACK_ADDRESS when the Pi gets a new
# DHCP lease; in the field the Pi's own hotspot is 192.168.4.1.

PI_HOST_NAME="birdhub.local"
PI_FALLBACK_ADDRESS="192.168.7.219"

resolve_pi_address() {
  local ip=""
  ip="$(timeout 4 getent ahostsv4 "${PI_HOST_NAME}" 2>/dev/null | awk 'NR==1 {print $1}')" || true
  if [[ -z "${ip}" ]] && command -v avahi-resolve >/dev/null 2>&1; then
    ip="$(timeout 4 avahi-resolve -4 -n "${PI_HOST_NAME}" 2>/dev/null | awk '{print $2}')" || true
  fi
  if [[ -n "${ip}" ]]; then
    echo "Found the Pi as ${PI_HOST_NAME} (${ip})." >&2
    echo "${ip}"
  else
    echo "${PI_HOST_NAME} not found; using the fallback address ${PI_FALLBACK_ADDRESS}." >&2
    echo "${PI_FALLBACK_ADDRESS}"
  fi
}
