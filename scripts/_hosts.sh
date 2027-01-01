# Sourced by the two-host scripts. No machine address, host name or remote path is built into them: set these (for example in an untracked scripts/hosts.env, which this file
# reads when it exists) before running any of them.
#   LINUX_IP / MAC_IP         the two hosts' addresses on the link under test (Thunderbolt)       LINUX_LAN_IP / MAC_LAN_IP   their management-LAN addresses
#   MAC_HOST                  the Mac's ssh host                                                  MAC_DIR   the adapter checkout on the Mac (a path relative to the Mac home, or absolute; no tilde)
[ -f "$(dirname "${BASH_SOURCE[0]}")/hosts.env" ] && . "$(dirname "${BASH_SOURCE[0]}")/hosts.env"
: "${LINUX_IP:?set LINUX_IP (see scripts/_hosts.sh)}" "${MAC_IP:?set MAC_IP}" "${MAC_HOST:?set MAC_HOST}"
