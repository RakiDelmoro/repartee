#!/usr/bin/env bash
# usbipd attaches the XIAO to Docker Desktop's VM, so its ttyACM node shows up
# in this container's sysfs but not in /dev (a fresh tmpfs). Recreate the node;
# devcontainer.json grants access to the ttyACM major through
# --device-cgroup-rule.
set -eu

node=/sys/class/tty/ttyACM0
if [ ! -e "$node" ]; then
  echo "[serial] $node absent; run 'usbipd attach --wsl docker-desktop --busid 5-1' on Windows, then rerun this script."
  exit 0
fi

IFS=: read -r major minor < "$node/dev"
if [ ! -e /dev/ttyACM0 ]; then
  mknod /dev/ttyACM0 c "$major" "$minor"
fi
chmod 660 /dev/ttyACM0

# Ignore carrier detect, otherwise the open below can block on a board that
# does not assert DSR and the check would report a false failure.
stty -F /dev/ttyACM0 clocal 2>/dev/null || true

if ! timeout 2 sh -c 'exec 9<>/dev/ttyACM0' 2>/dev/null; then
  echo "[serial] /dev/ttyACM0 (c $major:$minor) cannot be opened."
  echo "[serial] add \"--device-cgroup-rule=c $major:* rwm\" to runArgs in .devcontainer/devcontainer.json and rebuild the container."
  exit 0
fi

echo "[serial] /dev/ttyACM0 ready (c $major:$minor)"