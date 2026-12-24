#!/bin/bash
set -e
cd -- "$(/usr/bin/dirname -- "$0")"

# Keep Conda, user-site packages and previously sourced overlays out of the build.
exec /usr/bin/env -i HOME="$HOME" PATH=/usr/bin:/bin LANG=C.UTF-8 PYTHONNOUSERSITE=1 \
    /bin/bash -e <<'BUILD'
source /opt/ros/humble/setup.bash
# Prefer Ubuntu's matching setuptools and packaging over /usr/local versions.
export PYTHONPATH="/usr/lib/python3/dist-packages:$PYTHONPATH"
exec /usr/bin/python3 /usr/bin/colcon build --symlink-install --packages-select open_vocab_det_seg_ros2
BUILD
