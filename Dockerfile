FROM osrf/ros:jazzy-desktop-full

ENV DEBIAN_FRONTEND=noninteractive

# Python packages available via apt (numpy, opencv and pillow are also pulled in
# by the ROS desktop image; listed explicitly to make the dependency obvious).
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip \
        python3-numpy \
        python3-opencv \
        python3-pil \
        python3-pytest \
    && rm -rf /var/lib/apt/lists/*

# Keep the apt numpy 1.26.4 (ABI-compatible with the apt OpenCV and ROS Python
# packages) instead of letting pip upgrade it to numpy 2.x.
ENV PIP_BREAK_SYSTEM_PACKAGES=1
ENV PIP_NO_CACHE_DIR=1
RUN echo "numpy==1.26.4" > /etc/pip-constraints.txt
ENV PIP_CONSTRAINT=/etc/pip-constraints.txt

# Packages only available via pip (no apt packages on Ubuntu 24.04 / ROS Jazzy).
# opencv-python is intentionally not installed: python3-opencv provides cv2 and
# the pip wheel would shadow it.
RUN pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu118
RUN pip install transformers accelerate rosbags transformations pybase64

# ros2-numpy pins numpy==1.24.2 (no Python 3.12 wheel), so install it without
# dependencies; its other dependencies are installed above.
RUN pip install --no-deps ros2-numpy

WORKDIR /workspace
COPY . /workspace
ENV PYTHONPATH=/workspace

CMD ["bash"]
