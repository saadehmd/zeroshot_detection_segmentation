# zeroshot_detection_segmentation
A simple pet project to experiment with SOTA zero-shot VLM object-detection and image-segmentation algorithms. 

## Build and install the parent Python package

From the repository root, choose **one** of the following ways to create and
activate an isolated Python 3.10 environment.

**Conda**

```bash
conda create -n open_vocab_det_seg_py310 python=3.10 pip
conda activate open_vocab_det_seg_py310
```

**venv**

```bash
python3.10 -m venv .venv
source .venv/bin/activate
```

With the environment active, build and install the parent package and all
dependencies declared in [pyproject.toml](./pyproject.toml):

```bash
pip install .
```

## Build the ROS 2 package

With ROS 2 Humble and `colcon` installed, run the following from the repository
root to build `open_vocab_det_seg_ros2` and load the workspace overlay:

```bash
./ros2_py/build.sh && source ros2_py/install/setup.bash
```

The [build script](./ros2_py/build.sh) uses Ubuntu's system Python even when
Conda or a virtual environment is active. It does not install the parent package.

## Run the point cloud segmentation node

After sourcing the overlay, activate the Python 3.10 environment containing the
parent package and `ros2-numpy`. From the repository root, use `--prefix` to
run the installed script with that environment's Python:

```bash
ros2 run --prefix "$(command -v python)" open_vocab_det_seg_ros2 pointcloud_segmentation_node \
  --ros-args --params-file ros2_py/open_vocab_det_seg_ros2/config/pointcloud_segmentation.yaml \
  -p classes_file:="$PWD/class_labels.txt" -p pointcloud_topic:=/cabin_ouster/points
```

Adjust the [topics and calibration](#ros-2-node-parameters) for your sensors.

## Formatting

YAPF is configured in [.style.yapf](./.style.yapf) with a 120-character line limit
and vertically aligned wrapped arguments. With YAPF installed, run
`python -m yapf --recursive --in-place .` from the repository root to format the
Python files, or `python -m yapf --recursive --diff .` to preview changes.

VS Code is configured to format Python files on save using the `eeyore.yapf`
extension.

## ROS 2 node parameters

Configure `pointcloud_segmentation_node` using
[pointcloud_segmentation.yaml](./ros2_py/open_vocab_det_seg_ros2/config/pointcloud_segmentation.yaml).
The file is installed under `share/open_vocab_det_seg_ros2/config/`. Pass it to
the node with `--ros-args --params-file <path-to-file>`.

### Input topics and labels

| Parameter | Node default | What to set |
| --- | --- | --- |
| `image_topic` | `/camera/image_raw` | Full image topic, including `/compressed` for the supplied example. |
| `use_compressed` | `false` | Use `true` for `CompressedImage` and `false` for raw `Image` messages. |
| `pointcloud_topic` | `/camera/pointcloud` | Input `PointCloud2` topic. The example uses `/ouster/points`; use `/cabin_ouster/points` for the `cabin_ouster` namespace. |
| `classes_file` | `./classes.txt` | Readable label file, one class per line. Relative paths start at the node's working directory. |

The example YAML selects `/camera/image_raw/compressed` with `use_compressed: true`.
Replace its machine-specific `classes_file` path with the absolute path to
[class_labels.txt](./class_labels.txt) or your own label file.

### Calibration and coordinate frames

Provide all three calibration arrays in the YAML for your sensor setup. The
current node initializes the matrices before it can fall back to `CameraInfo`
or TF, so topic and frame names alone are not enough.

| Parameter | Node default | What to set |
| --- | --- | --- |
| `camera_intrinsics` | Unset | 3 × 3 camera matrix in row-major order: `[fx, 0, cx, 0, fy, cy, 0, 0, 1]`. |
| `dist_coeffs` | Unset | Camera distortion coefficients from the same calibration as the intrinsics. |
| `camera_to_lidar_transform` | Unset | 4 × 4 transform from camera to LiDAR coordinates, flattened row by row (16 values). |
| `camera_info_topic` | `/camera/camera_info` | Camera calibration topic (`CameraInfo`). |
| `camera_frame` | `camera` | Source TF frame for the camera-to-LiDAR transform. |
| `lidar_frame` | `lidar` | Target TF frame for the camera-to-LiDAR transform. |
