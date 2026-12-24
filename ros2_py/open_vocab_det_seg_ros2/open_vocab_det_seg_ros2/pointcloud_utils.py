import cv2
import numpy as np
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2 as pc2npy

COLOR_PALETTE = []
XYZRGB_FIELDS = [
    PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
    PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
    PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
    PointField(name='rgb', offset=12, datatype=PointField.UINT32, count=1),
]


def get_color_pallete(num_unique_colors):
    global COLOR_PALETTE
    if len(COLOR_PALETTE) < num_unique_colors:
        additional_colors = [np.random.randint(0, 256, size=3) for _ in range(num_unique_colors - len(COLOR_PALETTE))]
        COLOR_PALETTE.extend(additional_colors)
    return COLOR_PALETTE[:num_unique_colors]


def _create_xyzrgb_cloud(header, xyz: np.ndarray, rgb: np.ndarray) -> PointCloud2:
    # Not using ros2_numpy.msgify: it writes XYZ and RGB as separate blocks that don't match its point_step.
    points = np.empty(len(xyz), dtype=pc2npy.dtype_from_fields(XYZRGB_FIELDS))
    points['x'], points['y'], points['z'] = xyz.T
    rgb = rgb.astype(np.uint32)
    points['rgb'] = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    return pc2npy.create_cloud(header, XYZRGB_FIELDS, points)


def _points_in_image_mask(pts_3d: np.ndarray,
                          camera_extrinsics: np.ndarray,
                          camera_intrinsics: np.ndarray,
                          dist_coeffs: np.ndarray,
                          mask: np.ndarray) -> np.ndarray:
    assert camera_extrinsics.shape == (4, 4), "Camera extrinsics must be a 4x4 matrix"
    assert camera_intrinsics.shape == (3, 3), "Camera intrinsics must be a 3x3 matrix"
    assert mask.ndim == 2, "Mask must be a 2D array"
    assert pts_3d.ndim == 2 and pts_3d.shape[1] == 3, "3D points must be a Nx3 array"

    valid_indices = np.zeros(len(pts_3d), dtype=bool)
    finite = np.all(np.isfinite(pts_3d), axis=1)
    if not np.any(finite):
        return valid_indices

    # Transform points to camera coordinate system
    pts_in_img, _ = cv2.projectPoints(pts_3d[finite],
                                      cv2.Rodrigues(camera_extrinsics[:3, :3])[0],
                                      camera_extrinsics[:3, 3],
                                      camera_intrinsics,
                                      dist_coeffs)

    pts_in_img = pts_in_img.reshape(-1, 2)
    h, w = mask.shape

    # Keep the validity mask aligned with the original point array.
    in_image = np.all(np.isfinite(pts_in_img) & (pts_in_img >= [0, 0]) & (pts_in_img < [w, h]), axis=1)
    valid_pixels = pts_in_img[in_image].astype(np.intp)
    valid_indices[np.flatnonzero(finite)[in_image]] = mask[valid_pixels[:, 1], valid_pixels[:, 0]].astype(bool)
    return valid_indices


def crop_points_from_image_mask(pts_3d: np.ndarray,
                                camera_extrinsics: np.ndarray,
                                camera_intrinsics: np.ndarray,
                                dist_coeffs: np.ndarray,
                                mask: np.ndarray):
    return pts_3d[_points_in_image_mask(pts_3d, camera_extrinsics, camera_intrinsics, dist_coeffs, mask)]


def point_clusters_from_image_masks(pointcloud: PointCloud2,
                                    masks: np.ndarray[np.ndarray],
                                    camera_extrinsics: np.ndarray,
                                    camera_intrinsics: np.ndarray,
                                    dist_coeffs: np.ndarray,
                                    return_as_list: bool):
    points = pc2npy.read_points(pointcloud)
    if not {'x', 'y', 'z'}.issubset(points.dtype.names):
        raise ValueError("Point cloud must atleast have x, y, and z fields")

    pc_clusters = []
    xyzs = np.empty((0, 3), dtype=np.float64)
    rgbs = np.empty((0, 3), dtype=np.uint8)
    colors = get_color_pallete(len(masks))

    for mask, color in zip(masks, colors):
        pts_3d = np.column_stack((points['x'], points['y'], points['z'])).astype(np.float64)
        selected = points[_points_in_image_mask(pts_3d, camera_extrinsics, camera_intrinsics, dist_coeffs, mask)]
        # create_cloud expects the compact field layout, which may differ from point_step.
        selected = selected.astype(pc2npy.dtype_from_fields(pointcloud.fields), copy=False)

        if return_as_list:
            pc_clusters.append(pc2npy.create_cloud(pointcloud.header, pointcloud.fields, selected))
        else:
            rgb = np.repeat(np.asarray(color, dtype=np.uint8).reshape(1, 3), len(selected), axis=0)
            rgbs = np.vstack((rgbs, rgb))
            xyzs = np.vstack((xyzs, np.column_stack((selected['x'], selected['y'], selected['z'])).astype(np.float64)))

    if return_as_list:
        return pc_clusters
    else:
        return _create_xyzrgb_cloud(pointcloud.header, xyzs, rgbs)


def colorize_pointcloud_clusters(pc_clusters: list[PointCloud2]):
    cluster_color_palette = get_color_pallete(len(pc_clusters))
    colored_clusters = []
    for cluster, color in zip(pc_clusters, cluster_color_palette):
        if not {'x', 'y', 'z'}.issubset(field.name for field in cluster.fields):
            raise ValueError("Point cloud must have x, y, and z fields")
        points = pc2npy.read_points(cluster, field_names=['x', 'y', 'z'])
        xyz = np.column_stack((points['x'], points['y'], points['z'])).astype(np.float32)
        rgb = np.repeat(np.asarray(color, dtype=np.uint8).reshape(1, 3), len(xyz), axis=0)
        colored_clusters.append(_create_xyzrgb_cloud(cluster.header, xyz, rgb))
    return colored_clusters
