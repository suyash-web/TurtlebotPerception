import numpy as np
from scipy.spatial import cKDTree
import math
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2, PointField
from visualization_msgs.msg import Marker, MarkerArray
from geometry_msgs.msg import TransformStamped
from tf2_ros.static_transform_broadcaster import StaticTransformBroadcaster


# ==========================================
# CONFIGURATION CLASS
# ==========================================
class PipelineConfig:
    def __init__(self):
        # topic
        self.topic = "/oakd/points"

        # Voxel downsampling
        self.voxel_size = 0.02

        # Passthrough/Box Filter (Min/Max XYZ)
        self.box_min = np.array([-0.60, -0.35, 0.20], dtype=np.float32)
        self.box_max = np.array([ 0.60,  0.45, 1.50], dtype=np.float32)

        # Plane RANSAC
        self.floor_dist = 0.03
        self.target_normal = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        self.normal_thresh = 0.80
        self.plane_iters = 300

        # Normal estimation
        self.normal_k = 12

        # Euclidean clustering
        self.cluster_dist = 0.09
        self.min_cluster_size = 20
        self.max_cluster_size = 2500

        # Cylinder RANSAC
        self.cyl_radius = 0.055
        self.cyl_radius_tol = 0.025
        self.cyl_axis_thresh = 0.70
        self.cyl_iters = 250
        self.min_cyl_inliers = 18
        self.max_cylinders = 3

        # HSV hue ranges in degrees
        self.COLOR_RANGES = {
            "red":   [(0, 25), (335, 360)],
            "green": [(45, 110)],
            "blue":  [(170, 260)],
            "pink":  [(270, 340)],
        }


# ==========================================
# VISUALIZER CLASS
# ==========================================
class CylinderVisualizer:
    def __init__(self, publisher):
        self.pub_markers = publisher

    def create_cylinder_marker(self, center, axis, radius, height, rgb, marker_id, frame_id):
        m = Marker()
        m.header.frame_id = frame_id
        m.id = marker_id
        m.type = Marker.CYLINDER
        m.action = Marker.ADD

        m.pose.position.x = float(center[0])
        m.pose.position.y = float(center[1])
        m.pose.position.z = float(center[2])

        # RViz cylinder is aligned with +Z by default
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        axis = self.normalize_vec(axis)
        q = self.quat_from_two_vectors(z_axis, axis)

        m.pose.orientation.x = float(q[0])
        m.pose.orientation.y = float(q[1])
        m.pose.orientation.z = float(q[2])
        m.pose.orientation.w = float(q[3])

        m.scale.x = float(radius * 2.0)
        m.scale.y = float(radius * 2.0)
        m.scale.z = float(height)

        m.color.r = float(rgb[0])
        m.color.g = float(rgb[1])
        m.color.b = float(rgb[2])
        m.color.a = 1.0
        return m

    def publish_viz(self, cylinders, frame_id):
        ma = MarkerArray()

        clear_marker = Marker()
        clear_marker.action = Marker.DELETEALL
        ma.markers.append(clear_marker)

        for i, (model, rgb, name) in enumerate(cylinders):
            center, axis, radius, height = model
            marker = self.create_cylinder_marker(center, axis, radius, height, rgb, 2000 + i, frame_id)
            marker.ns = name
            ma.markers.append(marker)

        self.pub_markers.publish(ma)

    def normalize_vec(self, v):
        n = np.linalg.norm(v)
        if n < 1e-8:
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        return v / n

    def quat_from_two_vectors(self, v_from, v_to):
        v_from = self.normalize_vec(v_from).astype(np.float64)
        v_to = self.normalize_vec(v_to).astype(np.float64)

        dot = np.dot(v_from, v_to)

        if dot > 0.999999:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)

        if dot < -0.999999:
            ortho = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            if abs(v_from[0]) > 0.9:
                ortho = np.array([0.0, 1.0, 0.0], dtype=np.float64)
            axis = np.cross(v_from, ortho)
            axis = axis / np.linalg.norm(axis)
            return np.array([axis[0], axis[1], axis[2], 0.0], dtype=np.float64)

        axis = np.cross(v_from, v_to)
        s = math.sqrt((1.0 + dot) * 2.0)
        invs = 1.0 / s

        qx = axis[0] * invs
        qy = axis[1] * invs
        qz = axis[2] * invs
        qw = 0.5 * s

        q = np.array([qx, qy, qz, qw], dtype=np.float64)
        q = q / np.linalg.norm(q)
        return q


# ==========================================
# PIPELINE LOGIC
# ==========================================
class CylinderPipeline:
    def __init__(self, cfg: PipelineConfig):
        self.cfg = cfg

    def rgb_to_hsv(self, r, g, b):
        mx = max(r, g, b)
        mn = min(r, g, b)
        df = mx - mn

        if df == 0:
            h = 0.0
        elif mx == r:
            h = (60.0 * ((g - b) / df) + 360.0) % 360.0
        elif mx == g:
            h = (60.0 * ((b - r) / df) + 120.0) % 360.0
        else:
            h = (60.0 * ((r - g) / df) + 240.0) % 360.0

        s = 0.0 if mx == 0 else (df / mx)
        v = mx
        return h, s, v

    def label_color(self, rgb):
        h, s, v = self.rgb_to_hsv(*rgb)

        # Reject dark clusters
        if v < 0.20:
            return "unknown"
        if s < 0.12:
            return "unknown"

        for color, ranges in self.cfg.COLOR_RANGES.items():
            for lo, hi in ranges:
                if lo <= h <= hi:
                    return color

        return "unknown"

    # -----------------------
    # Box filter
    # -----------------------
    def box_filter(self, pts, colors):
        mask = np.all((pts >= self.cfg.box_min) & (pts <= self.cfg.box_max), axis=1)
        return pts[mask], colors[mask]

    # -----------------------
    # Voxel downsample
    # -----------------------
    def downsample(self, pts, colors):
        if len(pts) == 0:
            return pts, colors

        voxel_index = np.floor(pts / self.cfg.voxel_size).astype(np.int32)
        _, idx_unique = np.unique(voxel_index, axis=0, return_index=True)
        idx_unique = np.sort(idx_unique)

        return pts[idx_unique], colors[idx_unique]

    # -----------------------
    # Normal estimation
    # -----------------------
    def estimate_normals(self, pts, k=15):
        n = len(pts)

        if n == 0:
            return np.zeros((0, 3), dtype=np.float32)

        if n < 3:
            return np.tile(np.array([0.0, 1.0, 0.0], dtype=np.float32), (n, 1))

        k_eff = min(k, n)
        tree = cKDTree(pts)
        normals = np.zeros((n, 3), dtype=np.float32)

        for i, p in enumerate(pts):
            _, idxs = tree.query(p, k=k_eff)
            idxs = np.atleast_1d(idxs)

            neighbors = pts[idxs]
            if len(neighbors) < 3:
                normals[i] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                continue

            neighbors_centered = neighbors - neighbors.mean(axis=0)
            _, _, vh = np.linalg.svd(neighbors_centered, full_matrices=False)
            normal = vh[-1]

            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                normals[i] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            else:
                normals[i] = (normal / norm_len).astype(np.float32)

        return normals
    
    def filter_cylinder_normals(self, pts, normals):
        if len(pts) == 0:
            return pts, normals, np.array([], dtype=np.int64)

        vertical = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        score = np.abs(normals @ vertical)
        keep_mask = score < 0.35

        keep_idx = np.where(keep_mask)[0]
        return pts[keep_mask], normals[keep_mask], keep_idx
    
    def semantic_rgb(self, color_name):
        if color_name == "red":
            return np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if color_name == "green":
            return np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if color_name == "blue":
            return np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if color_name == "pink":
            return np.array([1.0, 0.4, 0.7], dtype=np.float32)
        return np.array([0.5, 0.5, 0.5], dtype=np.float32)

    def find_plane_ransac(self, pts, iters=None):
        if iters is None:
            iters = self.cfg.plane_iters

        n_pts = len(pts)
        if n_pts < 3:
            return None, np.zeros(n_pts, dtype=bool)

        best_inliers = np.array([], dtype=np.int64)
        best_model = None

        for _ in range(iters):
            idx = np.random.choice(n_pts, 3, replace=False)
            p0, p1, p2 = pts[idx]

            v1 = p1 - p0
            v2 = p2 - p0
            normal = np.cross(v1, v2)

            norm_len = np.linalg.norm(normal)
            if norm_len < 1e-8:
                continue

            normal = normal / norm_len

            # Accept both upward and downward plane normals
            if abs(np.dot(normal, self.cfg.target_normal)) < self.cfg.normal_thresh:
                continue

            d = -np.dot(normal, p0)
            dists = np.abs(pts @ normal + d)
            inliers = np.where(dists < self.cfg.floor_dist)[0]

            if len(inliers) > len(best_inliers):
                best_inliers = inliers
                best_model = (normal, d)

        inlier_mask = np.zeros(n_pts, dtype=bool)
        if len(best_inliers) > 0:
            inlier_mask[best_inliers] = True

        return best_model, inlier_mask

    # -----------------------
    # Euclidean clustering
    # Returns list of index arrays
    # -----------------------
    def euclidean_clustering(self, pts):
        if len(pts) == 0:
            return []

        tree = cKDTree(pts)
        visited = np.zeros(len(pts), dtype=bool)
        clusters = []

        for seed_idx in range(len(pts)):
            if visited[seed_idx]:
                continue

            queue = [seed_idx]
            visited[seed_idx] = True
            cluster_indices = []

            while queue:
                current = queue.pop()
                cluster_indices.append(current)

                nbrs = tree.query_ball_point(pts[current], self.cfg.cluster_dist)
                for nbr in nbrs:
                    if not visited[nbr]:
                        visited[nbr] = True
                        queue.append(nbr)

            cluster_indices = np.array(cluster_indices, dtype=np.int64)

            if self.cfg.min_cluster_size <= len(cluster_indices) <= self.cfg.max_cluster_size:
                clusters.append(cluster_indices)

        return clusters

    # -----------------------
    # Filter clusters by rough object geometry
    # -----------------------
    def filter_object_clusters(self, pts, clusters):
        good_clusters = []

        for cluster_idx in clusters:
            cluster_pts = pts[cluster_idx]

            xyz_min = np.min(cluster_pts, axis=0)
            xyz_max = np.max(cluster_pts, axis=0)
            extent = xyz_max - xyz_min

            height = extent[1]
            width_x = extent[0]
            width_z = extent[2]

            if height < 0.08:
                continue
            if height > 0.80:
                continue
            if width_x > 0.35 or width_z > 0.35:
                continue

            good_clusters.append(cluster_idx)

        return good_clusters

    def find_single_cylinder(self, cluster_pts, cluster_normals, iters=None):
        if iters is None:
            iters = self.cfg.cyl_iters

        n_pts = len(cluster_pts)
        if n_pts < 12:
            return None, np.array([], dtype=np.int64)

        # Use only normals that look like cylinder side-wall normals
        filt_pts, filt_normals, filt_idx = self.filter_cylinder_normals(cluster_pts, cluster_normals)
        if len(filt_pts) < 8:
            return None, np.array([], dtype=np.int64)

        best_inliers = np.array([], dtype=np.int64)
        best_model = None
        vertical = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        for _ in range(iters):
            idx = np.random.choice(len(filt_pts), 2, replace=False)
            p1, p2 = filt_pts[idx]
            n1, n2 = filt_normals[idx]

            axis = np.cross(n1, n2)
            axis_norm = np.linalg.norm(axis)
            if axis_norm < 1e-8:
                continue

            axis = axis / axis_norm

            if np.dot(axis, vertical) < 0:
                axis = -axis

            # Stronger vertical agreement to reduce wobble
            if abs(np.dot(axis, vertical)) < 0.75:#0.85:
                continue

            # Use all cluster points for inlier counting, not just filtered subset
            vecs = cluster_pts - p1
            dists = np.linalg.norm(np.cross(vecs, axis), axis=1)

            inliers = np.where(np.abs(dists - self.cfg.cyl_radius) < self.cfg.cyl_radius_tol)[0]

            if len(inliers) > len(best_inliers):
                inlier_pts = cluster_pts[inliers]

                # Better center estimate: midpoint of axis-aligned extent
                proj = inlier_pts @ axis
                pmin = inlier_pts[np.argmin(proj)]
                pmax = inlier_pts[np.argmax(proj)]
                center = 0.5 * (pmin + pmax)

                height = float(np.max(proj) - np.min(proj))
                height = max(height, 0.10)

                best_inliers = inliers
                # Force visualization axis to vertical to eliminate wobble
                best_model = (center, vertical.copy(), self.cfg.cyl_radius, height)

        if best_model is None or len(best_inliers) < self.cfg.min_cyl_inliers:
            return None, np.array([], dtype=np.int64)

        # Extra validation to reject weak fits
        inlier_ratio = len(best_inliers) / float(len(cluster_pts))
        if inlier_ratio < 0.20:
            return None, np.array([], dtype=np.int64)

        return best_model, best_inliers


# ==========================================
# ROS NODE
# ==========================================
class CylinderProcessorNode(Node):
    def __init__(self):
        super().__init__("cylinder_processor_node")

        self.cfg = PipelineConfig()
        self.pipeline = CylinderPipeline(self.cfg)

        # Publish static TF once so RViz always has a valid frame
        self.tf_broadcaster = StaticTransformBroadcaster(self)
        self.publish_static_tf()

        # Debug point cloud stages
        self.pub_stage0 = self.create_publisher(PointCloud2, "pipeline/stage0_box", 10)
        self.pub_stage1 = self.create_publisher(PointCloud2, "pipeline/no_planes", 10)
        self.pub_stage3 = self.create_publisher(PointCloud2, "pipeline/stage3_candidates", 10)
        self.pub_stage4 = self.create_publisher(PointCloud2, "pipeline/cylinder_inliers", 10)

        # Final markers
        marker_pub = self.create_publisher(MarkerArray, "viz/detections", 10)
        self.visualizer = CylinderVisualizer(marker_pub)

        # Subscribe to point cloud
        self.sub = self.create_subscription(
            PointCloud2,
            self.cfg.topic,
            self.listener_callback,
            10
        )

        # Keep last detections so moving bag does not flicker badly
        self.last_detected_cylinders = []
        self.missed_detection_count = 0
        self.max_missed_detections = 5

    def publish_static_tf(self):
        t = TransformStamped()
        t.header.stamp = self.get_clock().now().to_msg()
        t.header.frame_id = "world"
        t.child_frame_id = "oakd_rgb_camera_optical_frame"

        t.transform.translation.x = 0.0
        t.transform.translation.y = 0.0
        t.transform.translation.z = 0.0

        t.transform.rotation.x = 0.0
        t.transform.rotation.y = 0.0
        t.transform.rotation.z = 0.0
        t.transform.rotation.w = 1.0

        self.tf_broadcaster.sendTransform(t)

    def numpy_to_pc2_rgb(self, pts, colors, frame_id):
        msg = PointCloud2()
        msg.header.frame_id = frame_id
        msg.height = 1
        msg.width = len(pts)

        field_x = PointField()
        field_x.name = "x"
        field_x.offset = 0
        field_x.datatype = PointField.FLOAT32
        field_x.count = 1

        field_y = PointField()
        field_y.name = "y"
        field_y.offset = 4
        field_y.datatype = PointField.FLOAT32
        field_y.count = 1

        field_z = PointField()
        field_z.name = "z"
        field_z.offset = 8
        field_z.datatype = PointField.FLOAT32
        field_z.count = 1

        field_rgb = PointField()
        field_rgb.name = "rgb"
        field_rgb.offset = 12
        field_rgb.datatype = PointField.FLOAT32
        field_rgb.count = 1

        msg.fields = [field_x, field_y, field_z, field_rgb]
        msg.is_bigendian = False
        msg.point_step = 16
        msg.row_step = msg.point_step * len(pts)
        msg.is_dense = True

        if len(pts) == 0:
            msg.data = b""
            return msg

        c = (np.clip(colors, 0.0, 1.0) * 255).astype(np.uint32)
        rgb_packed = (255 << 24) | (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]

        xyz = pts.astype(np.float32)
        rgb_as_float = rgb_packed.view(np.float32).reshape(-1, 1)
        data = np.hstack([xyz, rgb_as_float])

        msg.data = data.tobytes()
        return msg

    def publish_empty_pc(self, publisher, frame_id):
        publisher.publish(
            self.numpy_to_pc2_rgb(
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.float32),
                frame_id
            )
        )

    def listener_callback(self, msg):
        frame_id = msg.header.frame_id
        stride = msg.point_step // 4
        raw_data = np.frombuffer(msg.data, dtype=np.float32).reshape(-1, stride)

        # 1. Extract XYZ and remove invalid points
        pts = raw_data[:, :3]
        finite_mask = np.all(np.isfinite(pts), axis=1)
        pts = pts[finite_mask]

        # 2. Decode RGB from field index 4 (offset 16 bytes)
        rgb_uint32 = raw_data[finite_mask, 4].view(np.uint32)
        colors = np.vstack([
            ((rgb_uint32 >> 16) & 0xFF) / 255.0,
            ((rgb_uint32 >> 8) & 0xFF) / 255.0,
            (rgb_uint32 & 0xFF) / 255.0
        ]).T.astype(np.float32)

        if len(pts) == 0:
            self.publish_empty_pc(self.pub_stage0, frame_id)
            self.publish_empty_pc(self.pub_stage1, frame_id)
            self.publish_empty_pc(self.pub_stage3, frame_id)
            self.publish_empty_pc(self.pub_stage4, frame_id)
            self.visualizer.publish_viz([], frame_id)
            return

        # 3. Box filter
        pts_box, colors_box = self.pipeline.box_filter(pts, colors)
        if len(pts_box) == 0:
            self.publish_empty_pc(self.pub_stage0, frame_id)
            self.publish_empty_pc(self.pub_stage1, frame_id)
            self.publish_empty_pc(self.pub_stage3, frame_id)
            self.publish_empty_pc(self.pub_stage4, frame_id)
            self.visualizer.publish_viz([], frame_id)
            return

        self.pub_stage0.publish(self.numpy_to_pc2_rgb(pts_box, colors_box, frame_id))

        # Downsample
        pts_vox, colors_vox = self.pipeline.downsample(pts_box, colors_box)
        if len(pts_vox) < 10:
            self.publish_empty_pc(self.pub_stage1, frame_id)
            self.publish_empty_pc(self.pub_stage3, frame_id)
            self.publish_empty_pc(self.pub_stage4, frame_id)
            self.visualizer.publish_viz(self.last_detected_cylinders, frame_id)
            return

        # Remove planes
        _, plane_inlier_mask_1 = self.pipeline.find_plane_ransac(pts_vox)
        pts_after_plane1 = pts_vox[~plane_inlier_mask_1]
        colors_after_plane1 = colors_vox[~plane_inlier_mask_1]

        _, plane_inlier_mask_2 = self.pipeline.find_plane_ransac(pts_after_plane1)
        pts_nofloor = pts_after_plane1[~plane_inlier_mask_2]
        colors_nofloor = colors_after_plane1[~plane_inlier_mask_2]

        self.pub_stage1.publish(self.numpy_to_pc2_rgb(pts_nofloor, colors_nofloor, frame_id))

        if len(pts_nofloor) < 3:
            self.publish_empty_pc(self.pub_stage3, frame_id)
            self.publish_empty_pc(self.pub_stage4, frame_id)
            self.visualizer.publish_viz(self.last_detected_cylinders, frame_id)
            return

        # Estimate normals
        normals_nofloor = self.pipeline.estimate_normals(pts_nofloor, k=self.cfg.normal_k)

        # 7. Cluster and filter clusters
        clusters = self.pipeline.euclidean_clustering(pts_nofloor)
        clusters = self.pipeline.filter_object_clusters(pts_nofloor, clusters)
        clusters = sorted(clusters, key=lambda idx: len(idx), reverse=True)

        # Publish candidate clusters
        if len(clusters) > 0:
            cand_idx = np.concatenate(clusters)
            self.pub_stage3.publish(self.numpy_to_pc2_rgb(
                pts_nofloor[cand_idx],
                colors_nofloor[cand_idx],
                frame_id
            ))
        else:
            self.publish_empty_pc(self.pub_stage3, frame_id)

        # 8. Cylinder RANSAC per cluster
        detected_cylinders = []
        all_cyl_inlier_pts = []
        all_cyl_inlier_colors = []

        for cluster_idx in clusters[:self.cfg.max_cylinders * 3]:
            cluster_pts = pts_nofloor[cluster_idx]
            cluster_colors = colors_nofloor[cluster_idx]
            cluster_normals = normals_nofloor[cluster_idx]

            cyl_model, cyl_inliers = self.pipeline.find_single_cylinder(cluster_pts, cluster_normals)
            if cyl_model is None or len(cyl_inliers) == 0:
                continue

            cyl_inlier_pts = cluster_pts[cyl_inliers]
            cyl_inlier_colors = cluster_colors[cyl_inliers]

            avg_rgb = np.mean(cyl_inlier_colors, axis=0)
            color_name = self.pipeline.label_color(avg_rgb)

            # print("Cylinder RGB:", avg_rgb)
            # h, s, v = self.pipeline.rgb_to_hsv(*avg_rgb)
            # print("HSV:", h, s, v)

            if color_name in ["green", "blue", "pink", "red"]:
                detected_cylinders.append((cyl_model, avg_rgb, color_name))
                all_cyl_inlier_pts.append(cyl_inlier_pts)
                all_cyl_inlier_colors.append(cyl_inlier_colors)

            if len(detected_cylinders) >= self.cfg.max_cylinders:
                break

        # Publish cylinder inlier cloud
        if len(all_cyl_inlier_pts) > 0:
            stage4_pts = np.vstack(all_cyl_inlier_pts)
            stage4_colors = np.vstack(all_cyl_inlier_colors)
            self.pub_stage4.publish(self.numpy_to_pc2_rgb(stage4_pts, stage4_colors, frame_id))
        else:
            self.publish_empty_pc(self.pub_stage4, frame_id)

        if len(detected_cylinders) > 0:
            self.last_detected_cylinders = detected_cylinders
            self.missed_detection_count = 0
            self.visualizer.publish_viz(detected_cylinders, frame_id)
        else:
            self.missed_detection_count += 1

            if self.missed_detection_count <= self.max_missed_detections and len(self.last_detected_cylinders) > 0:
                self.visualizer.publish_viz(self.last_detected_cylinders, frame_id)
            else:
                self.last_detected_cylinders = []
                self.visualizer.publish_viz([], frame_id)

def main():
    rclpy.init()
    node = CylinderProcessorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
