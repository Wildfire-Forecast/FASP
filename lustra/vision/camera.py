import numpy as np

from .geometry import get_camera_basis


def get_parallel_stereo_views(base_eye_pos, cam_target, cam_up, baseline_m):
    forward, right, _ = get_camera_basis(base_eye_pos, cam_target, cam_up)
    left_eye = base_eye_pos - right * (baseline_m / 2.0)
    right_eye = base_eye_pos + right * (baseline_m / 2.0)
    view_dist = np.linalg.norm(cam_target - base_eye_pos)
    left_target = left_eye + forward * view_dist
    right_target = right_eye + forward * view_dist
    return left_eye, right_eye, left_target, right_target
