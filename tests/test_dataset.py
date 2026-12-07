import numpy as np
import pytest
from PIL import Image
from datasets.dataset_utils import *
from datasets.openlane_dataset import OpenLaneDataset
from datasets.once_dataset import ONCEDataset
from datasets.apollo_dataset import ApolloDataset, ground_to_canonical
from losses.projection_loss import project


def test_annotation_coordinate_frames(cfg):
    raw = {'annotation_data': {'lane_lines': [{'xyz': [[10, 20], [2, 2], [1, 1]], 'visibility': [1, 1]}], 'intrinsic': np.eye(3).tolist()}}
    p, v, _, _ = OpenLaneDataset(cfg, []).parse(raw)
    np.testing.assert_allclose(p[0], [[-2, 10, 1], [-2, 20, 1]])
    once = {'annotation_data': {'lanes': [[[-2, -1, 10], [-2, -1, 20]]], 'calibration': np.eye(3).tolist()}}
    q, _, _, _ = ONCEDataset(cfg, []).parse(once)
    np.testing.assert_allclose(p[0], q[0])


def test_apollo_height_pitch_and_inverse(cfg):
    raw = {'annotation_data': {'cam_height': 1.5, 'cam_pitch': 0., 'laneLines': [[[0, 10, 0], [0, 20, 0]]], 'laneLines_visibility': [[1, 1]]}}
    p, _, _, _ = ApolloDataset(cfg, []).parse(raw)
    np.testing.assert_allclose(p[0], [[0, 10, -1.5], [0, 20, -1.5]])
    matrix = ground_to_canonical(1.7, .1)
    points = np.array([[1, 10, 0], [-1, 20, 1.]])
    np.testing.assert_allclose(transform_points(transform_points(points, matrix), np.linalg.inv(matrix)), points, atol=1e-12)
    camera = CANONICAL_TO_CAMERA @ transform_points(points, matrix).T
    c, s = np.cos(.1), np.sin(.1)
    expected = np.array([[1, 0, 0], [0, -s, -c], [0, c, -s]]) @ points.T + np.array([[0], [1.7], [0]])
    np.testing.assert_allclose(camera, expected)


def test_resize_intrinsic_projection():
    image = Image.new('RGB', (200, 100)); K = np.array([[100, 0, 100], [0, 100, 50], [0, 0, 1.]])
    resized, new, affine = letterbox(image, [100, 100], K)
    assert resized.size == (100, 100)
    np.testing.assert_allclose(new, [[50, 0, 50], [0, 50, 50], [0, 0, 1]])
    cam = np.array([1, 2, 10.]); a = K @ cam; b = new @ cam
    np.testing.assert_allclose(b/b[2], affine @ (a/a[2]))


def test_visibility_no_gap_bridging_or_nan():
    p = [[0, 0, 0], [1, 10, 0], [2, 20, 0], [3, 30, 0]]
    out, valid = resample_lane(p, [1, 0, 1, 1], [-5, 0, 5, 10, 15, 20, 25, 30, 35])
    assert valid.tolist() == [False, True, False, False, False, True, True, True, False]
    assert np.isfinite(out).all()


def test_horizontal_projection_consistency():
    K = np.array([[50., 0, 48], [0, 50, 32], [0, 0, 1.]])
    p = np.array([2., 10., -1.])
    uv = K @ CANONICAL_TO_CAMERA @ p
    H = np.array([[-1., 0, 95], [0, 1, 0], [0, 0, 1]])
    newK = H @ K @ np.diag([-1., 1., 1.])
    reflected = p.copy(); reflected[0] *= -1
    uv2 = newK @ CANONICAL_TO_CAMERA @ reflected
    np.testing.assert_allclose(uv2/uv2[2], H @ (uv/uv[2]))


def test_real_reader_fixture(tmp_path, cfg):
    from tests.conftest import make_fixture_data
    from datasets import build_dataset
    cfg = make_fixture_data(tmp_path, cfg)
    image, target = build_dataset(cfg, 'train')[0]
    assert image.shape == (3, 64, 96)
    assert target['points'].shape == (1, 5, 3)
    assert target['valid'].all()
