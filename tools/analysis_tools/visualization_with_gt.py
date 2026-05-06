import sys
sys.path.append('')
import os
import argparse
import os.path as osp
from PIL import Image
from tqdm import tqdm
from typing import List, Dict

import cv2
import mmcv
import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from pyquaternion import Quaternion
from nuscenes.nuscenes import NuScenes
from mmdet.datasets.pipelines import to_tensor
from matplotlib.collections import LineCollection
from nuscenes.utils.data_classes import LidarPointCloud, Box
from nuscenes.eval.common.data_classes import EvalBoxes, EvalBox
from nuscenes.eval.detection.utils import category_to_detection_name
from nuscenes.utils.geometry_utils import view_points, box_in_image, BoxVisibility, transform_matrix

from projects.mmdet3d_plugin.core.bbox.structures.nuscenes_box import CustomNuscenesBox, CustomDetectionBox, color_map
from projects.mmdet3d_plugin.datasets.nuscenes_vad_dataset import VectorizedLocalMap, LiDARInstanceLines

plt.ioff()


cams = ['CAM_FRONT',
 'CAM_FRONT_RIGHT',
 'CAM_BACK_RIGHT',
 'CAM_BACK',
 'CAM_BACK_LEFT',
 'CAM_FRONT_LEFT']


_bev_fig = None
_bev_ax = None


def _get_bev_canvas(figsize=(4, 4)):
    global _bev_fig, _bev_ax
    if _bev_fig is None or _bev_ax is None:
        _bev_fig, _bev_ax = plt.subplots(1, 1, figsize=figsize)
    else:
        _bev_ax.cla()
        _bev_fig.set_size_inches(figsize[0], figsize[1], forward=True)
    return _bev_fig, _bev_ax


def fig_to_bgr(fig):
    fig.canvas.draw()
    width, height = fig.canvas.get_width_height()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(height, width, 3)
    return cv2.cvtColor(buf, cv2.COLOR_RGB2BGR)


def get_plan_result(plan_data, sample_token):
    if plan_data is not None and 'plan_results' in plan_data and sample_token in plan_data['plan_results']:
        return plan_data['plan_results'][sample_token]
    return None


def resize_to_height(img, target_h):
    if img is None:
        return None
    h, w = img.shape[:2]
    if h == target_h:
        return img
    new_w = max(1, int(round(w * (target_h / h))))
    return cv2.resize(img, (new_w, target_h))

BOX_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def draw_pred_boxes_cv2(img, boxes, camera_intrinsic, thickness=2):
    if img is None or camera_intrinsic is None:
        return img
    for box in boxes:
        corners = box.corners()
        if np.any(corners[2, :] <= 0.1):
            continue
        pts = view_points(corners, camera_intrinsic, normalize=True)[:2, :].T
        pts = np.round(pts).astype(int)
        color = tuple(int(c) for c in get_color(box.name))[::-1]
        for i, j in BOX_EDGES:
            p1 = (int(pts[i, 0]), int(pts[i, 1]))
            p2 = (int(pts[j, 0]), int(pts[j, 1]))
            cv2.line(img, p1, p2, color, thickness=thickness, lineType=cv2.LINE_AA)
    return img


def render_annotation(
        anntoken: str,
        margin: float = 10,
        view: np.ndarray = np.eye(4),
        box_vis_level: BoxVisibility = BoxVisibility.ANY,
        out_path: str = 'render.png',
        extra_info: bool = False) -> None:
    """
    Render selected annotation.
    :param anntoken: Sample_annotation token.
    :param margin: How many meters in each direction to include in LIDAR view.
    :param view: LIDAR view point.
    :param box_vis_level: If sample_data is an image, this sets required visibility for boxes.
    :param out_path: Optional path to save the rendered figure to disk.
    :param extra_info: Whether to render extra information below camera view.
    """
    ann_record = nusc.get('sample_annotation', anntoken)
    sample_record = nusc.get('sample', ann_record['sample_token'])
    assert 'LIDAR_TOP' in sample_record['data'].keys(), 'Error: No LIDAR_TOP in data, unable to render.'

    # Figure out which camera the object is fully visible in (this may return nothing).
    boxes, cam = [], []
    cams = [key for key in sample_record['data'].keys() if 'CAM' in key]
    all_bboxes = []
    select_cams = []
    for cam in cams:
        _, boxes, _ = nusc.get_sample_data(sample_record['data'][cam], box_vis_level=box_vis_level,
                                           selected_anntokens=[anntoken])
        if len(boxes) > 0:
            all_bboxes.append(boxes)
            select_cams.append(cam)
            # We found an image that matches. Let's abort.
    # assert len(boxes) > 0, 'Error: Could not find image where annotation is visible. ' \
    #                      'Try using e.g. BoxVisibility.ANY.'
    # assert len(boxes) < 2, 'Error: Found multiple annotations. Something is wrong!'

    num_cam = len(all_bboxes)

    fig, axes = plt.subplots(1, num_cam + 1, figsize=(18, 9))
    select_cams = [sample_record['data'][cam] for cam in select_cams]
    print('bbox in cams:', select_cams)
    # Plot LIDAR view.
    lidar = sample_record['data']['LIDAR_TOP']
    data_path, boxes, camera_intrinsic = nusc.get_sample_data(lidar, selected_anntokens=[anntoken])
    LidarPointCloud.from_file(data_path).render_height(axes[0], view=view)
    for box in boxes:
        c = np.array(get_color(box.name)) / 255.0
        box.render(axes[0], view=view, colors=(c, c, c))
        corners = view_points(boxes[0].corners(), view, False)[:2, :]
        axes[0].set_xlim([np.min(corners[0, :]) - margin, np.max(corners[0, :]) + margin])
        axes[0].set_ylim([np.min(corners[1, :]) - margin, np.max(corners[1, :]) + margin])
        axes[0].axis('off')
        axes[0].set_aspect('equal')

    # Plot CAMERA view.
    for i in range(1, num_cam + 1):
        cam = select_cams[i - 1]
        data_path, boxes, camera_intrinsic = nusc.get_sample_data(cam, selected_anntokens=[anntoken])
        im = Image.open(data_path)
        axes[i].imshow(im)
        axes[i].set_title(nusc.get('sample_data', cam)['channel'])
        axes[i].axis('off')
        axes[i].set_aspect('equal')
        for box in boxes:
            c = np.array(get_color(box.name)) / 255.0
            box.render(axes[i], view=camera_intrinsic, normalize=True, colors=(c, c, c))

        # Print extra information about the annotation below the camera view.
        axes[i].set_xlim(0, im.size[0])
        axes[i].set_ylim(im.size[1], 0)

    if extra_info:
        rcParams['font.family'] = 'monospace'

        w, l, h = ann_record['size']
        category = ann_record['category_name']
        lidar_points = ann_record['num_lidar_pts']
        radar_points = ann_record['num_radar_pts']

        sample_data_record = nusc.get('sample_data', sample_record['data']['LIDAR_TOP'])
        pose_record = nusc.get('ego_pose', sample_data_record['ego_pose_token'])
        dist = np.linalg.norm(np.array(pose_record['translation']) - np.array(ann_record['translation']))

        information = ' \n'.join(['category: {}'.format(category),
                                  '',
                                  '# lidar points: {0:>4}'.format(lidar_points),
                                  '# radar points: {0:>4}'.format(radar_points),
                                  '',
                                  'distance: {:>7.3f}m'.format(dist),
                                  '',
                                  'width:  {:>7.3f}m'.format(w),
                                  'length: {:>7.3f}m'.format(l),
                                  'height: {:>7.3f}m'.format(h)])

        plt.annotate(information, (0, 0), (0, -20), xycoords='axes fraction', textcoords='offset points', va='top')

    if out_path is not None:
        plt.savefig(out_path)


def get_sample_data(sample_data_token: str,
                    box_vis_level: BoxVisibility = BoxVisibility.ANY,
                    selected_anntokens=None,
                    use_flat_vehicle_coordinates: bool = False):
    """
    Returns the data path as well as all annotations related to that sample_data.
    Note that the boxes are transformed into the current sensor's coordinate frame.
    :param sample_data_token: Sample_data token.
    :param box_vis_level: If sample_data is an image, this sets required visibility for boxes.
    :param selected_anntokens: If provided only return the selected annotation.
    :param use_flat_vehicle_coordinates: Instead of the current sensor's coordinate frame, use ego frame which is
                                         aligned to z-plane in the world.
    :return: (data_path, boxes, camera_intrinsic <np.array: 3, 3>)
    """

    # Retrieve sensor & pose records
    sd_record = nusc.get('sample_data', sample_data_token)
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    sensor_record = nusc.get('sensor', cs_record['sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    data_path = nusc.get_sample_data_path(sample_data_token)

    if sensor_record['modality'] == 'camera':
        cam_intrinsic = np.array(cs_record['camera_intrinsic'])
        imsize = (sd_record['width'], sd_record['height'])
    else:
        cam_intrinsic = None
        imsize = None

    # Retrieve all sample annotations and map to sensor coordinate system.
    if selected_anntokens is not None:
        boxes = list(map(nusc.get_box, selected_anntokens))
    else:
        boxes = nusc.get_boxes(sample_data_token)

    # Make list of Box objects including coord system transforms.
    box_list = []
    for box in boxes:
        if use_flat_vehicle_coordinates:
            # Move box to ego vehicle coord system parallel to world z plane.
            yaw = Quaternion(pose_record['rotation']).yaw_pitch_roll[0]
            box.translate(-np.array(pose_record['translation']))
            box.rotate(Quaternion(scalar=np.cos(yaw / 2), vector=[0, 0, np.sin(yaw / 2)]).inverse)
        else:
            # Move box to ego vehicle coord system.
            box.translate(-np.array(pose_record['translation']))
            box.rotate(Quaternion(pose_record['rotation']).inverse)

            #  Move box to sensor coord system.
            box.translate(-np.array(cs_record['translation']))
            box.rotate(Quaternion(cs_record['rotation']).inverse)

        if sensor_record['modality'] == 'camera' and not \
                box_in_image(box, cam_intrinsic, imsize, vis_level=box_vis_level):
            continue

        box_list.append(box)

    return data_path, box_list, cam_intrinsic


def get_predicted_data(sample_data_token: str,
                       box_vis_level: BoxVisibility = BoxVisibility.ANY,
                       selected_anntokens=None,
                       use_flat_vehicle_coordinates: bool = False,
                       pred_anns=None
                       ):
    """
    Returns the data path as well as all annotations related to that sample_data.
    Note that the boxes are transformed into the current sensor's coordinate frame.
    :param sample_data_token: Sample_data token.
    :param box_vis_level: If sample_data is an image, this sets required visibility for boxes.
    :param selected_anntokens: If provided only return the selected annotation.
    :param use_flat_vehicle_coordinates: Instead of the current sensor's coordinate frame, use ego frame which is
                                         aligned to z-plane in the world.
    :return: (data_path, boxes, camera_intrinsic <np.array: 3, 3>)
    """

    # Retrieve sensor & pose records
    sd_record = nusc.get('sample_data', sample_data_token)
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    sensor_record = nusc.get('sensor', cs_record['sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    data_path = nusc.get_sample_data_path(sample_data_token)

    if sensor_record['modality'] == 'camera':
        cam_intrinsic = np.array(cs_record['camera_intrinsic'])
        imsize = (sd_record['width'], sd_record['height'])
    else:
        cam_intrinsic = None
        imsize = None

    # Retrieve all sample annotations and map to sensor coordinate system.
    # if selected_anntokens is not None:
    #    boxes = list(map(nusc.get_box, selected_anntokens))
    # else:
    #    boxes = nusc.get_boxes(sample_data_token)
    boxes = pred_anns
    # Make list of Box objects including coord system transforms.
    box_list = []
    for box in boxes:
        if use_flat_vehicle_coordinates:
            # Move box to ego vehicle coord system parallel to world z plane.
            yaw = Quaternion(pose_record['rotation']).yaw_pitch_roll[0]
            box.translate(-np.array(pose_record['translation']))
            box.rotate(Quaternion(scalar=np.cos(yaw / 2), vector=[0, 0, np.sin(yaw / 2)]).inverse)
        else:
            # Move box to ego vehicle coord system.
            box.translate(-np.array(pose_record['translation']))
            box.rotate(Quaternion(pose_record['rotation']).inverse)

            #  Move box to sensor coord system.
            box.translate(-np.array(cs_record['translation']))
            box.rotate(Quaternion(cs_record['rotation']).inverse)

        if sensor_record['modality'] == 'camera' and not \
                box_in_image(box, cam_intrinsic, imsize, vis_level=box_vis_level):
            continue
        box_list.append(box)

    return data_path, box_list, cam_intrinsic


def lidar_render(sample_token, data, out_path=None, out_name=None, traj_use_perstep_offset=True,
                 plan_data_b=None):
    bbox_gt_list = []
    bbox_pred_list = []
    sample_rec = nusc.get('sample', sample_token)
    anns = sample_rec['anns']
    sd_record = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    for ann in anns:
        content = nusc.get('sample_annotation', ann)
        gt_fut_trajs, gt_fut_masks = get_gt_fut_trajs(
            nusc=nusc, anno=content, cs_record=cs_record, 
            pose_record=pose_record, fut_ts=6
        )
        try:
            bbox_gt_list.append(CustomDetectionBox(
                sample_token=content['sample_token'],
                translation=tuple(content['translation']),
                size=tuple(content['size']),
                rotation=tuple(content['rotation']),
                velocity=nusc.box_velocity(content['token'])[:2],
                fut_trajs=tuple(gt_fut_trajs),
                ego_translation=(0.0, 0.0, 0.0) if 'ego_translation' not in content
                else tuple(content['ego_translation']),
                num_pts=-1 if 'num_pts' not in content else int(content['num_pts']),
                detection_name=category_to_detection_name(content['category_name']),
                detection_score=-1.0 if 'detection_score' not in content else float(content['detection_score']),
                attribute_name=''))
        except:
            pass

    bbox_anns = data['results'][sample_token]
    for content in bbox_anns:
        bbox_pred_list.append(CustomDetectionBox(
            sample_token=content['sample_token'],
            translation=tuple(content['translation']),
            size=tuple(content['size']),
            rotation=tuple(content['rotation']),
            velocity=tuple(content['velocity']),
            fut_trajs=tuple(content['fut_traj']),
            ego_translation=(0.0, 0.0, 0.0) if 'ego_translation' not in content
            else tuple(content['ego_translation']),
            num_pts=-1 if 'num_pts' not in content else int(content['num_pts']),
            detection_name=content['detection_name'],
            detection_score=-1.0 if 'detection_score' not in content else float(content['detection_score']),
            attribute_name=content['attribute_name']))

    gt_annotations = EvalBoxes()
    pred_annotations = EvalBoxes()
    gt_annotations.add_boxes(sample_token, bbox_gt_list)
    pred_annotations.add_boxes(sample_token, bbox_pred_list)

    # print('green is ground truth')
    # print('blue is the predited result')
    return visualize_sample(
        nusc, sample_token, gt_annotations, pred_annotations,
        savepath=out_path, traj_use_perstep_offset=traj_use_perstep_offset,
        pred_data=data, plan_data_b=plan_data_b
    )


def get_color(category_name: str):
    """
    Provides the default colors based on the category names.
    This method works for the general nuScenes categories, as well as the nuScenes detection categories.
    """
    a = ['noise', 'animal', 'human.pedestrian.adult', 'human.pedestrian.child', 'human.pedestrian.construction_worker',
     'human.pedestrian.personal_mobility', 'human.pedestrian.police_officer', 'human.pedestrian.stroller',
     'human.pedestrian.wheelchair', 'movable_object.barrier', 'movable_object.debris',
     'movable_object.pushable_pullable', 'movable_object.trafficcone', 'static_object.bicycle_rack', 'vehicle.bicycle',
     'vehicle.bus.bendy', 'vehicle.bus.rigid', 'vehicle.car', 'vehicle.construction', 'vehicle.emergency.ambulance',
     'vehicle.emergency.police', 'vehicle.motorcycle', 'vehicle.trailer', 'vehicle.truck', 'flat.driveable_surface',
     'flat.other', 'flat.sidewalk', 'flat.terrain', 'static.manmade', 'static.other', 'static.vegetation',
     'vehicle.ego']
    class_names = [
        'car', 'truck', 'construction_vehicle', 'bus', 'trailer', 'barrier',
        'motorcycle', 'bicycle', 'pedestrian', 'traffic_cone'
    ]
    #print(category_name)
    if category_name == 'bicycle':
        return nusc.colormap['vehicle.bicycle']
    elif category_name == 'construction_vehicle':
        return nusc.colormap['vehicle.construction']
    elif category_name == 'traffic_cone':
        return nusc.colormap['movable_object.trafficcone']

    for key in nusc.colormap.keys():
        if category_name in key:
            return nusc.colormap[key]
    return [0, 0, 0]

# TODO: whether to rotate traj
def boxes_to_sensor(boxes: List[EvalBox], pose_record: Dict, cs_record: Dict):
    """
    Map boxes from global coordinates to the vehicle's sensor coordinate system.
    :param boxes: The boxes in global coordinates.
    :param pose_record: The pose record of the vehicle at the current timestamp.
    :param cs_record: The calibrated sensor record of the sensor.
    :return: The transformed boxes.
    """
    boxes_out = []
    for box in boxes:
        # Create Box instance.
        box = CustomNuscenesBox(
            box.translation, box.size, Quaternion(box.rotation), box.fut_trajs, name=box.detection_name
        )
        # Move box to ego vehicle coord system.
        box.translate(-np.array(pose_record['translation']))
        box.rotate(Quaternion(pose_record['rotation']).inverse)
        # Move box to sensor coord system.
        box.translate(-np.array(cs_record['translation']))
        box.rotate(Quaternion(cs_record['rotation']).inverse)

        boxes_out.append(box)

    return boxes_out


def get_gt_fut_trajs(nusc: NuScenes,
                     anno,
                     cs_record,
                     pose_record,
                     fut_ts) -> None:
    """
    Visualizes a sample from BEV with annotations and detection results.
    :param nusc: NuScenes object.
    """
    box = Box(anno['translation'], anno['size'], Quaternion(anno['rotation']))
    # Move box to ego vehicle coord system.
    box.translate(-np.array(pose_record['translation']))
    box.rotate(Quaternion(pose_record['rotation']).inverse)
    #  Move box to sensor coord system.
    box.translate(-np.array(cs_record['translation']))
    box.rotate(Quaternion(cs_record['rotation']).inverse)
    
    # get future trajectory coords for each box
    gt_fut_trajs = np.zeros((fut_ts, 2))  # [fut_ts*2]
    gt_fut_masks = np.zeros((fut_ts))  # [fut_ts]
    gt_fut_trajs[:] = box.center[:2]
    cur_box = box
    cur_anno = anno
    for i in range(fut_ts):
        if cur_anno['next'] != '':
            anno_next = nusc.get('sample_annotation', cur_anno['next'])
            box_next = Box(
                anno_next['translation'], anno_next['size'], Quaternion(anno_next['rotation'])
            )
            # Move box to ego vehicle coord system.
            box_next.translate(-np.array(pose_record['translation']))
            box_next.rotate(Quaternion(pose_record['rotation']).inverse)
            #  Move box to sensor coord system.
            box_next.translate(-np.array(cs_record['translation']))
            box_next.rotate(Quaternion(cs_record['rotation']).inverse)
            # gt_fut_trajs[i] = box_next.center[:2]
            gt_fut_trajs[i] = box_next.center[:2] - cur_box.center[:2]
            gt_fut_masks[i] = 1
            cur_anno = anno_next
            cur_box = box_next
        else:
            # gt_fut_trajs[i:] = gt_fut_trajs[i-1]
            gt_fut_trajs[i:] = 0
            break         

    return gt_fut_trajs.reshape(-1).tolist(), gt_fut_masks.reshape(-1).tolist()

def get_gt_vec_maps(
    sample_token,
    data_root='data/nuscenes/',
    pc_range=[-15.0, -30.0, -4.0, 15.0, 30.0, 4.0],
    padding_value=-10000,
    map_classes=['divider', 'ped_crossing', 'boundary'],
    map_fixed_ptsnum_per_line=20
) -> None:
    """
    Get gt vec map for a given sample.
    """
    sample_rec = nusc.get('sample', sample_token)
    sd_record = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])
    lidar2ego_translation = cs_record['translation'],
    lidar2ego_rotation = cs_record['rotation'],
    ego2global_translation = pose_record['translation'],
    ego2global_rotation = pose_record['rotation'],
    map_location = nusc.get('log', nusc.get('scene', sample_rec['scene_token'])['log_token'])['location']

    lidar2ego = np.eye(4)
    lidar2ego[:3,:3] = Quaternion(cs_record['rotation']).rotation_matrix
    lidar2ego[:3, 3] = cs_record['translation']
    ego2global = np.eye(4)
    ego2global[:3,:3] = Quaternion(pose_record['rotation']).rotation_matrix
    ego2global[:3, 3] = pose_record['translation']
    lidar2global = ego2global @ lidar2ego
    lidar2global_translation = list(lidar2global[:3,3])
    lidar2global_rotation = list(Quaternion(matrix=lidar2global).q)
    patch_h = pc_range[4]-pc_range[1]
    patch_w = pc_range[3]-pc_range[0]
    patch_size = (patch_h, patch_w)

    vector_map = VectorizedLocalMap(data_root, patch_size=patch_size,
                                    map_classes=map_classes, 
                                    fixed_ptsnum_per_line=map_fixed_ptsnum_per_line,
                                    padding_value=padding_value)


    anns_results = vector_map.gen_vectorized_samples(
        map_location, lidar2global_translation, lidar2global_rotation
    )
    
    '''
    anns_results, type: dict
        'gt_vecs_pts_loc': list[num_vecs], vec with num_points*2 coordinates
        'gt_vecs_pts_num': list[num_vecs], vec with num_points
        'gt_vecs_label': list[num_vecs], vec with cls index
    '''
    gt_vecs_label = to_tensor(anns_results['gt_vecs_label'])
    if isinstance(anns_results['gt_vecs_pts_loc'], LiDARInstanceLines):
        gt_vecs_pts_loc = anns_results['gt_vecs_pts_loc']
    else:
        gt_vecs_pts_loc = to_tensor(anns_results['gt_vecs_pts_loc'])
        try:
            gt_vecs_pts_loc = gt_vecs_pts_loc.flatten(1).to(dtype=torch.float32)
        except:
            gt_vecs_pts_loc = gt_vecs_pts_loc
    
    return gt_vecs_pts_loc, gt_vecs_label


def visualize_sample(nusc: NuScenes,
                     sample_token: str,
                     gt_boxes: EvalBoxes,
                     pred_boxes: EvalBoxes,
                     nsweeps: int = 1,
                     conf_th: float = 0.4,
                     pc_range: list = [-30.0, -30.0, -4.0, 30.0, 30.0, 4.0],
                     verbose: bool = True,
                     savepath: str = None,
                     traj_use_perstep_offset: bool = True,
                     data_root='data/nuscenes/',
                     map_pc_range: list = [-15.0, -30.0, -4.0, 15.0, 30.0, 4.0],
                     padding_value=-10000,
                     map_classes=['divider', 'ped_crossing', 'boundary'],
                     map_fixed_ptsnum_per_line=20,
                     gt_format=['fixed_num_pts'],
                     colors_plt = ['cornflowerblue', 'royalblue', 'slategrey'],
                     pred_data = None,
                     plan_data_b = None) -> None:
    """
    Visualizes a sample from BEV with annotations and detection results.
    :param nusc: NuScenes object.
    :param sample_token: The nuScenes sample token.
    :param gt_boxes: Ground truth boxes grouped by sample.
    :param pred_boxes: Prediction grouped by sample.
    :param nsweeps: Number of sweeps used for lidar visualization.
    :param conf_th: The confidence threshold used to filter negatives.
    :param eval_range: Range in meters beyond which boxes are ignored.
    :param verbose: Whether to print to stdout.
    :param savepath: If given, saves the the rendering here instead of displaying.
    """
    # Retrieve sensor & pose records.
    sample_rec = nusc.get('sample', sample_token)
    sd_record = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
    cs_record = nusc.get('calibrated_sensor', sd_record['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_record['ego_pose_token'])

    # Get boxes.
    boxes_gt_global = gt_boxes[sample_token]
    boxes_est_global = pred_boxes[sample_token]
    # Map GT boxes to lidar.
    boxes_gt = boxes_to_sensor(boxes_gt_global, pose_record, cs_record)
    # Map EST boxes to lidar.
    boxes_est = boxes_to_sensor(boxes_est_global, pose_record, cs_record)

    # Add scores to EST boxes.
    for box_est, box_est_global in zip(boxes_est, boxes_est_global):
        box_est.score = box_est_global.detection_score

    # Init axes.
    fig, axes = _get_bev_canvas(figsize=(4, 4))
    axes.set_xlim(xmin=-30, xmax=30)
    axes.set_ylim(ymin=-30, ymax=30)

    # Range filters.
    box_x_min, box_x_max = pc_range[0], pc_range[3]
    box_y_min, box_y_max = pc_range[1], pc_range[4]
    box_z_min, box_z_max = pc_range[2], pc_range[5]
    map_x_min, map_x_max = map_pc_range[0], map_pc_range[3]
    map_y_min, map_y_max = map_pc_range[1], map_pc_range[4]

    # Show Pred Map
    result_dic = pred_data['map_results'][sample_token]['vectors']

    for vector in result_dic:
        if vector['confidence_level'] < 0.6:
            continue
        pred_pts_3d = np.asarray(vector['pts'])
        if pred_pts_3d.ndim != 2 or pred_pts_3d.shape[0] < 2:
            continue
        # Keep only points inside map_pc_range in BEV.
        in_range = (
            (pred_pts_3d[:, 0] >= map_x_min) & (pred_pts_3d[:, 0] <= map_x_max) &
            (pred_pts_3d[:, 1] >= map_y_min) & (pred_pts_3d[:, 1] <= map_y_max)
        )
        pred_pts_3d = pred_pts_3d[in_range]
        if pred_pts_3d.shape[0] < 2:
            continue
        pred_label_3d = vector['type']
        pts_x = pred_pts_3d[:, 0]
        pts_y = pred_pts_3d[:, 1]

        axes.plot(pts_x, pts_y, color=colors_plt[pred_label_3d],linewidth=1,alpha=0.8,zorder=-1)
        axes.scatter(pts_x, pts_y, color=colors_plt[pred_label_3d],s=1,alpha=0.8,zorder=-1)  

    # ignore_list = ['barrier', 'motorcycle', 'bicycle', 'traffic_cone']
    ignore_list = ['barrier', 'bicycle', 'traffic_cone']

    # Show Pred boxes.
    for i, box in enumerate(boxes_est):
        if box.name in ignore_list:
            continue
        # Show only predictions with a high score.
        assert not np.isnan(box.score), 'Error: Box score cannot be NaN!'
        center_x, center_y, center_z = box.center[0], box.center[1], box.center[2]
        if box.score < conf_th:
            continue
        if center_x < box_x_min or center_x > box_x_max:
            continue
        if center_y < box_y_min or center_y > box_y_max:
            continue
        if center_z < box_z_min or center_z > box_z_max:
            continue
        box.render(axes, view=np.eye(4), colors=('tomato', 'tomato', 'tomato'), linewidth=1, box_idx=None)
        # if box.name in ['pedestrian']:
        #     continue
        if traj_use_perstep_offset:
            mode_idx = [0, 1, 2, 3, 4, 5]
            box.render_fut_trajs_grad_color(axes, linewidth=1, mode_idx=mode_idx, fut_ts=6, cmap='autumn')
        else:
            box.render_fut_trajs_coords(axes, color='tomato', linewidth=1)

    # Show Planning (always draw A; draw B if provided for this sample).
    def _draw_one_plan(plan_item, box_color, cmap_name):
        axes.plot([-0.9, -0.9], [-2, 2], color=box_color, linewidth=1, alpha=0.8)
        axes.plot([-0.9, 0.9], [2, 2], color=box_color, linewidth=1, alpha=0.8)
        axes.plot([0.9, 0.9], [2, -2], color=box_color, linewidth=1, alpha=0.8)
        axes.plot([0.9, -0.9], [-2, -2], color=box_color, linewidth=1, alpha=0.8)
        axes.plot([0.0, 0.0], [0.0, 2], color=box_color, linewidth=1, alpha=0.8)

        plan_cmd = np.argmax(plan_item[1][0, 0, 0])
        plan_traj = plan_item[0][plan_cmd]
        plan_traj[abs(plan_traj) < 0.01] = 0.0
        plan_traj = plan_traj.cumsum(axis=0)
        plan_traj = np.concatenate((np.zeros((1, plan_traj.shape[1])), plan_traj), axis=0)
        plan_traj = np.stack((plan_traj[:-1], plan_traj[1:]), axis=1)

        plan_vecs = None
        for i in range(plan_traj.shape[0]):
            plan_vec_i = plan_traj[i]
            x_linspace = np.linspace(plan_vec_i[0, 0], plan_vec_i[1, 0], 51)
            y_linspace = np.linspace(plan_vec_i[0, 1], plan_vec_i[1, 1], 51)
            xy = np.stack((x_linspace, y_linspace), axis=1)
            xy = np.stack((xy[:-1], xy[1:]), axis=1)
            if plan_vecs is None:
                plan_vecs = xy
            else:
                plan_vecs = np.concatenate((plan_vecs, xy), axis=0)

        y = np.sin(np.linspace(1/2*np.pi, 3/2*np.pi, 301))
        colors = color_map(y[:-1], cmap_name)
        line_segments = LineCollection(plan_vecs, colors=colors, linewidths=1, linestyles='solid', cmap=cmap_name)
        axes.add_collection(line_segments)

    plan_item_a = get_plan_result(pred_data, sample_token)
    if plan_item_a is not None:
        _draw_one_plan(plan_item_a, box_color='mediumseagreen', cmap_name='winter')
    plan_item_b = get_plan_result(plan_data_b, sample_token)
    if plan_item_b is not None:
        _draw_one_plan(plan_item_b, box_color='darkorange', cmap_name='autumn')

    axes.axes.xaxis.set_ticks([])
    axes.axes.yaxis.set_ticks([])
    axes.axis('off')
    fig.set_tight_layout(True)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    bev_img = fig_to_bgr(fig)

    if savepath is not None:
        plt.savefig(savepath+'/bev_pred.png', bbox_inches='tight', dpi=200)
    return bev_img


def obtain_sensor2top(nusc,
                      sensor_token,
                      l2e_t,
                      l2e_r_mat,
                      e2g_t,
                      e2g_r_mat,
                      sensor_type='lidar'):
    """Obtain the info with RT matric from general sensor to Top LiDAR.

    Args:
        nusc (class): Dataset class in the nuScenes dataset.
        sensor_token (str): Sample data token corresponding to the
            specific sensor type.
        l2e_t (np.ndarray): Translation from lidar to ego in shape (1, 3).
        l2e_r_mat (np.ndarray): Rotation matrix from lidar to ego
            in shape (3, 3).
        e2g_t (np.ndarray): Translation from ego to global in shape (1, 3).
        e2g_r_mat (np.ndarray): Rotation matrix from ego to global
            in shape (3, 3).
        sensor_type (str): Sensor to calibrate. Default: 'lidar'.

    Returns:
        sweep (dict): Sweep information after transformation.
    """
    sd_rec = nusc.get('sample_data', sensor_token)
    cs_record = nusc.get('calibrated_sensor',
                         sd_rec['calibrated_sensor_token'])
    pose_record = nusc.get('ego_pose', sd_rec['ego_pose_token'])
    data_path = str(nusc.get_sample_data_path(sd_rec['token']))
    if os.getcwd() in data_path:  # path from lyftdataset is absolute path
        data_path = data_path.split(f'{os.getcwd()}/')[-1]  # relative path
    sweep = {
        'data_path': data_path,
        'type': sensor_type,
        'sample_data_token': sd_rec['token'],
        'sensor2ego_translation': cs_record['translation'],
        'sensor2ego_rotation': cs_record['rotation'],
        'ego2global_translation': pose_record['translation'],
        'ego2global_rotation': pose_record['rotation'],
        'timestamp': sd_rec['timestamp']
    }

    l2e_r_s = sweep['sensor2ego_rotation']
    l2e_t_s = sweep['sensor2ego_translation']
    e2g_r_s = sweep['ego2global_rotation']
    e2g_t_s = sweep['ego2global_translation']

    # obtain the RT from sensor to Top LiDAR
    # sweep->ego->global->ego'->lidar
    l2e_r_s_mat = Quaternion(l2e_r_s).rotation_matrix
    e2g_r_s_mat = Quaternion(e2g_r_s).rotation_matrix
    R = (l2e_r_s_mat.T @ e2g_r_s_mat.T) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T = (l2e_t_s @ e2g_r_s_mat.T + e2g_t_s) @ (
        np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T)
    T -= e2g_t @ (np.linalg.inv(e2g_r_mat).T @ np.linalg.inv(l2e_r_mat).T
                  ) + l2e_t @ np.linalg.inv(l2e_r_mat).T
    sensor2lidar_rotation = R.T  # points @ R.T + T
    sensor2lidar_translation = T

    return sensor2lidar_rotation, sensor2lidar_translation


def get_global_lidar_pose(sample_rec, nusc):
    lidar_sample_data = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
    ego_pose = nusc.get('ego_pose', lidar_sample_data['ego_pose_token'])
    calibrated_sensor = nusc.get('calibrated_sensor', lidar_sample_data['calibrated_sensor_token'])
    global_from_ego = transform_matrix(
        ego_pose['translation'], Quaternion(ego_pose['rotation']), inverse=False
    )
    ego_from_sensor = transform_matrix(
        calibrated_sensor['translation'], Quaternion(calibrated_sensor['rotation']), inverse=False
    )
    return global_from_ego.dot(ego_from_sensor)


def get_gt_ego_traj_in_lidar(nusc, sample_token, fut_ts=6):
    sample_rec = nusc.get('sample', sample_token)
    lidar_sd_record = nusc.get('sample_data', sample_rec['data']['LIDAR_TOP'])
    lidar_cs_record = nusc.get('calibrated_sensor', lidar_sd_record['calibrated_sensor_token'])
    lidar_pose_record = nusc.get('ego_pose', lidar_sd_record['ego_pose_token'])

    gt_ego_points = np.zeros((fut_ts + 1, 3), dtype=np.float32)
    gt_valid = np.zeros((fut_ts + 1,), dtype=np.float32)
    sample_cur = sample_rec

    for i in range(fut_ts + 1):
        pose_mat = get_global_lidar_pose(sample_cur, nusc)
        gt_ego_points[i] = pose_mat[:3, 3]
        gt_valid[i] = 1.0
        if sample_cur['next'] == '':
            if i < fut_ts:
                gt_ego_points[i + 1:] = gt_ego_points[i]
            break
        sample_cur = nusc.get('sample', sample_cur['next'])

    gt_ego_points = gt_ego_points - np.asarray(lidar_pose_record['translation'], dtype=np.float32)
    rot_mat = Quaternion(lidar_pose_record['rotation']).inverse.rotation_matrix
    gt_ego_points = np.dot(rot_mat, gt_ego_points.T).T
    gt_ego_points = gt_ego_points - np.asarray(lidar_cs_record['translation'], dtype=np.float32)
    rot_mat = Quaternion(lidar_cs_record['rotation']).inverse.rotation_matrix
    gt_ego_points = np.dot(rot_mat, gt_ego_points.T).T

    valid_count = max(2, int(gt_valid.sum()))
    return gt_ego_points[:valid_count, :2]


def project_lidar_traj_to_cam(traj_xy, lidar2img_rt, z=-1.0, start_x=0.3):
    if traj_xy is None or len(traj_xy) == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)

    traj_xyz1 = np.concatenate((
        np.asarray(traj_xy, dtype=np.float32),
        z * np.ones((len(traj_xy), 1), dtype=np.float32),
        np.ones((len(traj_xy), 1), dtype=np.float32),
    ), axis=1)
    traj_xyz1[0, 0] = start_x
    traj_xyz1[0, 2] = z
    traj_xyz1[0, 3] = 1.0

    proj = lidar2img_rt @ traj_xyz1.T
    valid = proj[2, :] > 1e-5
    proj[:2, :] = proj[:2, :] / np.maximum(proj[2:3, :], np.ones_like(proj[2:3, :]) * 1e-5)
    return proj[:2, :].T.astype(np.float32), valid


def draw_dashed_line_cv2(
        img,
        p1,
        p2,
        color,
        thickness=2,
        dash_len=14,
        gap_len=10,
        lineType=cv2.LINE_AA):
    p1 = np.asarray(p1, dtype=np.float32)
    p2 = np.asarray(p2, dtype=np.float32)
    vec = p2 - p1
    dist = float(np.linalg.norm(vec))
    if dist < 1.0:
        return

    direction = vec / dist
    stride = dash_len + gap_len
    start = 0.0
    while start < dist:
        end = min(start + dash_len, dist)
        q1 = p1 + direction * start
        q2 = p1 + direction * end
        cv2.line(
            img,
            (int(round(q1[0])), int(round(q1[1]))),
            (int(round(q2[0])), int(round(q2[1]))),
            color,
            thickness=thickness,
            lineType=lineType,
        )
        start += stride


def draw_gt_ego_traj_cam(img, traj_xy, lidar2img_rt):
    traj_img, valid = project_lidar_traj_to_cam(traj_xy, lidar2img_rt)
    if traj_img.shape[0] < 2:
        return

    outline_color = (0, 0, 0)
    gt_color = (245, 245, 245)
    marker_fill = (180, 240, 255)
    valid_indices = np.where(valid)[0]
    if valid_indices.size >= 2:
        start_idx = valid_indices[0]
        end_idx = valid_indices[-1]
        traj_img = traj_img[start_idx:end_idx + 1]
    if traj_img.shape[0] < 2:
        return

    for i in range(traj_img.shape[0] - 1):
        p1 = traj_img[i]
        p2 = traj_img[i + 1]
        draw_dashed_line_cv2(img, p1, p2, outline_color, thickness=5, dash_len=14, gap_len=10)
        draw_dashed_line_cv2(img, p1, p2, gt_color, thickness=2, dash_len=14, gap_len=10)

    for pt in traj_img[1:-1]:
        center = (int(round(pt[0])), int(round(pt[1])))
        cv2.circle(img, center, 5, outline_color, thickness=-1, lineType=cv2.LINE_AA)
        cv2.circle(img, center, 3, marker_fill, thickness=-1, lineType=cv2.LINE_AA)

    end_pt = traj_img[-1]
    end_center = (int(round(end_pt[0])), int(round(end_pt[1])))
    cross_half = 7
    cv2.line(
        img,
        (end_center[0] - cross_half, end_center[1] - cross_half),
        (end_center[0] + cross_half, end_center[1] + cross_half),
        outline_color,
        thickness=5,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        img,
        (end_center[0] - cross_half, end_center[1] + cross_half),
        (end_center[0] + cross_half, end_center[1] - cross_half),
        outline_color,
        thickness=5,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        img,
        (end_center[0] - cross_half, end_center[1] - cross_half),
        (end_center[0] + cross_half, end_center[1] + cross_half),
        gt_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    cv2.line(
        img,
        (end_center[0] - cross_half, end_center[1] + cross_half),
        (end_center[0] + cross_half, end_center[1] - cross_half),
        gt_color,
        thickness=2,
        lineType=cv2.LINE_AA,
    )


def draw_cam_plan_legend(img):
    pred_color = tuple(int(c) for c in cv2.applyColorMap(
        np.array([[180]], dtype=np.uint8), cv2.COLORMAP_WINTER
    )[0, 0].tolist())
    x0, y0 = 20, 62
    x1 = x0 + 52
    cv2.line(img, (x0, y0), (x1, y0), pred_color, thickness=3, lineType=cv2.LINE_AA)
    cv2.putText(img, 'Pred', (x1 + 8, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)

    y1 = y0 + 24
    draw_dashed_line_cv2(img, (x0, y1), (x1, y1), (0, 0, 0), thickness=5, dash_len=10, gap_len=7)
    draw_dashed_line_cv2(img, (x0, y1), (x1, y1), (245, 245, 245), thickness=2, dash_len=10, gap_len=7)
    cv2.circle(img, (x0 + 26, y1), 4, (0, 0, 0), thickness=-1, lineType=cv2.LINE_AA)
    cv2.circle(img, (x0 + 26, y1), 2, (180, 240, 255), thickness=-1, lineType=cv2.LINE_AA)
    cv2.putText(img, 'GT', (x1 + 8, y1 + 5), cv2.FONT_HERSHEY_SIMPLEX,
                0.45, (255, 255, 255), 1, cv2.LINE_AA)

def render_sample_data(
        sample_toekn: str,
        with_anns: bool = True,
        box_vis_level: BoxVisibility = BoxVisibility.ANY,
        axes_limit: float = 40,
        ax=None,
        nsweeps: int = 1,
        out_path: str = None,
        out_name: str = None,
        underlay_map: bool = True,
        use_flat_vehicle_coordinates: bool = True,
        show_lidarseg: bool = False,
        show_lidarseg_legend: bool = False,
        filter_lidarseg_labels=None,
        lidarseg_preds_bin_path: str = None,
        verbose: bool = True,
        show_panoptic: bool = False,
        pred_data=None,
        traj_use_perstep_offset: bool = True,
        plan_data_b=None
      ) -> None:
    """
    Render sample data onto axis.
    :param sample_data_token: Sample_data token.
    :param with_anns: Whether to draw box annotations.
    :param box_vis_level: If sample_data is an image, this sets required visibility for boxes.
    :param axes_limit: Axes limit for lidar and radar (measured in meters).
    :param ax: Axes onto which to render.
    :param nsweeps: Number of sweeps for lidar and radar.
    :param out_path: Optional path to save the rendered figure to disk.
    :param underlay_map: When set to true, lidar data is plotted onto the map. This can be slow.
    :param use_flat_vehicle_coordinates: Instead of the current sensor's coordinate frame, use ego frame which is
        aligned to z-plane in the world. Note: Previously this method did not use flat vehicle coordinates, which
        can lead to small errors when the vertical axis of the global frame and lidar are not aligned. The new
        setting is more correct and rotates the plot by ~90 degrees.
    :param show_lidarseg: When set to True, the lidar data is colored with the segmentation labels. When set
        to False, the colors of the lidar data represent the distance from the center of the ego vehicle.
    :param show_lidarseg_legend: Whether to display the legend for the lidarseg labels in the frame.
    :param filter_lidarseg_labels: Only show lidar points which belong to the given list of classes. If None
        or the list is empty, all classes will be displayed.
    :param lidarseg_preds_bin_path: A path to the .bin file which contains the user's lidar segmentation
                                    predictions for the sample.
    :param verbose: Whether to display the image after it is rendered.
    :param show_panoptic: When set to True, the lidar data is colored with the panoptic labels. When set
        to False, the colors of the lidar data represent the distance from the center of the ego vehicle.
        If show_lidarseg is True, show_panoptic will be set to False.
    """
    return lidar_render(sample_toekn, pred_data, out_path=out_path,
                        out_name=out_name, traj_use_perstep_offset=traj_use_perstep_offset,
                        plan_data_b=plan_data_b)


def parse_args():
    parser = argparse.ArgumentParser(description='Visualize VAD predictions')
    parser.add_argument('--result-path', help='inference result file path')
    parser.add_argument('--result-path-b', default=None,
                        help='optional second result file; use planning from B only')
    parser.add_argument('--save-path', help='the dir to save visualization results')
    args = parser.parse_args()

    return args


if __name__ == '__main__':
    args = parse_args()
    inference_result_path = args.result_path
    inference_result_path_b = args.result_path_b
    out_path = args.save_path
    bevformer_results = mmcv.load(inference_result_path)
    bevformer_results_b = mmcv.load(inference_result_path_b) if inference_result_path_b else None
    sample_token_list = list(bevformer_results['results'].keys())

    nusc = NuScenes(version='v1.0-trainval', dataroot='./data/nuscenes', verbose=True)
    
    imgs = []
    fourcc = cv2.VideoWriter_fourcc('m', 'p', '4', 'v')
    video_path = osp.join(out_path, 'vis.mp4')
    left_size = (2133, 800)
    right_size = (800, 800)
    video_size = (left_size[0] + right_size[0], left_size[1])
    video = cv2.VideoWriter(video_path, fourcc, 8, video_size, True)
    idx = 0
    for id in tqdm(range(len(sample_token_list))):
        mmcv.mkdir_or_exist(out_path)
        plan_data_b = bevformer_results_b if bevformer_results_b is not None else None
        pred_img = render_sample_data(sample_token_list[id],
                                      pred_data=bevformer_results,
                                      out_path=None,
                                      plan_data_b=plan_data_b)

        sample_token = sample_token_list[id]
        sample = nusc.get('sample', sample_token)
        # sample = data['results'][sample_token_list[0]][0]
        cams = [
            'CAM_FRONT_LEFT',
            'CAM_FRONT',
            'CAM_FRONT_RIGHT',
            'CAM_BACK_LEFT',
            'CAM_BACK',
            'CAM_BACK_RIGHT',
        ]

        cam_imgs = []
        for cam in cams:
            sample_data_token = sample['data'][cam]
            sd_record = nusc.get('sample_data', sample_data_token)
            sensor_modality = sd_record['sensor_modality']
            if sensor_modality in ['lidar', 'radar']:
                assert False
            elif sensor_modality == 'camera':
                boxes = [Box(record['translation'], record['size'], Quaternion(record['rotation']),
                            name=record['detection_name'], token='predicted') for record in
                        bevformer_results['results'][sample_token]]
                data_path, boxes_pred, camera_intrinsic = get_predicted_data(sample_data_token,
                                                                            box_vis_level=BoxVisibility.ANY,
                                                                            pred_anns=boxes)
                # _, boxes_gt, _ = nusc.get_sample_data(sample_data_token, box_vis_level=BoxVisibility.ANY)

                cam_img = cv2.imread(data_path)
                cam_img = draw_pred_boxes_cv2(cam_img, boxes_pred, camera_intrinsic, thickness=2)

                if cam == 'CAM_FRONT':
                    lidar_sd_record =  nusc.get('sample_data', sample['data']['LIDAR_TOP'])
                    lidar_cs_record = nusc.get('calibrated_sensor', lidar_sd_record['calibrated_sensor_token'])
                    lidar_pose_record = nusc.get('ego_pose', lidar_sd_record['ego_pose_token'])
                    gt_ego_traj = get_gt_ego_traj_in_lidar(nusc, sample_token, fut_ts=6)

                    # get plan traj [x,y,z,w] quaternion, w=1
                    # we set z=-1 to get points near the ground in lidar coord system
                    l2e_r = lidar_cs_record['rotation']
                    l2e_t = lidar_cs_record['translation']
                    e2g_r = lidar_pose_record['rotation']
                    e2g_t = lidar_pose_record['translation']
                    l2e_r_mat = Quaternion(l2e_r).rotation_matrix
                    e2g_r_mat = Quaternion(e2g_r).rotation_matrix
                    s2l_r, s2l_t = obtain_sensor2top(nusc, sample_data_token, l2e_t, l2e_r_mat, e2g_t, e2g_r_mat, cam)
                    # obtain lidar to image transformation matrix
                    lidar2cam_r = np.linalg.inv(s2l_r)
                    lidar2cam_t = s2l_t @ lidar2cam_r.T
                    lidar2cam_rt = np.eye(4)
                    lidar2cam_rt[:3, :3] = lidar2cam_r.T
                    lidar2cam_rt[3, :3] = -lidar2cam_t
                    viewpad = np.eye(4)
                    viewpad[:camera_intrinsic.shape[0], :camera_intrinsic.shape[1]] = camera_intrinsic
                    lidar2img_rt = (viewpad @ lidar2cam_rt.T)

                    def _draw_cam_plan(plan_item, colormap):
                        plan_cmd_scores = plan_item[1][0, 0, 0]
                        if torch.is_tensor(plan_cmd_scores):
                            plan_cmd = int(torch.argmax(plan_cmd_scores).item())
                        else:
                            plan_cmd = int(np.argmax(plan_cmd_scores))

                        plan_traj = plan_item[0][plan_cmd]
                        if torch.is_tensor(plan_traj):
                            plan_traj = plan_traj.detach().cpu().numpy()
                        else:
                            plan_traj = np.asarray(plan_traj)
                        plan_traj = plan_traj.copy()
                        plan_traj[np.abs(plan_traj) < 0.01] = 0.0
                        plan_traj = plan_traj.cumsum(axis=0)
                        plan_traj = np.concatenate(
                            (np.zeros((1, plan_traj.shape[1]), dtype=plan_traj.dtype), plan_traj), axis=0
                        )
                        plan_traj, valid = project_lidar_traj_to_cam(plan_traj, lidar2img_rt)
                        valid_idx = np.where(valid)[0]
                        if valid_idx.size < 2:
                            return
                        plan_traj = plan_traj[valid_idx[0]:valid_idx[-1] + 1]
                        num_seg = plan_traj.shape[0] - 1
                        if num_seg > 0:
                            colors = cv2.applyColorMap(
                                np.linspace(0, 255, num_seg, dtype=np.uint8).reshape(-1, 1),
                                colormap
                            )
                            for i in range(num_seg):
                                p1 = (int(round(plan_traj[i, 0])), int(round(plan_traj[i, 1])))
                                p2 = (int(round(plan_traj[i + 1, 0])), int(round(plan_traj[i + 1, 1])))
                                color = tuple(int(c) for c in colors[i, 0].tolist())
                                cv2.line(cam_img, p1, p2, color, thickness=2, lineType=cv2.LINE_AA)

                    plan_item_a = get_plan_result(bevformer_results, sample_token)
                    if plan_item_a is not None:
                        _draw_cam_plan(plan_item_a, cv2.COLORMAP_WINTER)
                    plan_item_b = get_plan_result(bevformer_results_b, sample_token)
                    if plan_item_b is not None:
                        _draw_cam_plan(plan_item_b, cv2.COLORMAP_AUTUMN)
                    draw_gt_ego_traj_cam(cam_img, gt_ego_traj, lidar2img_rt)
                    draw_cam_plan_legend(cam_img)

                lw = 6
                tf = max(lw - 3, 1)
                w, h = cv2.getTextSize(cam, 0, fontScale=lw / 6, thickness=tf)[0]  # text width, height
                # color=(0, 0, 0)
                txt_color=(255, 255, 255)
                cv2.putText(cam_img,
                            cam, (10, h + 30),
                            0,
                            lw / 3,
                            txt_color,
                            thickness=tf,
                            lineType=cv2.LINE_AA)
                cam_imgs.append(cam_img)
            else:
                raise ValueError("Error: Unknown sensor modality!")

        cmd_list = ['Turn Right', 'Turn Left', 'Go Straight']
        plan_item_a = get_plan_result(bevformer_results, sample_token)
        plan_cmd_a = np.argmax(plan_item_a[1][0,0,0]) if plan_item_a is not None else None
        plan_cmd_a_str = cmd_list[plan_cmd_a] if plan_cmd_a is not None else "N/A"

        pred_img = cv2.copyMakeBorder(pred_img, 10, 10, 10, 10, cv2.BORDER_CONSTANT, None, value = 0)
        # font
        font = cv2.FONT_HERSHEY_SIMPLEX
        # fontScale
        fontScale = 0.5
        # Line thickness of 2 px
        thickness = 1
        # org
        org = (20, 40)      
        # Blue color in BGR
        color = (0, 0, 0)
        # Using cv2.putText() method
        pred_img = cv2.putText(pred_img, 'BEV', org, font, 
                        fontScale, color, thickness, cv2.LINE_AA)
        pred_img = cv2.putText(pred_img, f"Sample idx: {idx}", (20, 60), font, 
                        fontScale, color, thickness, cv2.LINE_AA)
        pred_img = cv2.putText(pred_img, str(sample_token), (20, 80), font, 
                        fontScale, color, thickness, cv2.LINE_AA)
        pred_img = cv2.putText(pred_img, plan_cmd_a_str, (20, 400), font, 
                        fontScale, color, thickness, cv2.LINE_AA)
        idx += 1
        sample_img = pred_img
        cam_img_top = cv2.hconcat([cam_imgs[0], cam_imgs[1], cam_imgs[2]])
        cam_img_down = cv2.hconcat([cam_imgs[3], cam_imgs[4], cam_imgs[5]])
        cam_img = cv2.vconcat([cam_img_top, cam_img_down])
        cam_img = cv2.resize(cam_img, left_size)
        sample_img = cv2.resize(sample_img, right_size)
        vis_img = cv2.hconcat([cam_img, sample_img])
        vis_img = cv2.resize(vis_img, video_size)

        video.write(vis_img)
    
    video.release()
    if _bev_fig is not None:
        plt.close(_bev_fig)
    cv2.destroyAllWindows()
