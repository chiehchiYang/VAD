from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from nuscenes.utils.geometry_utils import BoxVisibility, view_points
from pyquaternion import Quaternion

from generate_nusc_QA import NUSC_CAMERA_ORDER, build_scene_packet, load_nuscenes_dataset


DATAROOT = "./data/nuscenes"
VERSION = "v1.0-trainval"
SAMPLE_IDX = 9
MAX_AGENTS = 30
OUTPUT_DIR = Path("./scene_packet_debug")

CAMERA_GRID = (
    ("CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT"),
    ("CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT"),
)


def _load_font(size=18):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except Exception:
        return ImageFont.load_default()


def _simplify_category(category_name):
    if category_name.startswith("vehicle."):
        return category_name.split(".", maxsplit=1)[1]
    if category_name.startswith("human.pedestrian"):
        return "pedestrian"
    if category_name.startswith("movable_object."):
        return category_name.split(".", maxsplit=1)[1]
    return category_name.split(".")[-1]


def _rotate_global_to_ego(vec_xy, ego_quat):
    vec3 = np.array([vec_xy[0], vec_xy[1], 0.0], dtype=np.float32)
    rotated = ego_quat.inverse.rotate(vec3)
    return np.array(rotated[:2], dtype=np.float32)


def _collect_agent_debug_records(nusc, sample_record, max_agents=25):
    ego_sd = nusc.get("sample_data", sample_record["data"]["LIDAR_TOP"])
    ego_pose = nusc.get("ego_pose", ego_sd["ego_pose_token"])
    ego_xy = np.array(ego_pose["translation"][:2], dtype=np.float32)
    ego_quat = Quaternion(ego_pose["rotation"])

    visibility_by_cam = {}
    box_by_cam = {}
    cam_intrinsic_by_cam = {}
    image_path_by_cam = {}

    for cam_name in NUSC_CAMERA_ORDER:
        cam_token = sample_record["data"][cam_name]
        data_path, boxes, cam_intrinsic = nusc.get_sample_data(cam_token, box_vis_level=BoxVisibility.ANY)
        visibility_by_cam[cam_name] = {box.token for box in boxes if getattr(box, "token", None) is not None}
        box_by_cam[cam_name] = {box.token: box for box in boxes if getattr(box, "token", None) is not None}
        cam_intrinsic_by_cam[cam_name] = cam_intrinsic
        image_path_by_cam[cam_name] = data_path

    records = []
    for ann_token in sample_record["anns"]:
        ann = nusc.get("sample_annotation", ann_token)
        if ann['visibility_token'] == '1': 
            continue
        obj_xy = np.array(ann["translation"][:2], dtype=np.float32)
        rel_pos_ego = _rotate_global_to_ego(obj_xy - ego_xy, ego_quat)
        assigned_cameras = [
            cam_name for cam_name in NUSC_CAMERA_ORDER if ann_token in visibility_by_cam[cam_name]
        ]
        records.append(
            {
                "ann_token": ann_token,
                "category": _simplify_category(ann["category_name"]),
                "rel_pos_ego": rel_pos_ego,
                "distance": float(np.linalg.norm(rel_pos_ego)),
                "assigned_cameras": assigned_cameras,
            }
        )

    records.sort(key=lambda x: x["distance"])
    records = records[:max_agents]

    for idx, record in enumerate(records):
        record["agent_id"] = f"c{idx}"
        record["camera_boxes"] = {}
        for cam_name in record["assigned_cameras"]:
            box = box_by_cam[cam_name].get(record["ann_token"])
            if box is not None:
                record["camera_boxes"][cam_name] = box

    return records, cam_intrinsic_by_cam, image_path_by_cam


def _project_box_center(box, cam_intrinsic):
    center = box.center.reshape(3, 1)
    if center[2, 0] <= 0:
        return None
    pts = view_points(center, np.array(cam_intrinsic), normalize=True)
    return float(pts[0, 0]), float(pts[1, 0])


def _project_box_corners(box, cam_intrinsic):
    corners = box.corners()
    valid = corners[2, :] > 0.1
    if not np.any(valid):
        return None
    pts = view_points(corners[:, valid], np.array(cam_intrinsic), normalize=True)
    xs = pts[0, :]
    ys = pts[1, :]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def draw_multiview_images(nusc, sample_record, agent_records, cam_intrinsic_by_cam, image_path_by_cam):
    font = _load_font(16)
    rendered = {}
    label_fill = (255, 255, 255)
    box_color = (255, 64, 64)
    text_bg = (0, 0, 0)

    for cam_name in NUSC_CAMERA_ORDER:
        image = Image.open(image_path_by_cam[cam_name]).convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size

        for record in agent_records:
            box = record["camera_boxes"].get(cam_name)
            if box is None:
                continue

            bbox = _project_box_corners(box, cam_intrinsic_by_cam[cam_name])
            center = _project_box_center(box, cam_intrinsic_by_cam[cam_name])
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                if x2 >= 0 and y2 >= 0 and x1 < width and y1 < height:
                    draw.rectangle((x1, y1, x2, y2), outline=box_color, width=3)
            if center is not None:
                cx, cy = center
                if 0 <= cx < width and 0 <= cy < height:
                    text = f"{record['agent_id']}:{record['category']}"
                    tw, th = draw.textbbox((0, 0), text, font=font)[2:]
                    draw.rectangle((cx, cy - th - 4, cx + tw + 6, cy), fill=text_bg)
                    draw.text((cx + 3, cy - th - 2), text, fill=label_fill, font=font)

        title = cam_name.replace("CAM_", "").replace("_", " ")
        draw.rectangle((0, 0, width, 28), fill=(20, 20, 20))
        draw.text((8, 5), title, fill=(255, 255, 0), font=font)
        rendered[cam_name] = image

    return rendered


def draw_bev(agent_records, scene_packet, bev_size=900, bev_range_m=50.0):
    fig, ax = plt.subplots(figsize=(9, 9), dpi=120)
    ax.set_facecolor("#fafafa")
    ax.set_xlim(-bev_range_m, bev_range_m)
    ax.set_ylim(-bev_range_m, bev_range_m)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)
    ax.set_title(
        f"BEV Debug | token={scene_packet['token']} | ego_speed={scene_packet['ego_attributes']['speed']}",
        fontsize=12,
    )
    ax.set_xlabel("left / right (m)")
    ax.set_ylabel("front / back (m)")

    ego_width = 1.85
    ego_length = 4.084
    ego_rect = plt.Rectangle((-ego_width / 2, -ego_length / 2), ego_width, ego_length,
                             edgecolor="black", facecolor="#4C72B0", linewidth=2)
    ax.add_patch(ego_rect)
    ax.arrow(0, 0, 0, ego_length / 2 + 1.0, width=0.05, head_width=0.8, head_length=1.0, color="black")
    ax.text(0.8, 0.6, "ego", fontsize=11, color="black")

    cmap = plt.get_cmap("tab20")
    for idx, record in enumerate(agent_records):
        x_forward = float(record["rel_pos_ego"][0])
        y_left = float(record["rel_pos_ego"][1])
        plot_x = -y_left
        plot_y = x_forward
        color = cmap(idx % 20)
        ax.scatter(plot_x, plot_y, s=50, color=color)
        ax.text(
            plot_x + 0.6,
            plot_y + 0.6,
            f"{record['agent_id']}:{record['category']}",
            fontsize=9,
            color=color,
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=color, alpha=0.9),
        )

    buf = BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    image = Image.open(buf).convert("RGB")
    if image.size != (bev_size, bev_size):
        image = image.resize((bev_size, bev_size))
    return image


def compose_final_figure(multiview_images, bev_image):
    tile_width, tile_height = next(iter(multiview_images.values())).size
    margin = 12
    grid_width = tile_width * 3 + margin * 2
    grid_height = tile_height * 2 + margin
    top_height = max(grid_height, bev_image.height)
    total_width = grid_width + margin + bev_image.width
    total_height = top_height

    canvas = Image.new("RGB", (total_width, total_height), color=(245, 245, 245))

    for row_idx, row in enumerate(CAMERA_GRID):
        for col_idx, cam_name in enumerate(row):
            x = col_idx * tile_width
            y = row_idx * tile_height
            if col_idx > 0:
                x += col_idx * margin
            if row_idx > 0:
                y += row_idx * margin
            canvas.paste(multiview_images[cam_name], (x, y))

    bev_x = grid_width + margin
    bev_y = max(0, (top_height - bev_image.height) // 2)
    canvas.paste(bev_image, (bev_x, bev_y))
    return canvas


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    nusc = load_nuscenes_dataset(DATAROOT, version=VERSION)
    scene_packet = build_scene_packet(nusc, sample_idx=SAMPLE_IDX, max_agents=MAX_AGENTS)
    sample_record = nusc.get("sample", scene_packet["token"])

    agent_records, cam_intrinsic_by_cam, image_path_by_cam = _collect_agent_debug_records(
        nusc=nusc,
        sample_record=sample_record,
        max_agents=MAX_AGENTS,
    )

    multiview_images = draw_multiview_images(
        nusc=nusc,
        sample_record=sample_record,
        agent_records=agent_records,
        cam_intrinsic_by_cam=cam_intrinsic_by_cam,
        image_path_by_cam=image_path_by_cam,
    )
    bev_image = draw_bev(agent_records, scene_packet)
    final_image = compose_final_figure(multiview_images, bev_image)

    output_path = OUTPUT_DIR / f"sample_{SAMPLE_IDX:06d}_{scene_packet['token']}.png"
    final_image.save(output_path)

    print(f"Saved visualization to: {output_path}")
    print(f"token: {scene_packet['token']}")
    print(f"num_agents: {len(agent_records)}")
    print(scene_packet)


if __name__ == "__main__":
    main()


"""
sample: 100
{'token': '7c0aa537b98344bea85226ba8148ae98', 'scene_description': 'Parking lot, barrier, exit parking lot', 
'ego_attributes': {'speed': 1.3582, 'future movement': 'moving', 'future speed': 'slow'}, 
'agent_attributes': 
{'c0': {'category': 'car', 'speed': 1.0866, 'assigned_cameras': ['CAM_BACK'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'crossing relative to ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c1': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT_RIGHT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c2': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT_RIGHT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c3': {'category': 'pedestrian', 'speed': 1.0168, 'assigned_cameras': ['CAM_FRONT_RIGHT'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c4': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'leading object ahead', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c5': {'category': 'pedestrian', 'speed': 1.2579, 'assigned_cameras': ['CAM_BACK_RIGHT'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c6': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c7': {'category': 'car', 'speed': 1.2481, 'assigned_cameras': ['CAM_BACK'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'crossing relative to ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c8': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c9': {'category': 'pedestrian', 'speed': 1.3301, 'assigned_cameras': ['CAM_BACK'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c10': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c11': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c12': {'category': 'car', 'speed': 0.0, 'assigned_cameras': ['CAM_BACK'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c13': {'category': 'pedestrian', 'speed': 1.3724, 'assigned_cameras': ['CAM_BACK'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'crossing relative to ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c14': {'category': 'trafficcone', 'speed': 0.0, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c15': {'category': 'car', 'speed': 0.0, 'assigned_cameras': ['CAM_BACK_LEFT', 'CAM_BACK'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c16': {'category': 'car', 'speed': 0.0, 'assigned_cameras': ['CAM_BACK_LEFT'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c17': {'category': 'car', 'speed': 0.0, 'assigned_cameras': ['CAM_BACK_LEFT', 'CAM_BACK'], 'future movement': 'stopped', 'future speed': 'not moving', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c18': {'category': 'pedestrian', 'speed': 1.4574, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c19': {'category': 'car', 'speed': 4.9291, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'moving', 'future speed': 'moderate', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c20': {'category': 'pedestrian', 'speed': 1.4299, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c21': {'category': 'pedestrian', 'speed': 1.4494, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c22': {'category': 'bicycle', 'speed': 0.2183, 'assigned_cameras': ['CAM_BACK_RIGHT'], 'future movement': 'moving', 'future speed': 'slow', 'direction': 'crossing relative to ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c23': {'category': 'car', 'speed': 2.786, 'assigned_cameras': ['CAM_BACK'], 'future movement': 'moving', 'future speed': 'moderate', 'direction': 'towards ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}, 
'c24': {'category': 'car', 'speed': 5.8067, 'assigned_cameras': ['CAM_FRONT'], 'future movement': 'moving', 'future speed': 'moderate', 'direction': 'away from ego vehicle', 'interaction_with_ego_vehicle_type': 'none', 'probability_of_collision_with_ego_vehicle': 'low'}}}
"""