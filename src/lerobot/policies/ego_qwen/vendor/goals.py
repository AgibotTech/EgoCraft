"""Split the future head frame out of a stacked camera."""


def split_camera_goals(data: dict, cameras: tuple[str, ...]) -> dict:
    """Separate synchronized [current, future] frames for each named camera."""
    images = dict(data.get("images", {}))
    goals = dict(data.get("goal_image", {}))
    for camera in cameras:
        video = images.get(camera)
        if video is None or getattr(video, "ndim", 0) != 4:
            continue
        if video.shape[0] != 2:
            raise ValueError(f"{camera} needs [current, future], got {video.shape[0]} frames")
        images[camera], goals[camera] = video[0], video[1]
    data["images"] = images
    if goals:
        data["goal_image"] = goals
    return data
