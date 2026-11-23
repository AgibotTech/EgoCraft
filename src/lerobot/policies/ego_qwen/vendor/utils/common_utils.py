def normalize_robot_type(robot_type: object) -> str:
    """Normalize metadata/config robot type values to transform keys."""
    return str(robot_type).strip().lower()
