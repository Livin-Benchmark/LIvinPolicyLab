"""Configuration contract for the native SuperNav collision adapter."""
from LivinPolicyLab.utils.depth_geometry import GeometrySettings


def validate_policy_config(config):
    """Reject archived adapters before starting any model or simulator calls."""
    from LivinPolicyLab.utils.observation_config import policy_observations

    if (config.get('movement') != 'visual_point'
            or config.get('native_geometry') is not True
            or config.get('native_skills') is not True
            or config.get('geometry_backend') != 'collision'):
        raise ValueError('SuperNav requires native_geometry=true, native_skills=true, '
                         'movement=visual_point and geometry_backend=collision; legacy adapters were removed')
    if 'primitive' in config:
        raise ValueError('SuperNav primitive configuration was removed')
    tolerance = config.get('native_turn_tolerance_degrees')
    if tolerance is None or not 0 < float(tolerance) < 10:
        raise ValueError('Native geometry requires explicit physical turn tolerance between 0 and 10 degrees')
    settings = GeometrySettings.from_config(config.get('geometry', {}))
    if settings.map_radius_m != 3. or settings.safety_margin_m != 0.:
        raise ValueError('Collision mode requires 3 m radius and zero extra margin')
    required = {'color', 'intrinsic_matrix', 'camera_to_base'}
    views = policy_observations(config)['cameras']
    if set(views) != {'front', 'right', 'back', 'left'}:
        raise ValueError('SuperNav geometry requires front, right, back and left cameras')
    for name, view in views.items():
        if not required <= set(view['fields']):
            raise ValueError(f'{name}: geometry requires color, intrinsic_matrix and camera_to_base')
    return settings
