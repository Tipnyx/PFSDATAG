"""Portable JSON Schema and dependency-free validation of this schema's subset."""
import copy
import math


def obj(properties, *, nullable=False, optional=()):
    return dict(type=['object', 'null'] if nullable else 'object', properties=properties,
                required=[key for key in properties if key not in optional], additionalProperties=False)


def number(lo=None, hi=None):
    result = {'type': ['number', 'null']}
    if lo is not None:
        result['minimum'] = lo
    if hi is not None:
        result['maximum'] = hi
    return result


def array(items, lo=0, hi=100):
    return dict(type=['array', 'null'], items=items, minItems=lo, maxItems=hi)


def schema():
    length = number()
    door = obj(dict(id=dict(type='string', minLength=1), wall=dict(enum=['front', 'rear']),
                    center_m=length, width_m=number(.4, 36), height_m=number(.5, 12)))
    section = dict(type=['string', 'null'], minLength=1)
    flag = dict(type=['boolean', 'null'])
    parameters = obj(dict(
        geometry=obj(dict(span_m=number(12, 36), eave_height_m=number(4.5, 12),
                          roof_slope=number(.02, .25), frame_positions_m=array(length, 2, 9))),
        layout=obj(dict(transverse_axes_m=array(length, 2),
                        gable_posts_m=obj({wall: array(length, 2) for wall in ('front', 'rear')}),
                        doors=array(door, 0, 30),
                        wall_girt_levels_m=obj({wall: array(length) for wall in ('left', 'right', 'front', 'rear')}))),
        sections=obj({role: section for role in ('main_column', 'rafter', 'roof_purlin', 'wall_girt',
                                               'gable_post', 'door_jamb', 'door_header', 'gable_girt')}),
        construction=obj(dict(
            template_id=dict(const='configured_portal_v1'),
            joint_mode=dict(enum=['simple', 'refined', None]),
            joint_settings=obj(dict(
                purlin_roof_clearance_m=number(.006, .03), secondary_butt_gap_m=number(.004, .02),
                cleat_thickness_m=number(.004, .012), cleat_length_m=number(.08, .16),
                wall_web_clearance_m=number(.020, .06), gable_cap_thickness_m=number(.006, .015),
                gable_bearing_gap_m=number(.005, .025), stiffener_thickness_m=number(.006, .015),
                bolt_diameter_m=number(.012, .024), hole_clearance_m=number(.001, .004),
                main_bolts=flag, column_stiffeners=flag), nullable=True),
            bracing_mode=dict(enum=['none', 'standard', None]),
            bracing_settings=obj(dict(
                bays=array(dict(type='integer', minimum=0, maximum=7), 0, 8),
                wall_bracing=flag, roof_bracing=flag, eave_struts=flag, ridge_strut=flag, fly_braces=flag,
                bar_width_m=number(.025, .06), bar_thickness_m=number(.004, .012),
                gusset_thickness_m=number(.006, .012), tube_diameter_m=number(.06, .10),
                tube_wall_m=number(.002, .006)), nullable=True)))))
    evidence = obj(dict(source=dict(enum=['source_model', 'unknown', 'not_applicable',
                                         'drawing_observation', 'unverified_prediction',
                                         'constraint_derived', 'template_default', 'operator_supplied']),
                        references=dict(type='array', items=dict(type='string', minLength=1)),
                        derivation=obj(dict(
                            formula=dict(type='string', minLength=1),
                            inputs=dict(type='array', items=dict(type='string', minLength=1),
                                        minItems=1, maxItems=16)), nullable=True)),
                    optional=('derivation',))
    result = obj(dict(schema_version=dict(const='1.0'),
                      building_type=dict(const='single_span_dual_slope_portal_frame'),
                      units=dict(const='m'), section_dimension_units=dict(const='mm'),
                      coordinate_system=dict(const='IFC_X_longitudinal_Y_transverse_Z_up'),
                      record_kind=dict(enum=['model_truth', 'prediction', 'resolved']),
                      parameters=parameters,
                      provenance=dict(type='object', additionalProperties=evidence)))
    result.update({'$schema': 'https://json-schema.org/draft/2020-12/schema',
                   'title': 'Portal building parameters v1',
                   'description': 'Null means unknown (or explicitly inactive settings). Arrays are atomic observations. '
                                  'Cross-field and reconstruction constraints are checked by building_parameters.py.'})
    return copy.deepcopy(result)


def check(value, spec, path='$'):
    """Validate only keywords emitted above; no dependency on an external validator."""
    def fail(message):
        raise ValueError(path + ': ' + message)
    if 'const' in spec and value != spec['const']:
        fail('expected ' + repr(spec['const']))
    if 'enum' in spec and not any(type(value) is type(v) and value == v for v in spec['enum']):
        fail('invalid choice')
    if 'type' in spec:
        allowed = spec['type'] if isinstance(spec['type'], list) else [spec['type']]
        actual = ('null' if value is None else 'boolean' if type(value) is bool else
                  'integer' if type(value) is int else 'number' if type(value) is float else
                  'string' if isinstance(value, str) else 'object' if isinstance(value, dict) else
                  'array' if isinstance(value, list) else 'invalid')
        if actual not in allowed and not (actual == 'integer' and 'number' in allowed):
            fail('expected ' + '/'.join(allowed))
    if type(value) in (int, float):
        if not math.isfinite(value):
            fail('number must be finite')
        if value < spec.get('minimum', -math.inf) or value > spec.get('maximum', math.inf):
            fail('outside supported range')
    if isinstance(value, str) and len(value) < spec.get('minLength', 0):
        fail('string is empty')
    if isinstance(value, list):
        if not spec.get('minItems', 0) <= len(value) <= spec.get('maxItems', math.inf):
            fail('invalid array length')
        for i, item in enumerate(value):
            check(item, spec.get('items', {}), f'{path}/{i}')
    if isinstance(value, dict):
        missing = set(spec.get('required', [])) - set(value)
        if missing:
            fail('missing fields: ' + ', '.join(sorted(missing)))
        props = spec.get('properties', {})
        extra = spec.get('additionalProperties', True)
        for key, item in value.items():
            if key in props:
                check(item, props[key], path + '/' + key)
            elif extra is False:
                fail('unknown field: ' + key)
            elif isinstance(extra, dict):
                check(item, extra, path + '/' + key)
