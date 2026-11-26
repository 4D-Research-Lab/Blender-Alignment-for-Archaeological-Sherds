# SPDX-License-Identifier: GPL-3.0-or-later
# Sherd Alignment 0.2.3 -- save as sherd_alignment.py.
# Blender 4.5+. NumPy is bundled with Blender; no pip installation required.
# Experimental: numerical tests outside Blender do not establish UI compatibility.
# 0.2.3: added "Pick landmark pairs" (one mode; the landmark goes to the mesh under the pointer).
import bpy
import numpy as np
import math
import json
import hashlib
import time
import gpu
import blf
from datetime import datetime, timezone
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ExportHelper
from gpu_extras.batch import batch_for_shader
from bpy.props import (PointerProperty, CollectionProperty, FloatVectorProperty,
                       FloatProperty, IntProperty, BoolProperty, StringProperty,
                       EnumProperty)

bl_info = {
    'name': 'Sherd Alignment', 'author': 'OpenAI', 'version': (0, 2, 3),
    'blender': (4, 5, 0), 'location': '3D View > Sidebar > Sherd Align',
    'description': 'Rigid landmark, fracture-patch and nearby-surface registration',
    'category': 'Mesh',
}
_HANDLES = []
_RUNNING = set()
_HOVER = {'co': None, 'role': None}
_IDENTITY = tuple(float(x) for x in np.eye(4).ravel())


def matrix_array(m):
    return np.array([list(row) for row in m], dtype=np.float64)


def transform_points(points, transform):
    return points @ transform[:3, :3].T + transform[:3, 3]


def rigid_fit(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or a.ndim != 2 or a.shape[1] != 3 or len(a) < 3:
        raise ValueError('At least three corresponding landmark pairs are required.')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Non-finite point coordinates.')
    ac, bc = a.mean(axis=0), b.mean(axis=0)
    aa, bb = a - ac, b - bc
    for points in (aa, bb):
        singular = np.linalg.svd(points, compute_uv=False)
        if singular[0] <= 0 or singular[1] <= singular[0] * 1e-8:
            raise ValueError('Points are coincident/nearly collinear; spread them out.')
    u, singular, vt = np.linalg.svd(aa.T @ bb)
    correction = np.eye(3)
    correction[2, 2] = 1.0 if np.linalg.det(vt.T @ u.T) >= 0 else -1.0
    rotation = vt.T @ correction @ u.T
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rotation, bc - rotation @ ac
    return out


def stats(distances):
    d = np.asarray(distances, float)
    if not len(d) or not np.isfinite(d).all():
        raise ValueError('No finite distances to report.')
    return {'rms_BU': float(np.sqrt(np.mean(d * d))),
            'median_BU': float(np.median(d)),
            'p95_BU': float(np.percentile(d, 95)),
            'max_BU': float(np.max(d))}


def bbox_corners(points):
    lo, hi = points.min(axis=0), points.max(axis=0)
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


def crop_triangle_mask(vertices, triangles, bounds):
    xyz = vertices[triangles]
    lo, hi = bounds
    # Conservative intersection, including triangles crossing the box with no vertex inside.
    return np.all(xyz.min(axis=1) <= hi, axis=1) & np.all(xyz.max(axis=1) >= lo, axis=1)


def compact_geometry(vertices, triangles):
    if not len(triangles):
        raise ValueError('No triangles in the selected/nearby region. Increase radius or improve placement.')
    xyz = vertices[triangles]
    cross = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    good = np.isfinite(lengths) & (lengths > 0)
    triangles, cross, lengths = triangles[good], cross[good], lengths[good]
    if not len(triangles):
        raise ValueError('Region has no non-degenerate triangles.')
    used, remap = np.unique(triangles, return_inverse=True)
    vertices, triangles = vertices[used], remap.reshape(-1, 3)
    return {'vertices': vertices, 'triangles': triangles,
            'triangle_normals': cross / lengths[:, None], 'areas': lengths / 2}


def vertex_normals(geometry):
    accum = np.zeros_like(geometry['vertices'])
    weighted = geometry['triangle_normals'] * geometry['areas'][:, None]
    for corner in range(3):
        np.add.at(accum, geometry['triangles'][:, corner], weighted)
    length = np.linalg.norm(accum, axis=1)
    return np.divide(accum, length[:, None], out=np.zeros_like(accum),
                     where=length[:, None] > 0)


def normal_mask(a, b, mode, angle):
    if mode == 'OFF':
        return np.ones(len(a), dtype=bool)
    dot = np.sum(a * b, axis=1)
    threshold = math.cos(math.radians(angle))
    return dot >= threshold if mode == 'SAME' else dot <= -threshold


def spatial_sample_indices(points, limit, seed=1729):
    """One seeded representative per voxel, then fill/trim to the point budget."""
    if len(points) <= limit:
        return np.arange(len(points))
    rng = np.random.default_rng(seed)
    extent = float(np.max(np.ptp(points, axis=0)))
    if extent <= 0:
        raise ValueError('Eligible points have no spatial extent.')
    cell = extent / max(2, math.ceil(math.sqrt(limit)))
    keys = np.floor((points - points.min(axis=0)) / cell).astype(np.int64)
    order = rng.permutation(len(points))
    unused, first = np.unique(keys[order], axis=0, return_index=True)
    representatives = order[first]
    if len(representatives) >= limit:
        return np.sort(rng.choice(representatives, size=limit, replace=False))
    remaining_mask = np.ones(len(points), dtype=bool)
    remaining_mask[representatives] = False
    extra = rng.choice(np.flatnonzero(remaining_mask),
                       size=limit - len(representatives), replace=False)
    return np.sort(np.concatenate((representatives, extra)))


def sample_area(geometry, count, seed):
    rng = np.random.default_rng(seed)
    area = geometry['areas']
    ids = rng.choice(len(area), size=count, p=area / area.sum())
    u, v = np.sqrt(rng.random(count)), rng.random(count)
    weights = np.column_stack((1-u, u*(1-v), u*v))
    xyz = geometry['vertices'][geometry['triangles'][ids]]
    return np.sum(xyz * weights[:, :, None], axis=1), geometry['triangle_normals'][ids]


def make_bvh(geometry):
    return BVHTree.FromPolygons([Vector(p) for p in geometry['vertices']],
                               geometry['triangles'].tolist(), all_triangles=True)


def nearest(tree, points, radius=0.0):
    matches = np.zeros_like(points)
    normals = np.zeros_like(points)
    distances = np.full(len(points), np.inf)
    for i, point in enumerate(points):
        hit = tree.find_nearest(Vector(point), radius) if radius > 0 else tree.find_nearest(Vector(point))
        location, normal, index, distance = hit
        if location is not None:
            matches[i], normals[i], distances[i] = location, normal, distance
    return matches, normals, distances


def eligible_mask(distances, a_normals, b_normals, options):
    mask = np.isfinite(distances)
    if options['radius'] > 0:
        mask &= distances <= options['radius']
    return mask & normal_mask(a_normals, b_normals, options['normal_mode'], options['normal_angle'])


def inliers(distances, a_normals, b_normals, options):
    ids = np.flatnonzero(eligible_mask(distances, a_normals, b_normals, options))
    if len(ids) < 6:
        raise ValueError('Fewer than 6 eligible pairs. Improve placement/increase radius, or check normal filtering.')
    count = max(6, math.ceil(len(ids) * options['keep_fraction']))
    return ids[np.argsort(distances[ids], kind='stable')[:count]]


def nearby_pool_steps(geometry, tree, options):
    # Test EVERY surface vertex before selecting the sample. No random presampling.
    points, normals = geometry['vertices'], vertex_normals(geometry)
    mask = np.zeros(len(points), dtype=bool)
    for start in range(0, len(points), 1500):
        end = min(start + 1500, len(points))
        matches, tn, distances = nearest(tree, points[start:end], options['radius'])
        mask[start:end] = eligible_mask(distances, normals[start:end], tn, options)
        yield {'phase': 'CHECK', 'done': end, 'total': len(points), 'eligible': int(mask[:end].sum())}
    ids = np.flatnonzero(mask)
    if len(ids) < 6:
        raise ValueError('Fewer than 6 nearby vertices. Increase radius or disable the local normal filter.')
    chosen = ids[spatial_sample_indices(points[ids], options['samples'])]
    return points[chosen], normals[chosen], {
        'source_surface_vertices_checked': len(points),
        'eligible_source_vertices_before_sampling': len(ids),
        'source_samples_after_filtering': len(chosen),
        'sampling': 'voxel-stratified eligible vertices',
    }


def icp_steps(source_geometry, target_geometry, tree, options, initial, guard_points):
    original, original_normals = initial
    points, normals = original.copy(), original_normals.copy()
    total = np.eye(4)
    history, converged, reason = [], False, 'iteration limit'
    for iteration in range(options['iterations']):
        matches, target_normals, distances = nearest(tree, points, options['radius'])
        ids = inliers(distances, normals, target_normals, options)
        step = rigid_fit(points[ids], matches[ids])
        proposal = step @ total
        if options['correction_limit'] > 0:
            movement = np.max(np.linalg.norm(transform_points(guard_points, proposal) - guard_points, axis=1))
            if movement > options['correction_limit']:
                if not history:
                    raise ValueError('First ICP step exceeds the total-correction limit. Improve placement or increase that limit.')
                reason = 'total-correction limit'
                break
        moved = transform_points(points, step)
        displacement = float(np.max(np.linalg.norm(moved - points, axis=1)))
        points, normals, total = moved, normals @ step[:3, :3].T, proposal
        history.append({'iteration': iteration + 1, 'retained': len(ids),
                        'pre_step_rms_BU': stats(distances[ids])['rms_BU'],
                        'step_max_BU': displacement})
        yield {'phase': 'ICP', 'done': iteration + 1, 'total': options['iterations'],
               'rms': history[-1]['pre_step_rms_BU']}
        if displacement <= options['tolerance']:
            converged, reason = True, 'convergence tolerance'
            break
    matches, target_normals, distances = nearest(tree, points, options['radius'])
    ids = inliers(distances, normals, target_normals, options)
    # Unbounded final distances are diagnostics only; they do NOT add correspondences.
    unused, unused_normals, all_distances = nearest(tree, points)
    target_points, unused_normals = sample_area(target_geometry, options['samples'], 1730)
    final_source = dict(source_geometry)
    final_source['vertices'] = transform_points(source_geometry['vertices'], total)
    unused, unused_normals, reverse = nearest(make_bvh(final_source), target_points)
    return {'transform': total, 'iterations_run': len(history), 'converged': converged,
            'stop_reason': reason, 'sample_count': len(points), 'retained_pairs': len(ids),
            'source_to_target_retained': stats(distances[ids]),
            'source_to_target_all_samples': stats(all_distances),
            'target_region_to_source': stats(reverse), 'history': history}


def registration_steps(source_geometry, target_geometry, options):
    tree = make_bvh(target_geometry)
    if options['mode'] == 'MANUAL':
        initial = sample_area(source_geometry, options['samples'], 1729)
        meta = {'sampling': 'area-weighted selected source fracture',
                'source_samples_after_filtering': options['samples']}
    else:
        points, normals, meta = yield from nearby_pool_steps(source_geometry, tree, options)
        initial = points, normals
    yield {'phase': 'ICP', 'done': 0, 'total': options['iterations'], 'rms': None}
    result = yield from icp_steps(source_geometry, target_geometry, tree, options,
                                 initial, bbox_corners(source_geometry['vertices']))
    result.update(meta)
    return result


def settings(context):
    return context.scene.sherd_alignment


def mesh_poll(self, obj):
    return obj.type == 'MESH'


def source_changed(self, context):
    self.source_points.clear(); self.source_faces.clear(); self.source_stamp = ''


def target_changed(self, context):
    self.target_points.clear(); self.target_faces.clear(); self.target_stamp = ''


class SA_Point(bpy.types.PropertyGroup):
    co: FloatVectorProperty(size=3)


class SA_Face(bpy.types.PropertyGroup):
    index: IntProperty(min=0)


class SA_Settings(bpy.types.PropertyGroup):
    source: PointerProperty(
        name='Moving sherd', type=bpy.types.Object, poll=mesh_poll, update=source_changed,
        description='The sherd that will be moved. Only its object transform changes '
                    '(rotation and translation); the scan itself is never edited or scaled. '
                    'Changing this clears its landmarks and captured faces')
    target: PointerProperty(
        name='Fixed mesh', type=bpy.types.Object, poll=mesh_poll, update=target_changed,
        description='The mesh that stays in place: the complete pot, or the neighbouring sherd '
                    'that the moving sherd should fit against. Changing this clears its landmarks '
                    'and captured faces')
    source_points: CollectionProperty(type=SA_Point)
    target_points: CollectionProperty(type=SA_Point)
    source_faces: CollectionProperty(type=SA_Face)
    target_faces: CollectionProperty(type=SA_Face)
    source_stamp: StringProperty()
    target_stamp: StringProperty()
    show_landmarks: BoolProperty(
        name='Show numbered landmarks', default=True,
        description='Show the landmark points in the 3D viewport: S1, S2... (orange) on the moving '
                    'sherd and T1, T2... (blue) on the fixed mesh')
    icp_mode: EnumProperty(name='ICP mode', description='Which surfaces ICP should match', items=[
        ('MANUAL', 'Manual fracture patches',
         'You select the fracture faces on BOTH meshes in Edit Mode and capture them. '
         'Gives you full control over which surfaces are matched'),
        ('LOCAL_POT', 'Nearby surfaces / sherd to pot',
         'Automatic. Matches the sherd surface to the nearby pot surface, with surface normals '
         'pointing the same way. No face selection needed; needs a positive search radius'),
        ('LOCAL_BREAK', 'Nearby fractures / sherd to sherd',
         'Automatic. Matches the sherd fracture to a nearby fracture on another sherd, with surface '
         'normals pointing opposite ways. No face selection needed; needs a positive search radius'),
    ], default='MANUAL')
    samples: IntProperty(
        name='Maximum source samples', default=2000, min=100, max=20000,
        description='Maximum number of points taken from the moving sherd for matching. '
                    'More points are slower but can give a steadier result')
    iterations: IntProperty(
        name='Maximum iterations', default=60, min=1, max=500,
        description='Maximum number of refinement steps. ICP stops earlier when the movement '
                    'per step falls below the Convergence value')
    keep_fraction: FloatProperty(
        name='Keep closest fraction', default=0.8, min=0.1, max=1.0, precision=2,
        description='Fraction of the closest point pairs used in each step; the rest are ignored '
                    'as outliers. For example 0.8 keeps the closest 80 percent. Lower values '
                    'ignore more poor matches')
    max_distance: FloatProperty(
        name='Search radius / max distance (BU)', default=0.0, min=0.0, precision=6,
        description='Largest distance, in Blender units, over which a point on the moving sherd '
                    'may be matched to the fixed mesh. Must be above 0 in the two nearby modes. '
                    'In Manual mode, 0 means no limit')
    max_correction: FloatProperty(
        name='Max total correction (BU)', default=0.0, min=0.0, precision=6,
        description='Safety limit, in Blender units, on how far ICP may move the sherd in total '
                    '(measured at the corners of its bounding box). ICP stops if it is exceeded. '
                    '0 = use the search radius in the nearby modes, no limit in Manual mode')
    tolerance: FloatProperty(
        name='Convergence (BU)', default=0.000001, min=1e-10, precision=8,
        description='ICP stops when the largest point movement in one step is below this distance '
                    '(Blender units). Smaller values are more precise but may need more iterations')
    opposite_normals: BoolProperty(
        name='Opposing normals (manual)', default=False,
        description='Manual mode only: only match surfaces that face opposite directions, as two '
                    'fracture surfaces that fit together do. Leave off when matching a sherd to '
                    'the pot surface')
    local_normal_filter: BoolProperty(
        name='Filter surface normals', default=True,
        description='Ignore point pairs whose surfaces face the wrong way: the same direction for '
                    'sherd to pot, opposite directions for sherd to sherd. Turn off if the mesh '
                    'normals are inconsistent')
    normal_angle: FloatProperty(
        name='Normal tolerance (degrees)', default=70.0, min=1.0, max=89.0,
        description='How far two surface directions may differ from the expected direction and still '
                    'be accepted. Larger values accept more point pairs. Used by the normal filters')
    preview_active: BoolProperty(default=False)
    preview_source: PointerProperty(type=bpy.types.Object)
    original_world: FloatVectorProperty(size=16, default=_IDENTITY)
    preview_world: FloatVectorProperty(size=16, default=_IDENTITY)
    report_text: StringProperty()
    report_json: StringProperty()


def redraw(context):
    if context.area: context.area.tag_redraw()


def no_preview(s):
    if s.preview_active: raise ValueError('Accept or restore the current preview first.')


def validate_object(obj):
    if obj is None or obj.type != 'MESH': raise ValueError('Choose a mesh object.')
    if obj.mode != 'OBJECT': raise ValueError('Return both meshes to Object Mode.')
    if not len(obj.data.polygons): raise ValueError('Mesh has no faces.')
    if any(m.show_viewport for m in obj.modifiers):
        raise ValueError('Apply or disable viewport modifiers on WORKING COPIES first; base geometry is used.')
    keys = obj.data.shape_keys
    if keys and any(abs(k.value) > 1e-8 for k in list(keys.key_blocks)[1:]):
        raise ValueError('Use an undeformed/applied working mesh without active shape keys.')
    m = matrix_array(obj.matrix_world)
    if not np.isfinite(m).all() or np.linalg.matrix_rank(m[:3, :3]) < 3:
        raise ValueError('Object has an invalid/singular transform.')


def validate_pair(s):
    validate_object(s.source); validate_object(s.target)
    if s.source == s.target: raise ValueError('Moving and fixed mesh must differ.')
    if s.source.parent: raise ValueError('Unparent moving mesh with Keep Transform.')
    if len(s.source.constraints): raise ValueError('Remove moving-mesh constraints.')
    if s.source.library and not s.source.override_library: raise ValueError('Moving mesh must be editable.')
    parent = s.target.parent
    while parent:
        if parent == s.source: raise ValueError('Fixed mesh cannot descend from moving mesh.')
        parent = parent.parent
    linear = matrix_array(s.source.matrix_world)[:3, :3]
    columns = linear / np.linalg.norm(linear, axis=0)
    if not np.allclose(columns.T @ columns, np.eye(3), atol=1e-5):
        raise ValueError('Moving transform has shear; use a clean unparented copy.')
    animation = s.source.animation_data
    paths = {'location','rotation_euler','rotation_quaternion','rotation_axis_angle',
             'scale','delta_location','delta_rotation_euler','delta_rotation_quaternion','delta_scale'}
    if animation and any(d.data_path in paths for d in animation.drivers):
        raise ValueError('Remove moving-mesh transform drivers.')


def world_vertices(obj):
    coords = np.empty(len(obj.data.vertices) * 3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', coords)
    coords = coords.reshape(-1, 3)
    if not np.isfinite(coords).all(): raise ValueError('Non-finite mesh coordinates.')
    return transform_points(coords, matrix_array(obj.matrix_world))


def face_stamp(obj, ids):
    h = hashlib.sha256(('%d:%d;' % (len(obj.data.vertices), len(obj.data.polygons))).encode())
    for i in sorted(ids):
        if i >= len(obj.data.polygons): raise ValueError('Patch topology changed; recapture.')
        h.update(('%d:%s;' % (i, ','.join(str(v) for v in obj.data.polygons[i].vertices))).encode())
    return h.hexdigest()


def collect_geometry(obj, collection=None, stamp=None, bounds=None):
    ids = None
    if collection is not None:
        ids = {item.index for item in collection}
        if not ids: raise ValueError('Capture fracture faces on BOTH meshes, or choose a nearby ICP mode.')
        if face_stamp(obj, ids) != stamp: raise ValueError('Patch topology changed; recapture.')
    obj.data.calc_loop_triangles()
    triangles = np.array([list(t.vertices) for t in obj.data.loop_triangles
                          if ids is None or t.polygon_index in ids], dtype=np.int64).reshape(-1, 3)
    vertices = world_vertices(obj)
    if bounds is not None and len(triangles):
        triangles = triangles[crop_triangle_mask(vertices, triangles, bounds)]
    return compact_geometry(vertices, triangles)


def operator_options(s):
    local = s.icp_mode != 'MANUAL'
    if local and s.max_distance <= 0:
        raise ValueError('Set a POSITIVE search radius in Blender units for nearby ICP.')
    normal_mode = ('SAME' if s.icp_mode == 'LOCAL_POT' else 'OPPOSED') if local and s.local_normal_filter else 'OFF'
    if not local and s.opposite_normals: normal_mode = 'OPPOSED'
    correction = s.max_correction if s.max_correction > 0 else (s.max_distance if local else 0.0)
    return {'mode': s.icp_mode, 'radius': s.max_distance, 'samples': s.samples,
            'iterations': s.iterations, 'keep_fraction': s.keep_fraction,
            'tolerance': s.tolerance, 'normal_mode': normal_mode,
            'normal_angle': s.normal_angle, 'correction_limit': correction}


def verify_transform(obj, expected):
    """Verify world-space placement, allowing for Blender float precision."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = matrix_array(obj.matrix_world)
    if (expected.shape != (4, 4) or not np.isfinite(expected).all()
            or not np.isfinite(actual).all()):
        raise ValueError('Transform verification found a non-finite/invalid matrix.')
    if (not np.array_equal(expected[3], [0.0, 0.0, 0.0, 1.0])
            or not np.array_equal(actual[3], [0.0, 0.0, 0.0, 1.0])):
        raise ValueError('Transform verification requires affine matrices.')
    count = len(obj.data.vertices)
    if count == 0:
        raise ValueError('Cannot verify a mesh without vertices.')
    coords = np.empty(count * 3, dtype=np.float64)
    obj.data.vertices.foreach_get('co', coords)
    coords = coords.reshape(-1, 3)
    if not np.isfinite(coords).all():
        raise ValueError('Cannot verify non-finite mesh coordinates.')
    corners = bbox_corners(coords)
    wanted = transform_points(corners, expected)
    obtained = transform_points(corners, actual)
    # Include intermediate magnitudes to account for coordinate cancellation.
    magnitude = max(float(np.max(np.linalg.norm(
        np.abs(corners) @ np.abs(m[:3, :3]).T + np.abs(m[:3, 3]), axis=1)))
        for m in (expected, actual))
    # Independent of ICP convergence: this is a representation-error allowance.
    tolerance = 1e-7 + 8.0 * np.finfo(np.float32).eps * magnitude
    distances = np.linalg.norm(obtained - wanted, axis=1)
    if not np.isfinite(distances).all() or not np.isfinite(tolerance):
        raise ValueError('Transform verification overflowed; check coordinate magnitudes.')
    maximum = float(np.max(distances))
    diagnostics = {
        'check': 'local_mesh_bounding_box_corners_in_world_space',
        'corners_checked': len(corners),
        'max_error_BU': maximum,
        'rms_corner_error_BU': float(np.sqrt(np.mean(distances * distances))),
        'tolerance_BU': float(tolerance),
        'coordinate_magnitude_BU': magnitude,
        'tolerance_rule': '1e-7 BU + 8 * float32 epsilon * coordinate magnitude',
    }
    if maximum > tolerance:
        raise ValueError(
            'Transform verification failed: maximum bounding-box displacement '
            '%.6g BU exceeds numerical allowance %.6g BU. '
            'This does not identify the cause; check evaluated transforms, '
            'animation and delta transforms.' % (maximum, tolerance))
    return diagnostics


def begin_preview(context, base, delta, report, text):
    s = settings(context)
    expected = delta @ base
    s.source.matrix_world = Matrix(expected.tolist())
    context.view_layer.update()
    try:
        verification = verify_transform(s.source, expected)
        actual = matrix_array(s.source.matrix_world)
    except Exception as apply_error:
        try:
            s.source.matrix_world = Matrix(base.tolist())
            context.view_layer.update()
            verify_transform(s.source, base)
        except Exception as restore_error:
            raise ValueError(
                '%s Original-transform restoration also failed: %s. '
                'Inspect the object before continuing.'
                % (apply_error, restore_error)) from apply_error
        raise
    # Store Blender's actual matrix, not the ideal NumPy candidate.
    s.original_world = tuple(base.ravel())
    s.preview_world = tuple(actual.ravel())
    s.preview_source, s.preview_active = s.source, True
    report.update({
        'schema': 'sherd_alignment_report_2', 'addon_version': '0.2.3',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'blender_version': bpy.app.version_string,
        'source': s.source.name, 'target': s.target.name,
        'status': 'preview', 'scale_fitted': False,
        'distance_units': 'Blender units (BU)',
        'scene_unit_system': context.scene.unit_settings.system,
        'scene_scale_length': context.scene.unit_settings.scale_length,
        'original_world': base.tolist(), 'delta_world': delta.tolist(),
        'requested_preview_world': expected.tolist(),
        'preview_world': actual.tolist(),
        'actual_delta_world': (actual @ np.linalg.inv(base)).tolist(),
        'transform_verification': verification,
        'limitations': [
            'Residuals are not proof of a join.',
            'No collision or contact-gap constraint.',
            'Residuals describe the fitted candidate before Blender transform rounding.',
            'Do not change meshes, transforms or timeline during calculation/preview.',
        ],
    })
    text += '\nTransform rounding: %.6g BU\nVerification allowance: %.6g BU' % (
        verification['max_error_BU'], verification['tolerance_BU'])
    s.report_json = json.dumps(report, indent=2)
    s.report_text = text
    redraw(context)


def role_name(role):
    return 'moving sherd' if role == 'SOURCE' else 'fixed mesh'


class SA_OT_assign(bpy.types.Operator):
    bl_idname = 'sherd_align.assign'; bl_label = 'Use Active Mesh'; bl_options = {'REGISTER','UNDO'}
    bl_description = 'Use the active (selected) mesh object in this role'
    role: EnumProperty(items=[('SOURCE','Moving',''),('TARGET','Fixed','')])
    @classmethod
    def description(cls, context, properties):
        if properties.role == 'SOURCE':
            return ('Use the active mesh as the MOVING sherd. Click the sherd in the viewport '
                    'first, then press this. Changing the mesh clears its landmarks and captured faces')
        return ('Use the active mesh as the FIXED mesh (the pot, or the sherd it should fit against). '
                'Click it in the viewport first, then press this. Changing the mesh clears its '
                'landmarks and captured faces')
    def execute(self, context):
        try:
            s = settings(context); no_preview(s)
            if not context.active_object or context.active_object.type != 'MESH': raise ValueError('Select a mesh.')
            setattr(s, 'source' if self.role == 'SOURCE' else 'target', context.active_object)
            return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}


class SA_OT_pick(bpy.types.Operator):
    bl_idname = 'sherd_align.pick'; bl_label = 'Pick Landmarks'; bl_options = {'REGISTER','UNDO','BLOCKING'}
    bl_description = 'Click on the mesh to place numbered landmark points'
    role: EnumProperty(items=[('SOURCE','Moving',''),('TARGET','Fixed','')])
    @classmethod
    def description(cls, context, properties):
        return ('Click on the %s to place numbered landmarks (%s). Mark the same recognisable '
                'features, in the same order, on both meshes: S1 matches T1, S2 matches T2. '
                'Use at least 3 points that are well spread out. Backspace removes the last '
                'point; Enter, Esc or right-click finishes' %
                (role_name(properties.role), 'S1, S2...' if properties.role == 'SOURCE' else 'T1, T2...'))
    @classmethod
    def poll(cls, context): return context.area is not None and context.area.type == 'VIEW_3D'
    def invoke(self, context, event):
        try:
            s = settings(context); no_preview(s)
            self._obj = s.source if self.role == 'SOURCE' else s.target; validate_object(self._obj)
            self._points = s.source_points if self.role == 'SOURCE' else s.target_points
            self._area = context.area
            self._region = next(r for r in context.area.regions if r.type == 'WINDOW')
            self._rv3d = context.space_data.region_3d
            self._tree = BVHTree.FromPolygons([Vector(v) for v in world_vertices(self._obj)],
                                             [list(p.vertices) for p in self._obj.data.polygons])
            self._inverse = self._obj.matrix_world.inverted(); self._closed = False
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}
        context.window.cursor_modal_set('CROSSHAIR')
        context.workspace.status_text_set('LMB adds; Backspace removes last; Enter/Esc/RMB finish; MMB orbit.')
        _RUNNING.add(self); context.window_manager.modal_handler_add(self); return {'RUNNING_MODAL'}
    def cleanup(self, context):
        if self._closed: return
        self._closed = True; _RUNNING.discard(self)
        context.window.cursor_modal_restore(); context.workspace.status_text_set(None); self._area.tag_redraw()
    def cancel(self, context): self.cleanup(context)
    def modal(self, context, event):
        if event.type in {'ESC','RIGHTMOUSE','RET','NUMPAD_ENTER'} and event.value == 'PRESS':
            self.cleanup(context); return {'FINISHED'}
        if event.type == 'BACK_SPACE' and event.value == 'PRESS':
            if len(self._points): self._points.remove(len(self._points)-1)
            self._area.tag_redraw(); return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE' and event.value == 'PRESS':
            x,y = event.mouse_x-self._region.x, event.mouse_y-self._region.y
            if 0 <= x < self._region.width and 0 <= y < self._region.height:
                origin = view3d_utils.region_2d_to_origin_3d(self._region,self._rv3d,(x,y))
                direction = view3d_utils.region_2d_to_vector_3d(self._region,self._rv3d,(x,y))
                hit,normal,index,distance = self._tree.ray_cast(origin,direction)
                if hit is not None: self._points.add().co = self._inverse @ hit; self._area.tag_redraw()
                else: self.report({'WARNING'},'No hit on configured mesh; other objects are ignored.')
            return {'RUNNING_MODAL'}
        if event.type in {'MIDDLEMOUSE','MOUSEMOVE','WHEELUPMOUSE','WHEELDOWNMOUSE'} or event.type.startswith('NDOF'):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


def pair_status(source_points, target_points):
    ns, nt = len(source_points), len(target_points)
    if ns == nt:
        return ('Pair %d: click a feature on the moving sherd OR the fixed mesh, then the same '
                'feature on the other. Backspace undoes; Enter/Esc/RMB finish.' % (ns + 1))
    if ns > nt:
        return ('S%d placed: now click the matching point on the FIXED mesh (T%d). Click the '
                'moving sherd again to move S%d. Backspace undoes.' % (ns, ns, ns))
    return ('T%d placed: now click the matching point on the MOVING sherd (S%d). Click the '
            'fixed mesh again to move T%d. Backspace undoes.' % (nt, nt, nt))


class SA_OT_pick_pairs(bpy.types.Operator):
    bl_idname = 'sherd_align.pick_pairs'; bl_label = 'Pick Landmark Pairs'
    bl_options = {'REGISTER', 'UNDO', 'BLOCKING'}
    bl_description = ('Place landmark pairs without switching mode. Click a feature on either '
                      'mesh, then the same feature on the other; the point goes to whichever '
                      'mesh is under the pointer. Backspace undoes; Enter, Esc or right-click '
                      'finishes')

    @classmethod
    def poll(cls, context):
        return context.area is not None and context.area.type == 'VIEW_3D'

    def invoke(self, context, event):
        try:
            s = settings(context); no_preview(s)
            validate_object(s.source); validate_object(s.target)
            if s.source == s.target:
                raise ValueError('Moving and fixed mesh must differ.')
            if abs(len(s.source_points) - len(s.target_points)) > 1:
                raise ValueError('S and T landmark counts differ by more than one. '
                                 'Clear the landmarks or use the single-mesh pick buttons to fix this.')
            self._items = {}
            for role, obj in (('SOURCE', s.source), ('TARGET', s.target)):
                tree = BVHTree.FromPolygons([Vector(v) for v in world_vertices(obj)],
                                            [list(p.vertices) for p in obj.data.polygons])
                self._items[role] = (obj, tree, obj.matrix_world.inverted())
            self._area = context.area
            self._region = next(r for r in context.area.regions if r.type == 'WINDOW')
            self._rv3d = context.space_data.region_3d
            self._history = []; self._hover_role = None; self._closed = False
        except Exception as e:
            self.report({'ERROR'}, str(e)); return {'CANCELLED'}
        context.window.cursor_modal_set('CROSSHAIR')
        self._refresh(context)
        _RUNNING.add(self); context.window_manager.modal_handler_add(self)
        return {'RUNNING_MODAL'}

    def _refresh(self, context):
        s = settings(context)
        text = pair_status(s.source_points, s.target_points)
        if self._hover_role:
            text += '  [Pointer is over the %s]' % role_name(self._hover_role)
        context.workspace.status_text_set(text)
        self._area.tag_redraw()

    def _inside(self, event):
        # Inside the viewport window and not over the sidebar, header or other UI regions.
        x, y = event.mouse_x - self._region.x, event.mouse_y - self._region.y
        if not (0 <= x < self._region.width and 0 <= y < self._region.height):
            return False
        for r in self._area.regions:
            if (r.type != 'WINDOW' and r.width > 1 and r.height > 1
                    and r.x <= event.mouse_x < r.x + r.width
                    and r.y <= event.mouse_y < r.y + r.height):
                return False
        return True

    def _ray(self, context, event):
        x, y = event.mouse_x - self._region.x, event.mouse_y - self._region.y
        origin = view3d_utils.region_2d_to_origin_3d(self._region, self._rv3d, (x, y))
        direction = view3d_utils.region_2d_to_vector_3d(self._region, self._rv3d, (x, y))
        best = None
        for role, (obj, tree, inverse) in self._items.items():
            if not obj.visible_get(view_layer=context.view_layer):
                continue
            hit, normal, index, distance = tree.ray_cast(origin, direction)
            if hit is not None and (best is None or distance < best[2]):
                best = (role, hit, distance)
        return best

    def _set_hover(self, context, best):
        _HOVER['co'] = best[1].copy() if best else None
        _HOVER['role'] = best[0] if best else None
        if _HOVER['role'] != self._hover_role:
            self._hover_role = _HOVER['role']; self._refresh(context)
        else:
            self._area.tag_redraw()

    def _place(self, context, role, hit):
        s = settings(context)
        own = s.source_points if role == 'SOURCE' else s.target_points
        other = s.target_points if role == 'SOURCE' else s.source_points
        local = self._items[role][2] @ hit
        if len(own) > len(other):
            own[len(own) - 1].co = local      # unpaired point: move it
        else:
            own.add().co = local              # starts a new pair or completes one
            self._history.append(role)
        self._refresh(context)

    def _undo(self, context):
        s = settings(context)
        cols = {'SOURCE': s.source_points, 'TARGET': s.target_points}
        if self._history:
            roles = [self._history.pop()]
        elif len(cols['SOURCE']) > len(cols['TARGET']):
            roles = ['SOURCE']
        elif len(cols['TARGET']) > len(cols['SOURCE']):
            roles = ['TARGET']
        else:
            roles = ['SOURCE', 'TARGET']      # nothing from this session: remove last pair
        for role in roles:
            if len(cols[role]):
                cols[role].remove(len(cols[role]) - 1)
        self._refresh(context)

    def cleanup(self, context):
        if self._closed: return
        self._closed = True; _RUNNING.discard(self)
        _HOVER['co'] = None; _HOVER['role'] = None
        context.window.cursor_modal_restore(); context.workspace.status_text_set(None)
        self._area.tag_redraw()

    def cancel(self, context):
        self.cleanup(context)

    def modal(self, context, event):
        if event.type in {'ESC', 'RIGHTMOUSE', 'RET', 'NUMPAD_ENTER'} and event.value == 'PRESS':
            s = settings(context)
            ns, nt = len(s.source_points), len(s.target_points)
            self.cleanup(context)
            if ns != nt:
                self.report({'WARNING'}, 'Unpaired landmark left (S: %d, T: %d). Complete the pair '
                            'or press the pick button and Backspace before previewing.' % (ns, nt))
            else:
                self.report({'INFO'}, '%d landmark pairs placed.' % ns)
            return {'FINISHED'}
        if event.type == 'MOUSEMOVE':
            self._set_hover(context, self._ray(context, event) if self._inside(event) else None)
            return {'PASS_THROUGH'}
        if event.type == 'BACK_SPACE' and event.value == 'PRESS':
            self._undo(context); return {'RUNNING_MODAL'}
        if event.type == 'LEFTMOUSE':
            if event.alt or not self._inside(event):
                return {'PASS_THROUGH'}
            if event.value == 'PRESS':
                best = self._ray(context, event)
                if best is None:
                    self.report({'WARNING'}, 'No hit on the moving sherd or the fixed mesh.')
                else:
                    self._place(context, best[0], best[1])
            return {'RUNNING_MODAL'}
        if (event.type in {'MIDDLEMOUSE', 'WHEELUPMOUSE', 'WHEELDOWNMOUSE', 'WHEELINMOUSE',
                           'WHEELOUTMOUSE', 'TRACKPADPAN', 'TRACKPADZOOM'}
                or event.type.startswith('NDOF')
                or (event.type.startswith('NUMPAD_') and event.type != 'NUMPAD_ENTER')):
            return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class SA_OT_clear(bpy.types.Operator):
    bl_idname = 'sherd_align.clear_points'; bl_label = 'Clear Landmarks'; bl_options = {'REGISTER','UNDO'}
    bl_description = 'Remove all landmark points from this mesh'
    role: EnumProperty(items=[('SOURCE','Moving',''),('TARGET','Fixed','')])
    @classmethod
    def description(cls, context, properties):
        return ('Remove ALL landmarks placed on the %s. Use this to start the landmark '
                'placement again. Does not move any mesh' % role_name(properties.role))
    def execute(self,context):
        try:
            s=settings(context); no_preview(s)
            (s.source_points if self.role=='SOURCE' else s.target_points).clear(); redraw(context); return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}


class SA_OT_capture(bpy.types.Operator):
    bl_idname = 'sherd_align.capture'; bl_label = 'Capture Fracture Faces'; bl_options = {'REGISTER','UNDO'}
    bl_description = 'Store the faces currently selected in Edit Mode as the fracture patch'
    role: EnumProperty(items=[('SOURCE','Moving',''),('TARGET','Fixed','')])
    @classmethod
    def description(cls, context, properties):
        return ('Manual ICP mode only. First select the fracture faces of the %s in Edit Mode, '
                'then press this to store them, then return to Object Mode. Do the same on '
                'the other mesh. Not needed in the nearby (automatic) modes' % role_name(properties.role))
    def execute(self,context):
        try:
            s=settings(context); no_preview(s); obj=s.source if self.role=='SOURCE' else s.target
            if not obj or obj.type!='MESH': raise ValueError('Choose this mesh first.')
            if obj.mode=='EDIT': obj.update_from_editmode()
            ids=[p.index for p in obj.data.polygons if p.select]
            if not ids: raise ValueError('Select fracture faces in Edit Mode first.')
            stamp=face_stamp(obj,ids); collection=s.source_faces if self.role=='SOURCE' else s.target_faces
            collection.clear()
            for i in ids: collection.add().index=i
            setattr(s,'source_stamp' if self.role=='SOURCE' else 'target_stamp',stamp)
            self.report({'INFO'},'Stored %d faces. Return to Object Mode.'%len(ids)); return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}


class SA_OT_landmarks(bpy.types.Operator):
    bl_idname = 'sherd_align.landmark_preview'; bl_label = 'Preview Landmark Alignment'; bl_options = {'REGISTER','UNDO'}
    bl_description = ('Rough alignment: move the moving sherd so its landmarks meet the matching '
                      'landmarks on the fixed mesh (rotation and translation only, no scaling). '
                      'Needs the same number of landmarks on both meshes, in the same order. '
                      'Shows a preview; then press Accept or Restore')
    def execute(self,context):
        try:
            s=settings(context); no_preview(s); validate_pair(s)
            if len(s.source_points)!=len(s.target_points): raise ValueError('Use equal landmark counts in matching order.')
            a=np.array([list(s.source.matrix_world@Vector(p.co)) for p in s.source_points])
            b=np.array([list(s.target.matrix_world@Vector(p.co)) for p in s.target_points])
            delta=rigid_fit(a,b); residual=stats(np.linalg.norm(transform_points(a,delta)-b,axis=1))
            report={'method':'rigid_landmarks','pairs':len(a),'landmark_residual':residual,
                    'source_landmarks_local':[list(p.co) for p in s.source_points],
                    'target_landmarks_local':[list(p.co) for p in s.target_points]}
            text='Landmarks: %d pairs\nRMS: %.6g BU\nMaximum: %.6g BU'%(len(a),residual['rms_BU'],residual['max_BU'])
            begin_preview(context,matrix_array(s.source.matrix_world),delta,report,text); return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}


class SA_OT_icp(bpy.types.Operator):
    bl_idname = 'sherd_align.icp_preview'; bl_label = 'Compute ICP Preview'; bl_options = {'REGISTER','UNDO','BLOCKING'}
    bl_description = ('Fine alignment (ICP): automatically refine the sherd position using the '
                      'surfaces chosen in ICP mode (rotation and translation only, no scaling). '
                      'Place the sherd roughly in position first. Shows a preview; press Esc to '
                      'cancel while it runs, then Accept or Restore')
    @classmethod
    def poll(cls,context): return context.area is not None and context.area.type=='VIEW_3D'
    def invoke(self,context,event):
        try:
            s=settings(context); no_preview(s); validate_pair(s)
            self._source,self._target=s.source,s.target
            self._base,self._target_world=matrix_array(s.source.matrix_world),matrix_array(s.target.matrix_world)
            self._icp_settings=operator_options(s)  # Never assign Blender's read-only Operator.options.
            self._meta={}; self._area=context.area; self._closed=False
            context.workspace.status_text_set('Preparing mesh geometry and local target region...')
            if s.icp_mode=='MANUAL':
                a=collect_geometry(s.source,s.source_faces,s.source_stamp)
                b=collect_geometry(s.target,s.target_faces,s.target_stamp)
                self._meta.update({'source_face_indices':[f.index for f in s.source_faces],
                                   'target_face_indices':[f.index for f in s.target_faces]})
            else:
                a=collect_geometry(s.source)
                radius=self._icp_settings['radius']; bounds=(a['vertices'].min(axis=0)-radius,a['vertices'].max(axis=0)+radius)
                b=collect_geometry(s.target,bounds=bounds)
                self._meta['fixed_initial_target_bounds_world']=[bounds[0].tolist(),bounds[1].tolist()]
            self._meta.update({'source_triangles':len(a['triangles']),'target_region_triangles':len(b['triangles'])})
            self._steps=registration_steps(a,b,self._icp_settings)
        except Exception as e:
            context.workspace.status_text_set(None); self.report({'ERROR'},str(e)); return {'CANCELLED'}
        self._timer=context.window_manager.event_timer_add(0.02,window=context.window)
        self._next_tick=0.0; context.window_manager.progress_begin(0,100)
        _RUNNING.add(self); context.window_manager.modal_handler_add(self); return {'RUNNING_MODAL'}
    def cleanup(self,context):
        if self._closed: return
        self._closed=True; _RUNNING.discard(self)
        if getattr(self,'_timer',None): context.window_manager.event_timer_remove(self._timer); self._timer=None
        context.window_manager.progress_end(); context.workspace.status_text_set(None)
        if getattr(self,'_steps',None): self._steps.close()
        self._area.tag_redraw()
    def cancel(self,context): self.cleanup(context)
    def modal(self,context,event):
        if event.type=='ESC' and event.value=='PRESS':
            self.cleanup(context); self.report({'INFO'},'ICP cancelled; no candidate transform applied.'); return {'CANCELLED'}
        # Blender 4.5 Event has no event.timer attribute. Gate TIMER events by elapsed time instead.
        if event.type=='TIMER':
            now=time.monotonic()
            if now<self._next_tick: return {'RUNNING_MODAL'}
            self._next_tick=now+0.02
            try:
                s=settings(context)
                if s.source!=self._source or s.target!=self._target: raise ValueError('Chosen meshes changed during ICP.')
                if not np.allclose(matrix_array(self._source.matrix_world),self._base) or not np.allclose(matrix_array(self._target.matrix_world),self._target_world):
                    raise ValueError('Object transform changed during ICP; cancelled.')
                item=next(self._steps); fraction=item['done']/max(1,item['total'])
                context.window_manager.progress_update(fraction*100)
                if item['phase']=='CHECK':
                    text='Checking all sherd vertices: %d/%d; %d nearby. Esc cancels.'%(item['done'],item['total'],item['eligible'])
                else:
                    text='ICP %d/%d; Esc cancels.'%(item['done'],item['total'])
                    if item['rms'] is not None: text+=' Retained RMS %.6g BU.'%item['rms']
                context.workspace.status_text_set(text)
            except StopIteration as done:
                try:
                    result=done.value; delta=result.pop('transform')
                    result.update(self._meta); result.update({'method':'rigid_nearest_triangle_icp','settings':self._icp_settings})
                    text='ICP: %d iterations\nStop: %s\nRetained RMS: %.6g BU\nSample S -> T RMS: %.6g BU\nRegion T -> S RMS: %.6g BU\nRetained: %d / %d samples'%(result['iterations_run'],result['stop_reason'],result['source_to_target_retained']['rms_BU'],result['source_to_target_all_samples']['rms_BU'],result['target_region_to_source']['rms_BU'],result['retained_pairs'],result['sample_count'])
                    if 'eligible_source_vertices_before_sampling' in result:
                        text+='\nNearby pool: %d / %d vertices'%(result['eligible_source_vertices_before_sampling'],result['source_surface_vertices_checked'])
                    begin_preview(context,self._base,delta,result,text)
                except Exception as e: self.cleanup(context); self.report({'ERROR'},str(e)); return {'CANCELLED'}
                self.cleanup(context); self.report({'INFO'},'ICP preview ready. Inspect before accepting.'); return {'FINISHED'}
            except Exception as e: self.cleanup(context); self.report({'ERROR'},str(e)); return {'CANCELLED'}
            return {'RUNNING_MODAL'}
        if event.type in {'MIDDLEMOUSE','MOUSEMOVE','WHEELUPMOUSE','WHEELDOWNMOUSE'} or event.type.startswith('NDOF'): return {'PASS_THROUGH'}
        return {'RUNNING_MODAL'}


class SA_OT_preview(bpy.types.Operator):
    bl_idname = 'sherd_align.preview_action'; bl_label = 'Resolve Preview'; bl_options = {'REGISTER','UNDO'}
    bl_description = 'Accept or restore the previewed position of the moving sherd'
    action: EnumProperty(items=[('ACCEPT','Accept',''),('RESTORE','Restore','')])
    @classmethod
    def description(cls, context, properties):
        if properties.action == 'ACCEPT':
            return ('Accept: keep the moving sherd at the previewed position and finish this '
                    'step. You can then run another alignment or export the report')
        return ('Restore: put the moving sherd back exactly where it was before the preview, '
                'and discard the previewed alignment')
    def execute(self,context):
        try:
            s=settings(context)
            if not s.preview_active: raise ValueError('No active preview.')
            obj=s.preview_source
            if not obj: raise ValueError('Preview object deleted; undo deletion first.')
            if obj.mode!='OBJECT': raise ValueError('Return preview mesh to Object Mode.')
            if self.action=='RESTORE':
                obj.matrix_world=Matrix(np.asarray(s.original_world).reshape(4,4).tolist()); context.view_layer.update()
                verify_transform(obj,np.asarray(s.original_world).reshape(4,4))
            else: verify_transform(obj,np.asarray(s.preview_world).reshape(4,4))
            if s.report_json:
                report=json.loads(s.report_json); report['status']='accepted' if self.action=='ACCEPT' else 'restored'; s.report_json=json.dumps(report,indent=2)
            s.preview_active=False; s.preview_source=None; redraw(context); return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}


class SA_OT_export(bpy.types.Operator,ExportHelper):
    bl_idname = 'sherd_align.export_report'; bl_label = 'Export Fit Report'; filename_ext='.json'
    bl_description = ('Save the last fit as a JSON file: settings, transforms and error statistics. '
                      'Keep it with your scan records. A low error alone does not prove that two '
                      'pieces join')
    filter_glob: StringProperty(default='*.json',options={'HIDDEN'})
    def execute(self,context):
        try:
            text=settings(context).report_json
            if not text: raise ValueError('Compute a fit first.')
            with open(self.filepath,'w',encoding='utf-8') as handle: handle.write(text+'\n')
            return {'FINISHED'}
        except Exception as e: self.report({'ERROR'},str(e)); return {'CANCELLED'}


def draw_points():
    c=bpy.context
    if not c.area or c.area.type!='VIEW_3D' or not hasattr(c.scene,'sherd_alignment'): return
    s=settings(c)
    if not s.show_landmarks: return
    shader=gpu.shader.from_builtin('UNIFORM_COLOR'); gpu.state.depth_test_set('NONE'); gpu.state.point_size_set(8)
    try:
        for obj,points,color in ((s.source,s.source_points,(1,.45,.08,1)),(s.target,s.target_points,(.05,.8,1,1))):
            if obj and len(points) and obj.visible_get(view_layer=c.view_layer):
                batch=batch_for_shader(shader,'POINTS',{'pos':[obj.matrix_world@Vector(p.co) for p in points]})
                shader.bind(); shader.uniform_float('color',color); batch.draw(shader)
    finally: gpu.state.point_size_set(1); gpu.state.depth_test_set('NONE')


def draw_labels():
    c=bpy.context
    if not c.area or c.area.type!='VIEW_3D' or not hasattr(c.scene,'sherd_alignment') or not c.region_data: return
    s=settings(c)
    if not s.show_landmarks: return
    blf.size(0,12)
    for obj,points,prefix,color in ((s.source,s.source_points,'S',(1,.45,.08,1)),(s.target,s.target_points,'T',(.05,.8,1,1))):
        if not obj or not obj.visible_get(view_layer=c.view_layer): continue
        blf.color(0,*color)
        for i,p in enumerate(points):
            screen=view3d_utils.location_3d_to_region_2d(c.region,c.region_data,obj.matrix_world@Vector(p.co))
            if screen is not None: blf.position(0,screen.x+9,screen.y+4,0); blf.draw(0,'%s%d'%(prefix,i+1))


def draw_hover():
    co, role = _HOVER['co'], _HOVER['role']
    if co is None: return
    color = (1, .45, .08, 1) if role == 'SOURCE' else (.05, .8, 1, 1)
    shader = gpu.shader.from_builtin('UNIFORM_COLOR')
    gpu.state.depth_test_set('NONE'); gpu.state.point_size_set(14)
    try:
        batch = batch_for_shader(shader, 'POINTS', {'pos': [co]})
        shader.bind(); shader.uniform_float('color', color); batch.draw(shader)
    finally:
        gpu.state.point_size_set(1)


class SA_PT_panel(bpy.types.Panel):
    bl_label='Sherd Alignment 0.2.3'; bl_idname='SA_PT_panel'
    bl_space_type='VIEW_3D'; bl_region_type='UI'; bl_category='Sherd Align'
    def draw(self,context):
        l=self.layout; s=settings(context); l.label(text='Rotation + translation only',icon='LOCKED')
        l.label(text='Distances are Blender units (BU).'); setup=l.column(); setup.enabled=not s.preview_active
        setup.label(text='1. Meshes and landmarks (rough alignment)')
        for role,prop,title in (('SOURCE','source','Moving sherd (S)'),('TARGET','target','Fixed mesh / complete pot (T)')):
            b=setup.box(); b.label(text=title); b.prop(s,prop); b.operator('sherd_align.assign',text='Use Active Mesh').role=role
            points=s.source_points if role=='SOURCE' else s.target_points
            r=b.row(align=True); r.operator('sherd_align.pick',text='Pick %s landmarks (%d)'%(role[0],len(points))).role=role
            r.operator('sherd_align.clear_points',text='',icon='TRASH').role=role
            if s.icp_mode=='MANUAL':
                faces=s.source_faces if role=='SOURCE' else s.target_faces
                b.operator('sherd_align.capture',text='Capture fracture faces (%d)'%len(faces)).role=role
        setup.operator('sherd_align.pick_pairs', icon='SNAP_VERTEX',
                       text='Pick landmark pairs (S%d / T%d)' % (len(s.source_points), len(s.target_points)))
        setup.label(text='S1 matches T1, S2 matches T2, etc.')
        setup.operator('sherd_align.landmark_preview',icon='ORIENTATION_GLOBAL')
        setup.label(text='2. Refine with ICP (fine alignment)')
        b=setup.box(); b.prop(s,'icp_mode')
        if s.icp_mode!='MANUAL':
            b.label(text='No face selection required.')
            b.label(text='Check nearby vertices BEFORE sampling.')
            b.label(text='Positive search radius is required.')
            b.prop(s,'local_normal_filter')
            b.label(text='Normals: same direction' if s.icp_mode=='LOCAL_POT' else 'Normals: opposing directions')
        else:
            b.label(text='Capture patches; return to Object Mode.'); b.prop(s,'opposite_normals')
        for prop in ('max_distance','max_correction','samples','iterations','keep_fraction','tolerance'): b.prop(s,prop)
        if s.icp_mode!='MANUAL': b.label(text='Correction = radius when limit is zero.')
        b.prop(s,'normal_angle'); b.operator('sherd_align.icp_preview',icon='MOD_SHRINKWRAP')
        l.prop(s,'show_landmarks')
        if s.preview_active:
            b=l.box(); b.label(text='3. PREVIEW: inspect, then choose',icon='INFO'); r=b.row(align=True)
            r.operator('sherd_align.preview_action',text='Accept',icon='CHECKMARK').action='ACCEPT'
            r.operator('sherd_align.preview_action',text='Restore',icon='LOOP_BACK').action='RESTORE'
        if s.report_text:
            b=l.box(); b.label(text='Last fit: not proof of correspondence')
            for line in s.report_text.splitlines(): b.label(text=line)
            b.operator('sherd_align.export_report',icon='EXPORT')
        l.label(text='Work on copies. No collision checking.')


_CLASSES=(SA_Point,SA_Face,SA_Settings,SA_OT_assign,SA_OT_pick,SA_OT_pick_pairs,SA_OT_clear,
          SA_OT_capture,SA_OT_landmarks,SA_OT_icp,SA_OT_preview,SA_OT_export,SA_PT_panel)


def register():
    for cls in _CLASSES: bpy.utils.register_class(cls)
    bpy.types.Scene.sherd_alignment=PointerProperty(type=SA_Settings)
    _HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(draw_points,(),'WINDOW','POST_VIEW'))
    _HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(draw_labels,(),'WINDOW','POST_PIXEL'))
    _HANDLES.append(bpy.types.SpaceView3D.draw_handler_add(draw_hover,(),'WINDOW','POST_VIEW'))


def unregister():
    for op in tuple(_RUNNING):
        try: op.cleanup(bpy.context)
        except Exception: pass
    for handle in _HANDLES: bpy.types.SpaceView3D.draw_handler_remove(handle,'WINDOW')
    _HANDLES.clear()
    if hasattr(bpy.types.Scene,'sherd_alignment'): del bpy.types.Scene.sherd_alignment
    for cls in reversed(_CLASSES): bpy.utils.unregister_class(cls)


if __name__=='__main__':
    register()
