"""
gz_markers.py

Gazebo Harmonic visual marker helpers for the navigation benchmark.
All calls use `gz service` with inline SDF — no temp files needed.

Public API
----------
    spawn_start_goal(spawn_xy, goal_xy)   — red cylinder at spawn, green at goal
    spawn_path(path_xy, n=25)             — blue discs along the planned path
    clear_all()                           — delete all benchmark markers
"""

import math, subprocess, threading, sys

WORLD       = 'empty_room'
_N_PATH_DOTS = 25


# ── gz service wrappers ───────────────────────────────────────────────────────

def _gz_svc(service, reqtype, reptype, req, timeout_ms=5000):
    try:
        result = subprocess.run(
            ['gz', 'service', '-s', service,
             '--reqtype', reqtype,
             '--reptype', reptype,
             '--timeout', str(timeout_ms),
             '--req', req],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0 and result.stderr:
            print(f'[gz_markers] WARN {service}: {result.stderr.strip()}',
                  file=sys.stderr)
    except FileNotFoundError:
        print('[gz_markers] ERROR: gz command not found', file=sys.stderr)
    except Exception as exc:
        print(f'[gz_markers] ERROR {service}: {exc}', file=sys.stderr)


def _delete(name: str) -> None:
    _gz_svc(
        f'/world/{WORLD}/remove',
        'gz.msgs.Entity',
        'gz.msgs.Boolean',
        f'name: "{name}" type: 2',   # type 2 = MODEL
    )


def _spawn(name: str, sdf_content: str) -> None:
    """Spawn model using inline SDF (no temp file)."""
    # Collapse all whitespace to single spaces, then escape double-quotes
    # so the SDF is a valid string inside a protobuf text-format field.
    single = ' '.join(sdf_content.split())
    escaped = single.replace('\\', '\\\\').replace('"', '\\"')
    _gz_svc(
        f'/world/{WORLD}/create',
        'gz.msgs.EntityFactory',
        'gz.msgs.Boolean',
        f'sdf: "{escaped}" name: "{name}" allow_renaming: false',
    )


# ── SDF builders ─────────────────────────────────────────────────────────────

def _cylinder_sdf(name: str, x: float, y: float,
                  r: float, g: float, b: float,
                  radius: float, height: float) -> str:
    z = height / 2.0
    # Full emissive = glows in any lighting. Specular required for Ogre2 to render.
    return (
        f'<?xml version="1.0"?>'
        f'<sdf version="1.9">'
        f'<model name="{name}">'
        f'<static>true</static>'
        f'<pose>{x:.4f} {y:.4f} {z:.4f} 0 0 0</pose>'
        f'<link name="link">'
        f'<visual name="vis">'
        f'<geometry>'
        f'<cylinder><radius>{radius:.4f}</radius><length>{height:.4f}</length></cylinder>'
        f'</geometry>'
        f'<material>'
        f'<ambient>{r:.2f} {g:.2f} {b:.2f} 1</ambient>'
        f'<diffuse>{r:.2f} {g:.2f} {b:.2f} 1</diffuse>'
        f'<specular>0.3 0.3 0.3 1</specular>'
        f'<emissive>{r:.2f} {g:.2f} {b:.2f} 1</emissive>'
        f'</material>'
        f'</visual>'
        f'</link>'
        f'</model>'
        f'</sdf>'
    )


# ── Public API ────────────────────────────────────────────────────────────────

def spawn_start_goal(spawn_xy: tuple, goal_xy: tuple) -> None:
    """Spawn a red cylinder at spawn and a green cylinder at goal."""
    _delete('marker_spawn')
    _delete('marker_goal')
    _spawn('marker_spawn',
           _cylinder_sdf('marker_spawn', spawn_xy[0], spawn_xy[1],
                         0.9, 0.1, 0.1, radius=0.10, height=0.60))
    _spawn('marker_goal',
           _cylinder_sdf('marker_goal', goal_xy[0], goal_xy[1],
                         0.1, 0.9, 0.1, radius=0.10, height=0.60))


def spawn_path(path_xy: list, n: int = _N_PATH_DOTS) -> None:
    """Delete old path discs and spawn new evenly-spaced ones along path_xy."""
    for i in range(n):
        _delete(f'path_dot_{i}')

    if len(path_xy) < 2:
        return

    segs = [math.hypot(path_xy[i+1][0] - path_xy[i][0],
                       path_xy[i+1][1] - path_xy[i][1])
            for i in range(len(path_xy) - 1)]
    total = sum(segs)
    if total < 1e-3:
        return

    spacing = total / max(n - 1, 1)
    pts = [path_xy[0]]
    acc = 0.0
    for i, seg_len in enumerate(segs):
        while acc + spacing <= seg_len + 1e-9 and len(pts) < n:
            acc += spacing
            t = acc / max(seg_len, 1e-9)
            pts.append((path_xy[i][0] + t * (path_xy[i+1][0] - path_xy[i][0]),
                        path_xy[i][1] + t * (path_xy[i+1][1] - path_xy[i][1])))
        acc -= seg_len
        if len(pts) >= n:
            break

    # Append the true endpoint only if there is room and it is not already
    # the last dot — avoids a duplicate final disc and never silently
    # truncates the endpoint.
    last = path_xy[-1]
    if (len(pts) < n
            and math.hypot(last[0] - pts[-1][0], last[1] - pts[-1][1]) > 1e-6):
        pts.append(last)

    for idx, (px, py) in enumerate(pts[:n]):
        _spawn(f'path_dot_{idx}',
               _cylinder_sdf(f'path_dot_{idx}', px, py,
                             0.0, 0.55, 1.0, radius=0.06, height=0.30))


def clear_all() -> None:
    """Remove all benchmark visual markers.

    Clears a few extra dot indices beyond _N_PATH_DOTS in case a prior call
    spawned more (e.g. with a larger n) — deleting a non-existent model is a
    harmless no-op."""
    _delete('marker_spawn')
    _delete('marker_goal')
    for i in range(_N_PATH_DOTS + 5):
        _delete(f'path_dot_{i}')


def spawn_start_goal_async(spawn_xy: tuple, goal_xy: tuple) -> None:
    threading.Thread(target=spawn_start_goal, args=(spawn_xy, goal_xy),
                     daemon=True).start()


def spawn_path_async(path_xy: list) -> None:
    threading.Thread(target=spawn_path, args=(path_xy,), daemon=True).start()
