"""
RRT Batch Testing Program for Success Rate Analysis
Based on insertmap_2d_rigid_rrt.py
Features:
1. PNG map only (no preset maps)
2. Configurable test iterations
3. Statistics: success rate, planning time, path length
4. Optional visualization (plot=True/False)
"""

import numpy as np
import math
import random
import time
import cv2
from typing import List, Tuple, Optional
from dataclasses import dataclass
import json
from datetime import datetime

# Pygame import (optional for visualization)
try:
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print("⚠️  Warning: pygame not available. Visualization disabled.")


@dataclass
class Config:
    """Configuration in C-space (x, y, theta)"""
    x: float
    y: float
    theta: float

    def distance_to(self, other: 'Config') -> float:
        """Calculate distance to another configuration"""
        dx = self.x - other.x
        dy = self.y - other.y
        dtheta = abs(self.theta - other.theta)
        dtheta = min(dtheta, 2 * math.pi - dtheta)
        return math.sqrt(dx**2 + dy**2 + (dtheta * 30)**2)


class MapImage:
    """Image map class for loading external maps"""
    def __init__(self, image_path: str, target_width: int, target_height: int):
        """Load and process image map"""
        self.original = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if self.original is None:
            raise ValueError(f"Cannot read image: {image_path}")

        self.image = cv2.resize(self.original, (target_width, target_height))
        _, self.binary = cv2.threshold(self.image, 128, 255, cv2.THRESH_BINARY)

        self.width = target_width
        self.height = target_height

        # Create pygame surface if available
        if PYGAME_AVAILABLE:
            rgb_image = cv2.cvtColor(self.image, cv2.COLOR_GRAY2RGB)
            self.surface = pygame.surfarray.make_surface(rgb_image.swapaxes(0, 1))
        else:
            self.surface = None

    def is_occupied(self, x: float, y: float) -> bool:
        """Check if a point is in an obstacle"""
        x_int = int(x)
        y_int = int(y)

        if x_int < 0 or x_int >= self.width or y_int < 0 or y_int >= self.height:
            return True

        return self.binary[y_int, x_int] < 128


class Triangle:
    """Triangle class for decomposed polygons"""
    def __init__(self, v0: Tuple[float, float], v1: Tuple[float, float], v2: Tuple[float, float]):
        self.vertices = [v0, v1, v2]


class PolygonGeometry:
    """Geometry utility class"""

    @staticmethod
    def compute_area(vertices: List[Tuple[float, float]]) -> float:
        """Compute polygon area"""
        n = len(vertices)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            area += vertices[i][0] * vertices[j][1]
            area -= vertices[j][0] * vertices[i][1]
        return area / 2.0

    @staticmethod
    def is_ccw(vertices: List[Tuple[float, float]]) -> bool:
        """Check if polygon is counter-clockwise"""
        return PolygonGeometry.compute_area(vertices) > 0

    @staticmethod
    def ensure_ccw(vertices: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Ensure polygon is counter-clockwise"""
        if not PolygonGeometry.is_ccw(vertices):
            return list(reversed(vertices))
        return vertices

    @staticmethod
    def cross_product_2d(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        """Compute 2D cross product"""
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    @staticmethod
    def is_convex_vertex(vertices: List[Tuple[float, float]], index: int) -> bool:
        """Check if vertex is convex"""
        n = len(vertices)
        prev_idx = (index - 1) % n
        next_idx = (index + 1) % n

        cross = PolygonGeometry.cross_product_2d(
            vertices[prev_idx],
            vertices[index],
            vertices[next_idx]
        )
        return cross > 0

    @staticmethod
    def point_in_triangle(p: Tuple[float, float],
                          a: Tuple[float, float],
                          b: Tuple[float, float],
                          c: Tuple[float, float]) -> bool:
        """Check if point is in triangle"""
        d1 = PolygonGeometry.cross_product_2d(p, a, b)
        d2 = PolygonGeometry.cross_product_2d(p, b, c)
        d3 = PolygonGeometry.cross_product_2d(p, c, a)

        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)

        return not (has_neg and has_pos)

    @staticmethod
    def is_ear(vertices: List[Tuple[float, float]], index: int) -> bool:
        """Improved ear detection"""
        n = len(vertices)

        if not PolygonGeometry.is_convex_vertex(vertices, index):
            return False

        prev_idx = (index - 1) % n
        next_idx = (index + 1) % n

        v_prev = vertices[prev_idx]
        v_curr = vertices[index]
        v_next = vertices[next_idx]

        for i in range(n):
            if i in [prev_idx, index, next_idx]:
                continue

            if PolygonGeometry.point_in_triangle(vertices[i], v_prev, v_curr, v_next):
                return False

        return True


class Polygon:
    """Polygon class - supports concave polygons"""
    def __init__(self, x: float, y: float, theta: float, vertices: List[Tuple[float, float]]):
        self.x = x
        self.y = y
        self.theta = theta
        self.vertices = vertices

        self.vertices = PolygonGeometry.ensure_ccw(self.vertices)
        self.triangles = self._triangulate_improved()

    def _triangulate_improved(self) -> List[Triangle]:
        """Improved ear clipping triangulation algorithm"""
        n = len(self.vertices)

        if n < 3:
            return []

        if n == 3:
            return [Triangle(self.vertices[0], self.vertices[1], self.vertices[2])]

        triangles = []
        vertices = self.vertices.copy()

        max_iterations = n * 2
        iteration = 0

        while len(vertices) > 3 and iteration < max_iterations:
            iteration += 1
            ear_found = False

            for i in range(len(vertices)):
                if PolygonGeometry.is_ear(vertices, i):
                    prev_idx = (i - 1) % len(vertices)
                    next_idx = (i + 1) % len(vertices)

                    triangles.append(Triangle(
                        vertices[prev_idx],
                        vertices[i],
                        vertices[next_idx]
                    ))

                    vertices.pop(i)
                    ear_found = True
                    break

            if not ear_found:
                break

        if len(vertices) == 3:
            triangles.append(Triangle(vertices[0], vertices[1], vertices[2]))
        elif len(vertices) > 3:
            for i in range(1, len(vertices) - 1):
                triangles.append(Triangle(vertices[0], vertices[i], vertices[i + 1]))

        return triangles

    def get_global_vertices(self) -> List[Tuple[float, float]]:
        """Convert to global coordinates"""
        global_vertices = []
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)

        for vx, vy in self.vertices:
            rotated_x = vx * cos_theta - vy * sin_theta
            rotated_y = vx * sin_theta + vy * cos_theta
            global_x = self.x + rotated_x
            global_y = self.y + rotated_y
            global_vertices.append((global_x, global_y))

        return global_vertices

    def get_global_triangles(self) -> List[List[Tuple[float, float]]]:
        """Get triangles in global coordinates"""
        global_triangles = []
        cos_theta = math.cos(self.theta)
        sin_theta = math.sin(self.theta)

        for tri in self.triangles:
            global_tri = []
            for vx, vy in tri.vertices:
                rotated_x = vx * cos_theta - vy * sin_theta
                rotated_y = vx * sin_theta + vy * cos_theta

                global_x = self.x + rotated_x
                global_y = self.y + rotated_y
                global_tri.append((global_x, global_y))
            global_triangles.append(global_tri)

        return global_triangles

    def set_config(self, config: Config):
        """Set configuration"""
        self.x = config.x
        self.y = config.y
        self.theta = config.theta


class ConcavePolygonDecomposer:
    """Concave polygon decomposer"""

    @staticmethod
    def is_simple_enough(vertices: List[Tuple[float, float]], max_vertices: int = 12) -> bool:
        return len(vertices) <= max_vertices

    @staticmethod
    def decompose_complex_polygon(vertices: List[Tuple[float, float]]) -> List[List[Tuple[float, float]]]:
        """Decompose a complex concave polygon into simpler ones"""
        if ConcavePolygonDecomposer.is_simple_enough(vertices):
            return [vertices]

        n = len(vertices)
        best_split = None
        max_dist = 0

        for i in range(n):
            for j in range(i + 2, n):
                if j == (i + n - 1) % n:
                    continue

                dx = vertices[j][0] - vertices[i][0]
                dy = vertices[j][1] - vertices[i][1]
                dist = math.sqrt(dx**2 + dy**2)

                if ConcavePolygonDecomposer._is_valid_diagonal(vertices, i, j):
                    if dist > max_dist:
                        max_dist = dist
                        best_split = (i, j)

        if best_split is None:
            return [vertices]

        i, j = best_split

        poly1 = vertices[i:j+1]
        poly2 = vertices[j:] + vertices[:i+1]

        result = []
        result.extend(ConcavePolygonDecomposer.decompose_complex_polygon(poly1))
        result.extend(ConcavePolygonDecomposer.decompose_complex_polygon(poly2))

        return result

    @staticmethod
    def _is_valid_diagonal(vertices: List[Tuple[float, float]], i: int, j: int) -> bool:
        """Check if diagonal is valid"""
        n = len(vertices)
        p1, p2 = vertices[i], vertices[j]

        for k in range(n):
            if k in [i, j, (i-1)%n, (i+1)%n, (j-1)%n, (j+1)%n]:
                continue

            next_k = (k + 1) % n
            p3, p4 = vertices[k], vertices[next_k]

            if ConcavePolygonDecomposer._segments_intersect(p1, p2, p3, p4):
                return False

        return True

    @staticmethod
    def _segments_intersect(p1: Tuple[float, float], p2: Tuple[float, float],
                            p3: Tuple[float, float], p4: Tuple[float, float]) -> bool:
        """Check if two line segments intersect"""
        def ccw(A, B, C):
            return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

        return ccw(p1,p3,p4) != ccw(p2,p3,p4) and ccw(p1,p2,p3) != ccw(p1,p2,p4)


class CollisionDetector:
    """Collision detector - using SAT with optional safety margin"""

    @staticmethod
    def get_axes(vertices: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
        """Get normal vector axes of polygon"""
        axes = []
        n = len(vertices)
        for i in range(n):
            v1 = vertices[i]
            v2 = vertices[(i + 1) % n]
            edge = (v2[0] - v1[0], v2[1] - v1[1])
            normal = (-edge[1], edge[0])
            length = math.sqrt(normal[0]**2 + normal[1]**2)
            if length > 1e-6:
                axes.append((normal[0] / length, normal[1] / length))

        unique_axes = []
        for axis in axes:
            is_unique = True
            for u_axis in unique_axes:
                dot_product = abs(axis[0] * u_axis[0] + axis[1] * u_axis[1])
                if dot_product > 0.999:
                    is_unique = False
                    break
            if is_unique:
                unique_axes.append(axis)

        return unique_axes

    @staticmethod
    def project(vertices: List[Tuple[float, float]], axis: Tuple[float, float]) -> Tuple[float, float]:
        """Project polygon onto axis"""
        projections = [v[0] * axis[0] + v[1] * axis[1] for v in vertices]
        return min(projections), max(projections)

    @staticmethod
    def project_with_margin(vertices: List[Tuple[float, float]],
                           axis: Tuple[float, float],
                           margin: float) -> Tuple[float, float]:
        """Project polygon onto axis with safety margin expansion"""
        projections = [v[0] * axis[0] + v[1] * axis[1] for v in vertices]
        min_proj = min(projections)
        max_proj = max(projections)
        return min_proj - margin, max_proj + margin

    @staticmethod
    def check_triangle_collision(tri1: List[Tuple[float, float]],
                                 tri2: List[Tuple[float, float]],
                                 safety_margin: float = 0.0) -> bool:
        """SAT collision detection with optional safety margin"""
        axes = CollisionDetector.get_axes(tri1) + CollisionDetector.get_axes(tri2)

        for axis in axes:
            if safety_margin > 0:
                min1, max1 = CollisionDetector.project_with_margin(tri1, axis, safety_margin)
                min2, max2 = CollisionDetector.project(tri2, axis)
            else:
                min1, max1 = CollisionDetector.project(tri1, axis)
                min2, max2 = CollisionDetector.project(tri2, axis)

            if max1 < min2 or max2 < min1:
                return False

        return True

    @staticmethod
    def check_collision(poly1: Polygon, poly2: Polygon, safety_margin: float = 0.0) -> bool:
        """Collision detection with optional safety margin"""
        tri1_list = poly1.get_global_triangles()
        tri2_list = poly2.get_global_triangles()

        for tri1 in tri1_list:
            for tri2 in tri2_list:
                if CollisionDetector.check_triangle_collision(tri1, tri2, safety_margin):
                    return True

        return False

    @staticmethod
    def check_collision_with_image(robot: Polygon, map_image: MapImage,
                                   safety_margin: float = 0.0) -> bool:
        """Collision detection with image map"""
        vertices = robot.get_global_vertices()

        if safety_margin > 0:
            margin_int = int(safety_margin)

            for vx, vy in vertices:
                for dx in range(-margin_int, margin_int + 1):
                    for dy in range(-margin_int, margin_int + 1):
                        if dx*dx + dy*dy <= safety_margin*safety_margin:
                            check_x = vx + dx
                            check_y = vy + dy
                            if map_image.is_occupied(check_x, check_y):
                                return True

            for i in range(len(vertices)):
                v1 = vertices[i]
                v2 = vertices[(i + 1) % len(vertices)]

                edge_length = math.sqrt((v2[0]-v1[0])**2 + (v2[1]-v1[1])**2)
                num_samples = max(5, int(edge_length / 2))

                for t in np.linspace(0, 1, num_samples):
                    x = v1[0] + t * (v2[0] - v1[0])
                    y = v1[1] + t * (v2[1] - v1[1])

                    for dx in range(-margin_int, margin_int + 1):
                        for dy in range(-margin_int, margin_int + 1):
                            if dx*dx + dy*dy <= safety_margin*safety_margin:
                                check_x = x + dx
                                check_y = y + dy
                                if map_image.is_occupied(check_x, check_y):
                                    return True
        else:
            for vx, vy in vertices:
                check_x = int(round(vx))
                check_y = int(round(vy))
                if map_image.is_occupied(check_x, check_y):
                    return True

            for i in range(len(vertices)):
                v1 = vertices[i]
                v2 = vertices[(i + 1) % len(vertices)]

                edge_length = math.sqrt((v2[0]-v1[0])**2 + (v2[1]-v1[1])**2)
                num_samples = max(5, int(edge_length) + 1)

                for j in range(num_samples):
                    t = j / (num_samples - 1) if num_samples > 1 else 0
                    x = int(round(v1[0] + t * (v2[0] - v1[0])))
                    y = int(round(v1[1] + t * (v2[1] - v1[1])))
                    if map_image.is_occupied(x, y):
                        return True

            center_x = int(round(robot.x))
            center_y = int(round(robot.y))
            if map_image.is_occupied(center_x, center_y):
                return True

        return False


class RRTNode:
    """RRT node"""
    def __init__(self, config: Config, parent: Optional['RRTNode'] = None):
        self.config = config
        self.parent = parent
        self.children = []

    def add_child(self, child: 'RRTNode'):
        self.children.append(child)


class RRTPlanner:
    """RRT path planner"""

    def __init__(self, robot_vertices: List[Tuple[float, float]],
                 obstacles: List[Polygon],
                 workspace_bounds: Tuple[float, float, float, float],
                 max_iterations: int = 1000,
                 step_size: float = 30.0,
                 goal_sample_rate: float = 0.1,
                 planning_safety_margin: float = 6.0):
        self.robot_vertices = robot_vertices
        self.obstacles = obstacles
        self.workspace_bounds = workspace_bounds
        self.max_iterations = max_iterations
        self.step_size = step_size
        self.goal_sample_rate = goal_sample_rate
        self.planning_safety_margin = planning_safety_margin

        self.nodes = []
        self.path = []

    def sample_config(self, goal_config: Config) -> Config:
        """Sample a random configuration"""
        if random.random() < self.goal_sample_rate:
            return Config(goal_config.x, goal_config.y, goal_config.theta)

        x = random.uniform(self.workspace_bounds[0], self.workspace_bounds[1])
        y = random.uniform(self.workspace_bounds[2], self.workspace_bounds[3])
        theta = random.uniform(-math.pi, math.pi)

        return Config(x, y, theta)

    def nearest_node(self, config: Config) -> RRTNode:
        """Find the nearest node in the RRT tree"""
        min_dist = float('inf')
        nearest = self.nodes[0]

        for node in self.nodes:
            dist = node.config.distance_to(config)
            if dist < min_dist:
                min_dist = dist
                nearest = node

        return nearest

    def steer(self, from_config: Config, to_config: Config) -> Config:
        """Steer from one config towards another"""
        dist = from_config.distance_to(to_config)

        if dist <= self.step_size:
            return to_config

        ratio = self.step_size / dist
        new_x = from_config.x + ratio * (to_config.x - from_config.x)
        new_y = from_config.y + ratio * (to_config.y - from_config.y)

        dtheta = to_config.theta - from_config.theta
        if dtheta > math.pi:
            dtheta -= 2 * math.pi
        elif dtheta < -math.pi:
            dtheta += 2 * math.pi

        new_theta = from_config.theta + ratio * dtheta
        new_theta = math.atan2(math.sin(new_theta), math.cos(new_theta))

        return Config(new_x, new_y, new_theta)

    def is_collision_free(self, config: Config) -> bool:
        """Check collision with planning safety margin"""
        robot = Polygon(config.x, config.y, config.theta, self.robot_vertices)

        vertices = robot.get_global_vertices()
        for vx, vy in vertices:
            if (vx < self.workspace_bounds[0] or vx > self.workspace_bounds[1] or
                vy < self.workspace_bounds[2] or vy > self.workspace_bounds[3]):
                return False

        for obs in self.obstacles:
            if CollisionDetector.check_collision(robot, obs, self.planning_safety_margin):
                return False

        return True

    def is_path_collision_free(self, from_config: Config, to_config: Config, steps: int = 100) -> bool:
        """Check path collision with planning safety margin"""
        d_x = to_config.x - from_config.x
        d_y = to_config.y - from_config.y

        d_theta = to_config.theta - from_config.theta
        if d_theta > math.pi:
            d_theta -= 2 * math.pi
        elif d_theta < -math.pi:
            d_theta += 2 * math.pi

        for i in range(steps + 1):
            t = i / steps
            config = Config(
                x=from_config.x + t * d_x,
                y=from_config.y + t * d_y,
                theta=from_config.theta + t * d_theta
            )
            if not self.is_collision_free(config):
                return False
        return True

    def find_nearest_valid_config(self, initial_config: Config, max_attempts: int = 1000, max_radius: float = 150.0) -> Optional[Config]:
        """Find nearest collision-free configuration"""
        if self.is_collision_free(initial_config):
            return initial_config

        best_config = None
        min_dist = float('inf')

        for i in range(1, max_attempts + 1):
            radius = random.uniform(0, max_radius)
            angle = random.uniform(0, 2 * math.pi)

            new_x = initial_config.x + radius * math.cos(angle)
            new_y = initial_config.y + radius * math.sin(angle)
            new_theta = initial_config.theta

            candidate_config = Config(new_x, new_y, new_theta)

            if self.is_collision_free(candidate_config):
                dist = initial_config.distance_to(candidate_config)
                if dist < min_dist:
                    min_dist = dist
                    best_config = candidate_config

                    if dist < 10.0:
                        return best_config

        return best_config

    def plan(self, start_config: Config, goal_config: Config) -> Tuple[List[Config], int]:
        """Plan path with safety margin. Returns (path, iterations_used)"""
        adjusted_start_config = self.find_nearest_valid_config(start_config)

        if adjusted_start_config is None:
            return [], 0

        start_config = adjusted_start_config

        if not self.is_collision_free(goal_config):
            return [], 0

        self.nodes = [RRTNode(start_config)]
        self.path = []

        for i in range(self.max_iterations):
            rand_config = self.sample_config(goal_config)
            nearest = self.nearest_node(rand_config)
            new_config = self.steer(nearest.config, rand_config)

            if self.is_path_collision_free(nearest.config, new_config, steps=100):
                new_node = RRTNode(new_config, nearest)
                nearest.add_child(new_node)
                self.nodes.append(new_node)

                if new_config.distance_to(goal_config) < self.step_size:
                    if self.is_path_collision_free(new_config, goal_config, steps=100):
                        goal_node = RRTNode(goal_config, new_node)
                        new_node.add_child(goal_node)
                        self.nodes.append(goal_node)

                        self.path = self.extract_path(goal_node)
                        return self.path, i + 1

        return [], self.max_iterations

    def extract_path(self, goal_node: RRTNode) -> List[Config]:
        """Extract the path from the goal node to the root"""
        path = []
        node = goal_node

        while node is not None:
            path.append(node.config)
            node = node.parent

        path.reverse()
        return path


def convert_image_to_polygons(map_image: MapImage, epsilon_factor: float = 0.003) -> List[Polygon]:
    """Convert image to concave polygons"""
    inverted_binary = 255 - map_image.binary
    contours, _ = cv2.findContours(
        inverted_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    polygon_obstacles = []

    for idx, contour in enumerate(contours):
        area = cv2.contourArea(contour)
        if area < 50:
            continue

        perimeter = cv2.arcLength(contour, True)
        epsilon = epsilon_factor * perimeter
        approx = cv2.approxPolyDP(contour, epsilon, True)

        if len(approx) < 3:
            continue

        vertices_list = [(float(p[0][0]), float(p[0][1])) for p in approx]

        M = cv2.moments(contour)
        if M["m00"] != 0:
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
        else:
            x, y, w, h = cv2.boundingRect(contour)
            cx, cy = x + w / 2, y + h / 2

        relative_vertices = [(v[0] - cx, v[1] - cy) for v in vertices_list]

        if len(relative_vertices) > 12:
            sub_polygons = ConcavePolygonDecomposer.decompose_complex_polygon(relative_vertices)

            for sub_vertices in sub_polygons:
                sub_cx = sum(v[0] for v in sub_vertices) / len(sub_vertices)
                sub_cy = sum(v[1] for v in sub_vertices) / len(sub_vertices)

                adjusted_vertices = [(v[0] - sub_cx, v[1] - sub_cy) for v in sub_vertices]

                polygon_obstacles.append(
                    Polygon(x=cx + sub_cx, y=cy + sub_cy, theta=0.0,
                           vertices=adjusted_vertices)
                )
        else:
            polygon_obstacles.append(
                Polygon(x=cx, y=cy, theta=0.0, vertices=relative_vertices)
            )

    return polygon_obstacles


def calculate_path_length(path: List[Config]) -> float:
    """Calculate total path length"""
    if len(path) < 2:
        return 0.0

    total_length = 0.0
    for i in range(len(path) - 1):
        dx = path[i+1].x - path[i].x
        dy = path[i+1].y - path[i].y
        total_length += math.sqrt(dx**2 + dy**2)

    return total_length


class Visualizer:
    """Visualization class for RRT planning"""

    def __init__(self, width: int, height: int, map_image: MapImage):
        if not PYGAME_AVAILABLE:
            raise RuntimeError("Pygame not available for visualization")

        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("RRT Batch Test - Visualization")
        self.map_image = map_image
        self.font = pygame.font.Font(None, 24)
        self.small_font = pygame.font.Font(None, 18)

        # Colors
        self.WHITE = (255, 255, 255)
        self.BLACK = (0, 0, 0)
        self.GRAY = (229, 231, 235)
        self.LIGHT_GRAY = (148, 163, 184)
        self.BLUE = (59, 130, 246)
        self.RED = (239, 68, 68)
        self.GREEN = (16, 185, 129)
        self.DARK_BLUE = (30, 58, 138)
        self.PURPLE = (168, 85, 247)
        self.ORANGE = (251, 146, 60)

    def draw_rrt_tree(self, planner: RRTPlanner):
        """Draw RRT tree"""
        if not planner.nodes:
            return

        # Draw edges
        for node in planner.nodes:
            if node.parent:
                pygame.draw.line(
                    self.screen,
                    self.LIGHT_GRAY,
                    (int(node.parent.config.x), int(node.parent.config.y)),
                    (int(node.config.x), int(node.config.y)),
                    1
                )

        # Draw nodes
        for node in planner.nodes:
            pygame.draw.circle(
                self.screen,
                self.LIGHT_GRAY,
                (int(node.config.x), int(node.config.y)),
                2
            )

    def draw_path(self, path: List[Config]):
        """Draw the path"""
        if len(path) < 2:
            return

        for i in range(len(path) - 1):
            pygame.draw.line(
                self.screen,
                self.PURPLE,
                (int(path[i].x), int(path[i].y)),
                (int(path[i+1].x), int(path[i+1].y)),
                3
            )

        for config in path:
            pygame.draw.circle(
                self.screen,
                self.ORANGE,
                (int(config.x), int(config.y)),
                4
            )

    def draw_robot(self, config: Config, vertices: List[Tuple[float, float]], color):
        """Draw robot at given configuration"""
        robot = Polygon(config.x, config.y, config.theta, vertices)
        robot_vertices = robot.get_global_vertices()
        pygame.draw.polygon(self.screen, color, robot_vertices, 2)

        # Draw center
        pygame.draw.circle(self.screen, color, (int(config.x), int(config.y)), 3)

    def render(self, test_num: int, num_tests: int, planner: RRTPlanner,
               path: List[Config], start_config: Config, goal_config: Config,
               robot_vertices: List[Tuple[float, float]], status: str):
        """Render the current state"""
        # Handle pygame events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

        # Draw background
        self.screen.fill(self.WHITE)

        # Draw map
        if self.map_image.surface:
            self.screen.blit(self.map_image.surface, (0, 0))

        # Draw RRT tree
        self.draw_rrt_tree(planner)

        # Draw path
        self.draw_path(path)

        # Draw start (blue)
        self.draw_robot(start_config, robot_vertices, self.BLUE)

        # Draw goal (green)
        self.draw_robot(goal_config, robot_vertices, self.GREEN)

        # Draw info
        y_offset = 10
        text = self.font.render(f"Test {test_num}/{num_tests}", True, self.DARK_BLUE)
        self.screen.blit(text, (10, y_offset))
        y_offset += 25

        text = self.small_font.render(status, True, self.BLACK)
        self.screen.blit(text, (10, y_offset))

        pygame.display.flip()
        return True

    def close(self):
        """Close pygame"""
        pygame.quit()


def run_batch_test(map_path: str,
                   num_tests: int = 1000,
                   start_config: Config = None,
                   goal_config: Config = None,
                   robot_shape: str = 'triangle',
                   max_iterations: int = 5000,
                   planning_safety_margin: float = 6.0,
                   workspace_width: int = 800,
                   workspace_height: int = 600,
                   plot: bool = True,
                   seed: int = 42):
    """
    Run batch tests for RRT planning

    Args:
        map_path: Path to PNG map file
        num_tests: Number of test iterations
        start_config: Start configuration (default: (100, 100, 0))
        goal_config: Goal configuration (default: (700, 500, π/2))
        robot_shape: Robot shape ('triangle', 'rectangle', 'L-shape')
        max_iterations: Max RRT iterations per test
        planning_safety_margin: Safety margin for planning
        workspace_width: Workspace width
        workspace_height: Workspace height
        plot: Enable visualization (default: False)
    """

    # Robot shapes
    robot_shapes = {
        'rectangle': [(-20, -15), (20, -15), (20, 15), (-20, 15)],
        'triangle': [(70, 0), (-20, 15), (-20, -15)],
        'L-shape': [(-30, -20), (30, -20), (30, -5), (15, -5), (15, 20), (-30, 20)]
    }

    if robot_shape not in robot_shapes:
        raise ValueError(f"Unknown robot shape: {robot_shape}")

    robot_vertices = robot_shapes[robot_shape]

    # Default configurations
    if start_config is None:
        start_config = Config(100, 100, 0)
    if goal_config is None:
        goal_config = Config(700, 500, math.pi / 2)

    print("=" * 80)
    print("RRT BATCH TEST")
    print("=" * 80)
    print(f"Map: {map_path}")
    print(f"Number of tests: {num_tests}")
    print(f"Robot shape: {robot_shape}")
    print(f"Start: ({start_config.x:.0f}, {start_config.y:.0f}, {math.degrees(start_config.theta):.0f}°)")
    print(f"Goal: ({goal_config.x:.0f}, {goal_config.y:.0f}, {math.degrees(goal_config.theta):.0f}°)")
    print(f"Max iterations per test: {max_iterations}")
    print(f"Planning safety margin: {planning_safety_margin}px")
    print(f"Visualization: {'Enabled' if plot else 'Disabled'}")
    print(f"Seed: {seed}")
    print("=" * 80)

    # Load map
    print("\nLoading map...")
    try:
        map_image = MapImage(map_path, workspace_width, workspace_height)
        print("✓ Map loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load map: {e}")
        return

    # Convert to polygons
    print("\nConverting map to polygons...")
    obstacles = convert_image_to_polygons(map_image, epsilon_factor=0.003)
    print(f"✓ Converted to {len(obstacles)} polygons")

    # Initialize visualizer if plot is enabled
    visualizer = None
    if plot:
        if not PYGAME_AVAILABLE:
            print("⚠️  Warning: Pygame not available. Visualization disabled.")
            plot = False
        else:
            try:
                visualizer = Visualizer(workspace_width, workspace_height, map_image)
                print("✓ Visualization enabled")
            except Exception as e:
                print(f"⚠️  Warning: Failed to initialize visualizer: {e}")
                plot = False

    # Test results storage
    results = {
        'success_count': 0,
        'fail_count': 0,
        'planning_times': [],
        'path_lengths': [],
        'iterations_used': [],
        'test_details': []
    }

    # Run tests
    print("\n" + "=" * 80)
    print("RUNNING TESTS")
    print("=" * 80)

    for test_num in range(1, num_tests + 1):
        random.seed(seed + test_num)
        np.random.seed(seed + test_num)

        print(f"\nTest {test_num}/{num_tests}...", end=" ")

        # Create planner
        planner = RRTPlanner(
            robot_vertices=robot_vertices,
            obstacles=obstacles,
            workspace_bounds=(0, workspace_width, 0, workspace_height),
            max_iterations=max_iterations,
            step_size=35.0,
            goal_sample_rate=0.2,
            planning_safety_margin=planning_safety_margin
        )

        # Measure planning time
        start_time = time.time()
        path, iterations = planner.plan(start_config, goal_config)
        planning_time = time.time() - start_time

        # Calculate path length
        path_length = calculate_path_length(path)

        # Record results
        success = len(path) > 0

        test_detail = {
            'test_number': test_num,
            'success': success,
            'planning_time': planning_time,
            'path_length': path_length,
            'iterations_used': iterations,
            'num_waypoints': len(path)
        }

        results['test_details'].append(test_detail)

        if success:
            results['success_count'] += 1
            results['planning_times'].append(planning_time)
            results['path_lengths'].append(path_length)
            results['iterations_used'].append(iterations)
            print(f"✓ SUCCESS | Time: {planning_time:.3f}s | Length: {path_length:.1f} | Iters: {iterations}")
        else:
            results['fail_count'] += 1
            print(f"✗ FAILED | Time: {planning_time:.3f}s | Iters: {iterations}")

        # Visualize if enabled
        if plot and visualizer:
            status = f"{'✓ SUCCESS' if success else '✗ FAILED'} | Time: {planning_time:.3f}s | Length: {path_length:.1f} | Iters: {iterations}"
            continue_running = visualizer.render(
                test_num, num_tests, planner, path,
                start_config, goal_config, robot_vertices, status
            )
            if not continue_running:
                print("\n⚠️  User closed visualization window. Stopping tests.")
                break
            # Add delay to view the result
            time.sleep(0.5)

    # Calculate statistics
    print("\n" + "=" * 80)
    print("STATISTICS")
    print("=" * 80)

    success_rate = (results['success_count'] / num_tests) * 100
    print(f"\nSuccess Rate: {success_rate:.2f}% ({results['success_count']}/{num_tests})")
    print(f"Failed: {results['fail_count']}/{num_tests}")

    if results['planning_times']:
        avg_time = np.mean(results['planning_times'])
        std_time = np.std(results['planning_times'])
        min_time = np.min(results['planning_times'])
        max_time = np.max(results['planning_times'])

        print(f"\nPlanning Time (successful tests only):")
        print(f"  Average: {avg_time:.3f}s")
        print(f"  Std Dev: {std_time:.3f}s")
        print(f"  Min: {min_time:.3f}s")
        print(f"  Max: {max_time:.3f}s")

    if results['path_lengths']:
        avg_length = np.mean(results['path_lengths'])
        std_length = np.std(results['path_lengths'])
        min_length = np.min(results['path_lengths'])
        max_length = np.max(results['path_lengths'])

        print(f"\nPath Length (successful tests only):")
        print(f"  Average: {avg_length:.1f} pixels")
        print(f"  Std Dev: {std_length:.1f} pixels")
        print(f"  Min: {min_length:.1f} pixels")
        print(f"  Max: {max_length:.1f} pixels")

    if results['iterations_used']:
        avg_iters = np.mean(results['iterations_used'])
        print(f"\nAverage Iterations (successful): {avg_iters:.1f}")

    # Save results to JSON
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = f"rrt_test_results_{timestamp}.json"

    output_data = {
        'test_config': {
            'map_path': map_path,
            'num_tests': num_tests,
            'robot_shape': robot_shape,
            'start_config': {'x': start_config.x, 'y': start_config.y, 'theta': start_config.theta},
            'goal_config': {'x': goal_config.x, 'y': goal_config.y, 'theta': goal_config.theta},
            'max_iterations': max_iterations,
            'planning_safety_margin': planning_safety_margin,
            'workspace_width': workspace_width,
            'workspace_height': workspace_height
        },
        'summary': {
            'success_rate': success_rate,
            'success_count': results['success_count'],
            'fail_count': results['fail_count'],
            'avg_planning_time': float(np.mean(results['planning_times'])) if results['planning_times'] else 0,
            'avg_path_length': float(np.mean(results['path_lengths'])) if results['path_lengths'] else 0,
            'avg_iterations': float(np.mean(results['iterations_used'])) if results['iterations_used'] else 0
        },
        'test_details': results['test_details']
    }

    with open(output_file, 'w') as f:
        json.dump(output_data, f, indent=2)

    print(f"\n✓ Results saved to: {output_file}")
    print("=" * 80)

    # Close visualizer if it was initialized
    if visualizer:
        visualizer.close()


if __name__ == "__main__":
    import sys

    # Default parameters
    map_path = "map.png"
    num_tests = 10
    plot = True

    # Parse command line arguments
    if len(sys.argv) > 1:
        map_path = sys.argv[1]
    if len(sys.argv) > 2:
        num_tests = int(sys.argv[2])
    if len(sys.argv) > 3:
        plot = sys.argv[3].lower() in ['true', '1', 'yes', 'y']

    print(f"""
Usage: python rrt_batch_test.py [map_path] [num_tests] [plot]
  map_path:  PNG map file path (default: map.png)
  num_tests: Number of test iterations (default: 100)
  plot:      Enable visualization - true/false (default: false)

Example:
  python rrt_batch_test.py map.png 100 false  # No visualization
  python rrt_batch_test.py map.png 10 true    # With visualization
""")

    seed = 42

    # Run batch test
    run_batch_test(
        map_path=map_path,
        num_tests=num_tests,
        start_config=Config(100, 100, 0),
        goal_config=Config(700, 500, math.pi / 2),
        robot_shape='triangle',
        max_iterations=5000,
        planning_safety_margin=6.0,
        plot=plot,
        seed=seed
    )
