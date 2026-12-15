"""Catalog data shared across the Manim, extraction, and neural environments."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Example:
    id: str
    class_name: str
    bucket: str
    background: str
    title_zh: str
    duration_s: float = 7.0


SCENES = (
    Example("black_pythagorean_proof", "PythagoreanProof", "Pure-Black", "#000000", "勾股定理拼图"),
    Example("black_unit_circle_sine", "UnitCircleSine", "Pure-Black", "#000000", "单位圆与正弦波"),
    Example("black_sorting_bars", "SortingBars", "Pure-Black", "#000000", "柱形排序"),
    Example("dark_gradient_descent", "GradientDescent", "Dark-Studio", "#121826", "梯度下降"),
    Example("dark_matrix_transform", "MatrixTransform", "Dark-Studio", "#1A1E2E", "线性变换"),
    Example("dark_neural_forward", "NeuralForward", "Dark-Studio", "#161B22", "神经网络前向传播"),
    Example("dark_graph_bfs", "GraphBFS", "Dark-Studio", "#121826", "广度优先遍历"),
    Example("light_binary_search", "BinarySearch", "Light-White", "#FFFFFF", "二分查找"),
    Example("light_data_barchart", "DataBarChart", "Light-White", "#F7F9FC", "柱形图"),
    Example("light_polygon_morph", "PolygonMorph", "Light-White", "#F5EFE4", "多边形变换"),
    Example("light_static_architecture", "StaticArchitecture", "Light-White", "#FFFFFF", "系统架构"),
    Example("rich_fourier_epicycles", "FourierEpicycles", "Rich-Motion", "#18112B", "傅里叶旋转圆"),
    Example("rich_orbital_particles", "OrbitalParticles", "Rich-Motion", "#191743", "多体轨迹"),
    Example("rich_split_dashboard", "SplitDashboard", "Rich-Motion", "#1C2135", "双栏数据看板"),
)

BY_ID = {scene.id: scene for scene in SCENES}
