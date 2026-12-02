# -*- coding: utf-8 -*-
"""
config.py — 门式刚架截面库与数据结构

修改截面尺寸或参数结构时，只改这个文件。
"""

from dataclasses import dataclass

# ============================================================================
# 型钢截面库 —— 如果要加新的截面尺寸，在这里改
# ============================================================================
# 格式: (名称, 截面高度mm, 翼缘宽度mm, 腹板厚mm, 翼缘厚mm)
H_SECTION_TABLE = [
    ("H300x200x6x8",   300, 200, 6,  8),
    ("H350x250x8x12",  350, 250, 8,  12),
    ("H400x250x8x12",  400, 250, 8,  12),
    ("H450x300x10x14", 450, 300, 10, 14),
    ("H500x300x10x16", 500, 300, 10, 16),
    ("H550x300x12x18", 550, 300, 12, 18),
    ("H600x300x12x20", 600, 300, 12, 20),
    ("H350x200x6x10",  350, 200, 6,  10),
    ("H400x200x8x12",  400, 200, 8,  12),
    ("H450x200x8x12",  450, 200, 8,  12),
]

# 格式: (名称, 截面高度mm, 翼缘宽度mm, 卷边宽度mm, 厚度mm)
C_SECTION_TABLE = [
    ("C160x60x20x2.0", 160, 60, 20, 2.0),
    ("C180x70x20x2.5", 180, 70, 20, 2.5),
    ("C200x70x20x2.5", 200, 70, 20, 2.5),
    ("C220x75x20x2.5", 220, 75, 20, 2.5),
    ("C250x75x20x3.0", 250, 75, 20, 3.0),
]


# ============================================================================
# 数据结构
# ============================================================================

@dataclass
class PortalFrameParams:
    """单榀门式刚架的几何参数"""
    span: float                # 跨度（m），12~36
    eave_height: float         # 檐口高度（m），4.5~12
    ridge_height: float        # 屋脊高度（m），自动计算 = eave_height + span/2 * slope
    roof_slope: float          # 屋面坡度，0.10~0.20
    bay_spacing: float         # 柱距（m），6~9
    n_bays: int                # 跨数（纵向列数），1~8
    column_section: tuple      # 柱截面（从 H_SECTION_TABLE 中随机选取）
    rafter_section: tuple      # 梁截面（从 H_SECTION_TABLE 中随机选取）
    purlin_section: tuple      # 檩条截面（从 C_SECTION_TABLE 中随机选取）
    n_purlins_per_slope: int   # 每半坡檩条数量，4~10

@dataclass
class Member:
    """单个结构构件"""
    type: str          # "column" / "rafter" / "purlin"
    start: list        # [x, y, z] 起始点（m，模型坐标系）
    end: list          # [x, y, z] 终止点（m，模型坐标系）
    section_name: str  # 截面名称，如 "H400x200x8x12"
    role: str = ""     # 结构角色，如 main_column / roof_purlin / wall_girt
    member_id: str = ""  # 由角色、截面和几何确定性生成的稳定 ID
