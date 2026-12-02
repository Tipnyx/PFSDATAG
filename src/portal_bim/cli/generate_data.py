# -*- coding: utf-8 -*-
"""门式刚架合成数据集生成入口。

流程：
    随机参数 -> 统一构件模型 -> IFC4 -> 中心线/实体投影 -> 元数据

内部坐标系：
    X = 纵向，Y = 高度，Z = 横向

IFC 坐标系：
    模型 (X, Y, Z) -> IFC (X, Z, Y)
"""

import argparse
import json
import random
import shutil
from pathlib import Path

from portal_bim.drawing.draw import draw_all
from portal_bim.core.generator import compute_members, generate_params
from portal_bim.core.ifc_writer import write_ifc


DEFAULT_OUTPUT_DIR = Path("dataset")
DEFAULT_SEED = 42


def generate_dataset(n, out_dir, seed=None, *, drawing_mode="centerline", show_hidden=False, annotate=False, structure_mode="basic", layout_config=None, layout_preset=None, joint_mode="simple", joint_config=None, bracing_mode="none", bracing_config=None):
    """生成 ``n`` 个样本，并返回写入 metadata.json 的元数据列表。

    每个 ``sample_NNNN`` 目录包含三张固定尺寸 PNG 和一个 IFC 模型。
    solid/both 模式还输出 SVG 与 views.json；both 将中心线对照写入 centerline/。
    全部样本的参数及构件中心线统一写入输出根目录的 ``metadata.json``。
    """
    if bracing_mode not in ('none','standard') or bracing_config is not None and bracing_mode!='standard':
        raise ValueError('Invalid bracing mode/configuration')
    if bracing_mode=='standard' and (structure_mode!='detailed' or joint_mode!='refined'):
        raise ValueError('Bracing requires detailed structure and refined joints')
    if joint_mode not in ('simple','refined'):
        raise ValueError('joint_mode must be simple or refined')
    if joint_config is not None and joint_mode!='refined':
        raise ValueError('joint_config requires refined joints')
    if joint_mode=='refined' and structure_mode!='detailed':
        raise ValueError('refined joints require detailed structure')
    if (layout_config is not None or layout_preset is not None) and structure_mode != "detailed":
        raise ValueError("layout_config requires detailed structure")
    if structure_mode not in ("basic", "detailed"):
        raise ValueError("structure_mode must be basic or detailed")
    if structure_mode == "detailed":
        if drawing_mode != "solid":
            raise ValueError("detailed structure requires solid drawing_mode")
        from portal_bim.core.generate_detailed import generate_detailed_dataset
        return generate_detailed_dataset(n, out_dir, seed, annotate=annotate, show_hidden=show_hidden, layout_config=layout_config, layout_preset=layout_preset, joint_mode=joint_mode, joint_config=joint_config, bracing_mode=bracing_mode, bracing_config=bracing_config)
    if drawing_mode not in ("centerline", "solid", "both"):
        raise ValueError("drawing_mode must be centerline, solid or both")
    if annotate and drawing_mode == "centerline":
        raise ValueError("annotate requires solid or both drawing_mode")
    if annotate:
        from portal_bim.drawing.draw_annotations import _font
        _font()
    if show_hidden and drawing_mode == "centerline":
        raise ValueError("show_hidden requires solid or both drawing_mode")
    if drawing_mode != "centerline":
        from portal_bim.drawing.draw_ifc import _require_occ
        _require_occ()
    if n < 1:
        raise ValueError("n must be at least 1")
    if seed is not None:
        random.seed(seed)

    out_dir = Path(out_dir)
    previous_path = out_dir / "metadata.json"
    if previous_path.is_file():
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
        if any(item.get("structure_mode", "basic") != "basic" or item.get("drawing_mode", "centerline") != drawing_mode or item.get("annotated", False) != annotate for item in previous):
            raise ValueError("Drawing mode differs from existing dataset; use a new output directory or --clean")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_meta = []

    for idx in range(n):
        params = generate_params()
        members = compute_members(params)

        sample_dir = out_dir / "sample_{:04d}".format(idx)
        sample_dir.mkdir(parents=True, exist_ok=True)

        ifc_guids = write_ifc(
            params, members, str(sample_dir / "model.ifc")
        )

        if drawing_mode == "centerline":
            draw_all(members, params, sample_dir)
        else:
            from portal_bim.drawing.draw_ifc import draw_ifc_all
            draw_ifc_all(sample_dir / "model.ifc", sample_dir, show_hidden=show_hidden)
            if drawing_mode == "both":
                draw_all(members, params, sample_dir / "centerline")

        all_meta.append(
            {
                "sample_id": idx,
                "drawing_mode": drawing_mode,
                "show_hidden": show_hidden,
                "annotated": annotate,
                "params": {
                    "span": params.span,
                    "eave_height": params.eave_height,
                    "ridge_height": params.ridge_height,
                    "roof_slope": params.roof_slope,
                    "bay_spacing": params.bay_spacing,
                    "n_bays": params.n_bays,
                    "n_purlins_per_slope": params.n_purlins_per_slope,
                    "column_section": params.column_section[0],
                    "rafter_section": params.rafter_section[0],
                    "purlin_section": params.purlin_section[0],
                },
                "members": [
                    {
                        "id": member.member_id,
                        "role": member.role,
                        "type": member.type,
                        "start": member.start,
                        "end": member.end,
                        "section": member.section_name,
                        "ifc_guid": ifc_guids[member.member_id],
                    }
                    for member in members
                ],
            }
        )

        if annotate:
            from portal_bim.drawing.draw_annotations import draw_annotated_all
            draw_annotated_all(sample_dir, all_meta[-1])

        if (idx + 1) % 10 == 0 or idx + 1 == n:
            print("Generated {}/{} samples".format(idx + 1, n))

    # 避免中断写入时留下截断的 metadata.json。
    metadata_path = out_dir / "metadata.json"
    temporary_path = out_dir / "metadata.json.tmp"
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(all_meta, file, ensure_ascii=False, indent=2)
    temporary_path.replace(metadata_path)

    print("Dataset complete: {} samples in {}".format(n, out_dir.resolve()))
    return all_meta


def _positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _clean_output_dir(path):
    """删除输出目录，同时拒绝工作目录、用户目录和文件系统根目录。"""
    path = Path(path)
    resolved = path.resolve()
    protected = {
        Path.cwd().resolve(),
        Path.home().resolve(),
        Path(resolved.anchor).resolve(),
    }
    if resolved in protected:
        raise ValueError("refusing to clean protected directory: {}".format(resolved))
    if path.exists():
        shutil.rmtree(path)
        print("Cleaned output directory: {}".format(resolved))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Generate paired portal-frame drawings, IFC models and metadata."
    )
    parser.add_argument(
        "count",
        nargs="?",
        type=_positive_int,
        default=10,
        help="number of samples to generate (default: 10)",
    )
    parser.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="output directory (default: ./dataset)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="random seed (default: 42)",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="remove the output directory before generation",
    )
    parser.add_argument(
        "--drawing-mode", choices=("centerline", "solid", "both"), default="centerline",
        help="centerline: legacy PNG; solid: IFC HLR SVG/PNG; both: solid plus centerline comparison",
    )
    parser.add_argument("--show-hidden", action="store_true", help="dashed hidden edges in solid drawings")
    parser.add_argument("--annotate", action="store_true", help="request dimensioned sheets; detailed solid mode already exports engineering sheets by default")
    parser.add_argument("--structure-mode", choices=("basic", "detailed"), default="basic", help="detailed: haunched portal with explicit joints; requires solid drawings")
    layouts = parser.add_mutually_exclusive_group()
    layouts.add_argument("--layout-config", type=Path, help="detailed layout JSON object or list of named layout objects")
    layouts.add_argument("--layout-preset", choices=("varied",), help="seeded variable grids, gable doors and girt layouts")
    parser.add_argument('--joint-mode',choices=('simple','refined'),default='simple',help='refined: web cleats, fitted gable caps, main bolts/holes and contact checks')
    parser.add_argument('--joint-config',type=Path,help='optional refined-joint template parameters in JSON')
    parser.add_argument('--bracing-mode',choices=('none','standard'),default='none',help='standard: wall/roof X braces, struts and fly braces; requires refined joints')
    parser.add_argument('--bracing-config',type=Path,help='optional bracing JSON, zero-based bay indices')
    parser.add_argument('--export-labels',action='store_true',help='export IFC-linked component labels into output/training_labels (detailed solid only)')
    styles = parser.add_mutually_exclusive_group()
    styles.add_argument('--annotation-style', choices=('engineering', 'legacy', 'none'),
                        help='detailed solid default: engineering; legacy: simple annotation sheets; none: unannotated projections only')
    styles.add_argument('--engineering-views', dest='annotation_style', action='store_const', const='engineering',
                        help='compatibility alias for --annotation-style engineering')
    parser.add_argument('--export-parameters', action='store_true', help='export building parameter truth into output/building_parameters (configured detailed only)')
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    style = args.annotation_style
    if style is None:
        style = 'engineering' if args.structure_mode == 'detailed' else ('legacy' if args.annotate else 'none')
    if style == 'engineering' and (args.structure_mode != 'detailed' or args.drawing_mode != 'solid'):
        parser.error('Engineering sheets require --structure-mode detailed --drawing-mode solid')
    if style == 'legacy' and args.drawing_mode == 'centerline':
        parser.error('Annotation sheets require --drawing-mode solid or both')
    if args.annotate and style == 'none':
        parser.error('--annotate conflicts with --annotation-style none')
    if style == 'engineering' and not args.clean and args.output.exists() and any(args.output.iterdir()):
        parser.error('Engineering sheets require a new empty output directory')
    if args.show_hidden and args.drawing_mode == "centerline":
        parser.error("--show-hidden requires --drawing-mode solid or both")
    if args.annotate and args.drawing_mode == "centerline":
        parser.error("--annotate requires --drawing-mode solid or both")
    if args.structure_mode == "detailed" and args.drawing_mode != "solid":
        parser.error("--structure-mode detailed requires --drawing-mode solid")
    bracing_config = None
    if args.export_parameters and (args.structure_mode != 'detailed' or
            not (args.layout_config is not None or args.layout_preset is not None or args.joint_mode == 'refined')):
        parser.error('--export-parameters requires a configured detailed layout or refined joints')
    if args.export_labels and (args.structure_mode!='detailed' or args.drawing_mode!='solid'):
        parser.error('--export-labels requires detailed solid mode')
    if args.bracing_mode=='standard' and (args.joint_mode!='refined' or args.structure_mode!='detailed' or args.clean):
        parser.error('Bracing requires refined detailed mode and a new directory without --clean')
    if args.bracing_config is not None:
        if args.bracing_mode!='standard':parser.error('--bracing-config requires --bracing-mode standard')
        try:bracing_config=json.loads(args.bracing_config.read_text(encoding='utf-8-sig'))
        except (OSError,ValueError) as exc:parser.error(str(exc))
    joint_config = None
    if args.joint_mode=='refined':
        if args.structure_mode!='detailed' or args.clean:
            parser.error('refined joints require detailed mode and a new directory without --clean')
    if args.joint_config is not None:
        if args.joint_mode!='refined':parser.error('--joint-config requires --joint-mode refined')
        try:
            from portal_bim.core.joint_detail import settings
            joint_config=settings(json.loads(args.joint_config.read_text(encoding='utf-8-sig')))
        except (OSError, ValueError) as exc:parser.error(str(exc))
    layout_config = None
    if args.layout_preset is not None:
        if args.structure_mode != "detailed" or args.clean:
            parser.error("--layout-preset requires detailed mode and a new output directory without --clean")
    if args.layout_config is not None:
        if args.structure_mode != "detailed":
            parser.error("--layout-config requires --structure-mode detailed")
        if args.clean:
            parser.error("Configured layouts require a new output directory; do not use --clean")
        try:
            layout_config = json.loads(args.layout_config.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError) as exc:
            parser.error(str(exc))
        if not isinstance(layout_config, (dict, list)) or isinstance(layout_config, list) and not layout_config:
            parser.error("layout JSON must be an object or nonempty list")
    if args.clean:
        _clean_output_dir(args.output)

    print(
        "Generating {} portal-frame samples with seed {}...".format(
            args.count, args.seed
        )
    )
    generate_dataset(args.count, args.output, seed=args.seed,
                     drawing_mode=args.drawing_mode, show_hidden=args.show_hidden, annotate=style == 'legacy', structure_mode=args.structure_mode, layout_config=layout_config, layout_preset=args.layout_preset, joint_mode=args.joint_mode, joint_config=joint_config, bracing_mode=args.bracing_mode, bracing_config=bracing_config)
    if style == 'engineering':
        from portal_bim.drawing.draw_engineering import draw_engineering_all
        for sample in json.loads((args.output/'metadata.json').read_text(encoding='utf-8')):
            folder=args.output/f'sample_{sample["sample_id"]:04d}'
            draw_engineering_all(folder,folder/'engineering')
    if args.export_labels:
        from portal_bim.params.export_training_labels import export_dataset
        export_dataset(args.output,args.output/'training_labels')
    if args.export_parameters:
        from portal_bim.params.building_parameters import export_dataset as export_parameters
        export_parameters(args.output, args.output/'building_parameters')
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
