#!/usr/bin/env bash
set -Eeuo pipefail

CURRENT_STEP="参数解析"
trap 'status=$?; echo "错误：${CURRENT_STEP}失败（退出码 ${status}）。" >&2; exit "$status"' ERR

usage() {
  cat <<EOF
用法: $0 [--overwrite] /视频/文件路径.mp4

默认生成 robot_motion.pkl、<视频名称>.npz 和 <视频名称>.csv。
已有 NPZ/CSV 时默认退出；--overwrite 仅允许 SuperMimic 转换覆盖它们，
不会强制重新运行已有的 PromptHMR/GMR 结果。
EOF
}

OVERWRITE=0
POSITIONAL=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    --overwrite)
      OVERWRITE=1
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      POSITIONAL+=("$@")
      break
      ;;
    -*)
      echo "错误：未知参数：$1" >&2
      usage >&2
      exit 2
      ;;
    *)
      POSITIONAL+=("$1")
      ;;
  esac
  shift
done

if [[ ${#POSITIONAL[@]} -ne 1 ]]; then
  echo "错误：必须且只能传入一个视频路径。" >&2
  usage >&2
  exit 2
fi
if [[ ! -f "${POSITIONAL[0]}" ]]; then
  echo "错误：视频文件不存在或不是普通文件：${POSITIONAL[0]}" >&2
  exit 2
fi

VIDEO="$(realpath -- "${POSITIONAL[0]}")"
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
# 放在 video2robot 仓库根目录；也支持放在 scripts/ 下。
if [[ -f "$SCRIPT_DIR/scripts/run_pipeline.py" ]]; then
  REPO="$SCRIPT_DIR"
elif [[ -f "$SCRIPT_DIR/../scripts/run_pipeline.py" ]]; then
  REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
else
  echo "错误：请把脚本放到 video2robot 仓库根目录（或 scripts/ 目录）。" >&2
  exit 1
fi

DATA_ROOT="${VIDEO2ROBOT_DATA_ROOT:-$HOME/motion_datasets/video}"
mkdir -p -- "$DATA_ROOT"
DATA_ROOT="$(realpath -- "$DATA_ROOT")"
FILENAME="$(basename -- "$VIDEO")"
NAME="${FILENAME%.*}"
if [[ "$NAME" == "original" ]]; then
  NAME="$(basename -- "$(dirname -- "$VIDEO")")"
fi

# 如果传入的就是已有项目中的 original.mp4，直接复用该项目。
if [[ "$FILENAME" == "original.mp4" && "$(dirname -- "$VIDEO")" == "$DATA_ROOT/"* ]]; then
  PROJECT="$(dirname -- "$VIDEO")"
else
  PROJECT="$DATA_ROOT/$NAME"
fi
mkdir -p -- "$PROJECT"
TARGET="$PROJECT/original.mp4"
NPZ_OUTPUT="$PROJECT/$NAME.npz"
CSV_OUTPUT="$PROJECT/$NAME.csv"

SUPERMIMIC_ROOT="/home/unitree/workwpace/zjy_ws/unitree_rl_mjlab/extensions/supermimic"
SUPERMIMIC_PYTHON="$SUPERMIMIC_ROOT/.venv/bin/python"
SUPERMIMIC_CONVERTER="$SUPERMIMIC_ROOT/scripts/data/gmr_pkl_to_npz.py"

CURRENT_STEP="SuperMimic 环境检查"
if [[ ! -x "$SUPERMIMIC_PYTHON" ]]; then
  echo "错误：SuperMimic Python 不存在或不可执行：$SUPERMIMIC_PYTHON" >&2
  exit 1
fi
if [[ ! -f "$SUPERMIMIC_CONVERTER" ]]; then
  echo "错误：SuperMimic 转换脚本不存在：$SUPERMIMIC_CONVERTER" >&2
  exit 1
fi
if [[ "$OVERWRITE" -eq 0 ]]; then
  for OUTPUT in "$NPZ_OUTPUT" "$CSV_OUTPUT"; do
    if [[ -e "$OUTPUT" ]]; then
      echo "错误：输出已存在，默认不覆盖：$OUTPUT" >&2
      echo "如确认覆盖已有 NPZ/CSV，请添加 --overwrite。" >&2
      exit 1
    fi
  done
fi

CURRENT_STEP="视频准备"
if [[ "$VIDEO" != "$TARGET" ]]; then
  if [[ -e "$TARGET" ]]; then
    if [[ "${VIDEO,,}" == *.mp4 ]] && cmp -s -- "$VIDEO" "$TARGET"; then
      echo "检测到相同的视频，复用：$TARGET"
    else
      echo "错误：$TARGET 已存在且可能不是同一视频；为避免覆盖，请更换视频文件名。" >&2
      exit 1
    fi
  elif [[ "${VIDEO,,}" == *.mp4 ]]; then
    cp -- "$VIDEO" "$TARGET"
  else
    command -v ffmpeg >/dev/null || { echo "错误：非 MP4 视频需先安装 ffmpeg。" >&2; exit 1; }
    ffmpeg -hide_banner -loglevel error -i "$VIDEO" -c:v libx264 -pix_fmt yuv420p -an "$TARGET"
  fi
fi

# 允许直接从普通终端执行，无需事先手动 conda activate gmr。
CURRENT_STEP="Conda gmr 环境激活"
if [[ "${CONDA_DEFAULT_ENV:-}" != "gmr" ]]; then
  if ! command -v conda >/dev/null 2>&1; then
    for C in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
      if [[ -f "$C/etc/profile.d/conda.sh" ]]; then
        source "$C/etc/profile.d/conda.sh"
        break
      fi
    done
  fi
  if command -v conda >/dev/null 2>&1; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate gmr
  else
    echo "错误：找不到 conda，请先在已激活 (gmr) 的终端执行。" >&2
    exit 1
  fi
fi

echo "视频：$VIDEO"
echo "项目：$PROJECT"
cd "$REPO"
CURRENT_STEP="PromptHMR → GMR 流水线"
python scripts/run_pipeline.py --project "$PROJECT" --robot unitree_g1 --phmr-env phmr_pt2.6

# run_pipeline.py 在跳过阶段时也会返回成功，因此必须检查实际 PKL。
CURRENT_STEP="GMR 输出检查"
ROBOT_PKL="$PROJECT/robot_motion.pkl"
if [[ ! -f "$ROBOT_PKL" || ! -s "$ROBOT_PKL" ]]; then
  TRACK1_PKL="$PROJECT/robot_motion_track_1.pkl"
  if [[ -f "$TRACK1_PKL" && -s "$TRACK1_PKL" ]]; then
    ROBOT_PKL="$TRACK1_PKL"
  else
    echo "错误：GMR 流程结束，但未生成有效 PKL：$PROJECT/robot_motion.pkl" >&2
    echo "兼容路径也不存在或为空：$TRACK1_PKL" >&2
    exit 1
  fi
fi

CONVERT_ARGS=(
  --input "$ROBOT_PKL"
  --output "$NPZ_OUTPUT"
  --output-fps 50
  --csv
  --csv-output "$CSV_OUTPUT"
)
if [[ "$OVERWRITE" -eq 1 ]]; then
  CONVERT_ARGS+=(--overwrite)
fi

echo "GMR PKL：$ROBOT_PKL"
echo "SuperMimic Python：$SUPERMIMIC_PYTHON"
CURRENT_STEP="SuperMimic PKL → NPZ/CSV 转换"
# 清除 Conda/终端可能注入的 Python 模块路径，只使用 SuperMimic venv。
cd "$SUPERMIMIC_ROOT"
env -u PYTHONPATH -u PYTHONHOME "$SUPERMIMIC_PYTHON" "$SUPERMIMIC_CONVERTER" "${CONVERT_ARGS[@]}"

CURRENT_STEP="最终产物检查"
for OUTPUT in "$NPZ_OUTPUT" "$CSV_OUTPUT"; do
  if [[ ! -f "$OUTPUT" || ! -s "$OUTPUT" ]]; then
    echo "错误：SuperMimic 转换命令结束，但产物不存在或为空：$OUTPUT" >&2
    exit 1
  fi
done

trap - ERR
printf '\n完成：PKL + NPZ + CSV 已生成，NPZ/CSV 已通过 SuperMimic 校验。\n'
printf 'PKL：%s\nNPZ：%s\nCSV：%s\n' "$ROBOT_PKL" "$NPZ_OUTPUT" "$CSV_OUTPUT"
