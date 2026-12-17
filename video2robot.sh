#!/usr/bin/env bash
# video2robot 统一入口：生成 / 预览 / 剪辑 / 校验 PartyMimic 原生动作数据。
set -Eeuo pipefail

CURRENT_STEP="参数解析"
trap 'status=$?; echo "错误：${CURRENT_STEP}失败（退出码 ${status}）。" >&2; exit "$status"' ERR

SCRIPT_NAME="$0"
usage() {
  cat <<EOF
用法:
  $SCRIPT_NAME [generate] [选项] /视频/文件.mp4     视频 → 姿态估计 → GMR 重定向 → PartyMimic 原生 NPZ
  $SCRIPT_NAME preview <目标> [播放器选项]          MuJoCo 播放（播放/暂停/调速/逐帧/进度条/起止帧）
  $SCRIPT_NAME crop <目标> [--start N --end N]      剪辑：不带起止帧打开 GUI；带 --start/--end(帧) 或
                                                    --start-time/--end-time(秒) 则无界面直接裁剪
  $SCRIPT_NAME verify <目标>                        用 PartyMimic 原生加载器（MotionLib）读取校验

<目标> 可以是：<名称>.npz / 项目目录 / 原视频路径 / 项目名（在 \$VIDEO2ROBOT_DATA_ROOT 下）。

generate 选项:
  --overwrite           覆盖已有 PartyMimic 输出（不会强制重跑已有的 PromptHMR/GMR 结果）
  --no-padded           不生成 1 s 首尾保持的 padded 训练片段
  --no-verify           生成/剪辑后不调用 PartyMimic 原生加载器校验（默认校验 NPZ 与 padded）
  --trim N|auto|0       剔除开头异常帧：auto（默认）= 内置异常首帧检测；0 = 不剔除
  --format supermimic   旧版输出（SuperMimic NPZ + 50 Hz CSV），默认 partymimic

输出（默认，位于 项目目录/partymimic/）:
  <名称>/<名称>.npz                 50 Hz 原生动作（PartyMimic 数据同款字段）
  <名称>_padded/<名称>_padded.npz   训练用片段（首尾各保持 1 s，同 pm prepare）
  robot_motion.pkl（项目目录内）始终保留，不被修改。
裁剪输出为 <名称>_crop/<名称>_crop.npz（+ _padded），已存在时 GUI 自动加 _2、_3…，不覆盖原始动作。
EOF
}

# ------------------------------------------------------------------ 公共环境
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

DATA_ROOT="$(realpath -m -- "${VIDEO2ROBOT_DATA_ROOT:-$HOME/motion_datasets/video}")"
# PartyMimic checkout: $PARTYMIMIC_ROOT, else the sibling directory of this repository.
PARTYMIMIC_ROOT="${PARTYMIMIC_ROOT:-$(realpath -m -- "$REPO/../PartyMimic")}"
PARTYMIMIC_PYTHON="$PARTYMIMIC_ROOT/.venv/bin/python"
# 两个 Conda 环境名：统一为 phmr / gmr（与 scripts/run_pipeline.py、web/tasks.py 的默认值一致），
# 可用 PHMR_ENV / GMR_ENV 覆盖。
PHMR_ENV_USER="${PHMR_ENV:-}"
PHMR_ENV="${PHMR_ENV_USER:-phmr}"
GMR_ENV="${GMR_ENV:-gmr}"

# 复用优先（与 install.sh 一致）：未显式指定 PHMR_ENV、且 phmr 不存在时，退回到已存在的
# phmr_pt* 环境，避免为了统一名字而重建 / 降级现有环境。
if [[ -z "$PHMR_ENV_USER" ]] && command -v conda >/dev/null 2>&1; then
  _conda_base="$(conda info --base 2>/dev/null || echo '')"
  if [[ -n "$_conda_base" && ! -d "$_conda_base/envs/$PHMR_ENV" ]]; then
    for _legacy in phmr_pt2.4 phmr_pt2.6; do
      if [[ -d "$_conda_base/envs/$_legacy" ]]; then
        echo "提示：未找到 conda 环境 $PHMR_ENV，改用已存在的 $_legacy（建议 conda rename -n $_legacy phmr 统一环境名）。" >&2
        PHMR_ENV="$_legacy"
        break
      fi
    done
  fi
  unset _conda_base
fi

# 允许直接从普通终端执行，无需事先手动 conda activate gmr。
activate_gmr() {
  CURRENT_STEP="Conda ${GMR_ENV} 环境激活"
  if [[ "${CONDA_DEFAULT_ENV:-}" == "$GMR_ENV" ]]; then
    unset PYTHONHOME PYTHONPATH
    return 0
  fi
  if ! command -v conda >/dev/null 2>&1; then
    local C
    for C in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3"; do
      if [[ -f "$C/etc/profile.d/conda.sh" ]]; then
        source "$C/etc/profile.d/conda.sh"
        break
      fi
    done
  fi
  if command -v conda >/dev/null 2>&1; then
    # Conda 的 activate/deactivate 钩子并不保证兼容 `set -u`；例如从 phmr
    # 切换环境时，deactivate-gcc_linux-64.sh 会读取尚未定义的变量。
    # 仅在执行 Conda 自身脚本期间临时关闭 nounset，随后立即恢复。
    set +u
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$GMR_ENV"
    set -u
    unset PYTHONHOME PYTHONPATH
  else
    echo "错误：找不到 conda，请先在已激活 ($GMR_ENV) 的终端执行。" >&2
    exit 1
  fi
}

# 由视频路径推导 NAME / PROJECT（generate 与 preview/crop/verify 共用）。
derive_project() {
  local video="$1" filename
  filename="$(basename -- "$video")"
  NAME="${filename%.*}"
  if [[ "$NAME" == "original" ]]; then
    NAME="$(basename -- "$(dirname -- "$video")")"
  fi
  # 如果传入的就是已有项目中的 original.mp4，直接复用该项目。
  if [[ "$filename" == "original.mp4" && "$(dirname -- "$video")" == "$DATA_ROOT/"* ]]; then
    PROJECT="$(dirname -- "$video")"
  else
    PROJECT="$DATA_ROOT/$NAME"
  fi
}

pm_dir_of() { echo "$1/partymimic"; }   # 项目目录 -> PartyMimic 输出根

# 把 <目标> 解析成 PartyMimic NPZ 路径（变量 NPZ），失败则退出。
resolve_npz() {
  local t="$1" base cand
  NPZ=""
  if [[ -f "$t" && "${t,,}" == *.npz ]]; then
    NPZ="$(realpath -- "$t")"
    return 0
  fi
  if [[ -f "$t" ]]; then                                  # 视频文件
    derive_project "$(realpath -- "$t")"
    t="$PROJECT"
  elif [[ ! -e "$t" && -d "$DATA_ROOT/$t" ]]; then         # 项目名
    t="$DATA_ROOT/$t"
  fi
  if [[ -d "$t" ]]; then
    t="$(realpath -- "$t")"
    base="$(basename -- "$t")"
    for cand in "$t/partymimic/$base/$base.npz" "$t/$base/$base.npz" "$t/$base.npz"; do
      if [[ -f "$cand" ]]; then NPZ="$cand"; return 0; fi
    done
    # 目录内恰好只有一个非 padded NPZ 时直接使用
    local found=()
    while IFS= read -r cand; do found+=("$cand"); done < <(
      find "$t/partymimic" "$t" -maxdepth 3 -name '*.npz' ! -name '*_padded.npz' 2>/dev/null | sort -u)
    if [[ ${#found[@]} -eq 1 ]]; then NPZ="${found[0]}"; return 0; fi
    if [[ ${#found[@]} -gt 1 ]]; then
      echo "错误：$t 下有多个 NPZ，请直接指定其中一个：" >&2
      printf '  %s\n' "${found[@]}" >&2
      exit 2
    fi
  fi
  echo "错误：找不到 PartyMimic NPZ：$1（先运行 $SCRIPT_NAME <视频> 生成）" >&2
  exit 2
}

need_display() {
  if [[ -z "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    echo "错误：没有图形显示（DISPLAY 未设置），无法打开 MuJoCo 窗口。可用 crop --start/--end 无界面裁剪。" >&2
    exit 1
  fi
}

# 用 PartyMimic 原生加载器（MotionLib.from_dir）读取动作目录；仅读，不改 PartyMimic。
verify_dir() {
  if [[ ! -x "$PARTYMIMIC_PYTHON" ]]; then
    echo "警告：找不到 PartyMimic Python（$PARTYMIMIC_PYTHON），跳过原生加载器校验。" >&2
    return 0
  fi
  PARTYMIMIC_ROOT="$PARTYMIMIC_ROOT" env -u PYTHONPATH -u PYTHONHOME \
    "$PARTYMIMIC_PYTHON" "$REPO/scripts/verify_partymimic_motion.py" "$@"
}

# ------------------------------------------------------------------ 子命令
cmd_preview() {
  [[ $# -ge 1 ]] || { echo "错误：preview 需要 <目标>。" >&2; usage >&2; exit 2; }
  local target="$1"; shift
  resolve_npz "$target"
  need_display
  activate_gmr
  CURRENT_STEP="MuJoCo 播放器"
  echo "播放：$NPZ"
  cd "$REPO"
  python scripts/partymimic_player.py --input "$NPZ" "$@"
}

cmd_crop() {
  [[ $# -ge 1 ]] || { echo "错误：crop 需要 <目标>。" >&2; usage >&2; exit 2; }
  local target="$1"; shift
  resolve_npz "$target"
  activate_gmr
  cd "$REPO"
  local a headless=0
  for a in "$@"; do
    case "$a" in --start|--end|--start-time|--end-time|--start=*|--end=*|--start-time=*|--end-time=*) headless=1 ;; esac
  done
  if [[ "$headless" -eq 1 ]]; then
    CURRENT_STEP="无界面裁剪"
    python scripts/partymimic_motion.py crop --input "$NPZ" "$@"
  else
    need_display
    CURRENT_STEP="MuJoCo 剪辑器"
    echo "剪辑：$NPZ  （I/O 设起止帧，S 保存；保存时同时生成 padded 并用 PartyMimic 原生加载器校验）"
    python scripts/partymimic_player.py --input "$NPZ" "$@"
  fi
}

cmd_verify() {
  [[ $# -eq 1 ]] || { echo "错误：verify 需要且只需要一个 <目标>。" >&2; usage >&2; exit 2; }
  resolve_npz "$1"
  CURRENT_STEP="PartyMimic 原生加载器校验"
  # PartyMimic 以目录为单位加载：校验 NPZ 所在目录，及同名 *_padded 目录（若存在）。
  local dirs=("$(dirname -- "$NPZ")")
  local stem; stem="$(basename -- "$NPZ" .npz)"
  local padded; padded="$(dirname -- "$(dirname -- "$NPZ")")/${stem%_padded}_padded"
  if [[ "$stem" != *_padded && -d "$padded" ]]; then dirs+=("$padded"); fi
  verify_dir "${dirs[@]}"
}

cmd_generate() {
  local OVERWRITE=0 PADDED=1 VERIFY=1 FORMAT=partymimic TRIM=auto
  local POSITIONAL=()
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --overwrite) OVERWRITE=1 ;;
      --no-padded) PADDED=0 ;;
      --no-verify) VERIFY=0 ;;
      --trim)
        shift
        [[ $# -gt 0 ]] || { echo "错误：--trim 需要参数（N|auto|0）。" >&2; exit 2; }
        TRIM="$1" ;;
      --trim=*) TRIM="${1#--trim=}" ;;
      --format)
        shift
        [[ $# -gt 0 ]] || { echo "错误：--format 需要参数（partymimic|supermimic）。" >&2; exit 2; }
        FORMAT="$1" ;;
      --format=*) FORMAT="${1#--format=}" ;;
      -h|--help) usage; exit 0 ;;
      --) shift; POSITIONAL+=("$@"); break ;;
      -*) echo "错误：未知参数：$1" >&2; usage >&2; exit 2 ;;
      *) POSITIONAL+=("$1") ;;
    esac
    shift
  done
  if [[ "$FORMAT" != "partymimic" && "$FORMAT" != "supermimic" ]]; then
    echo "错误：--format 只能是 partymimic 或 supermimic。" >&2
    exit 2
  fi
  if [[ ${#POSITIONAL[@]} -ne 1 ]]; then
    echo "错误：必须且只能传入一个视频路径。" >&2
    usage >&2
    exit 2
  fi
  if [[ ! -f "${POSITIONAL[0]}" ]]; then
    echo "错误：视频文件不存在或不是普通文件：${POSITIONAL[0]}" >&2
    exit 2
  fi

  local VIDEO
  VIDEO="$(realpath -- "${POSITIONAL[0]}")"
  mkdir -p -- "$DATA_ROOT"
  derive_project "$VIDEO"
  mkdir -p -- "$PROJECT"
  local TARGET="$PROJECT/original.mp4"

  local PM_OUT PM_NPZ PM_PADDED NPZ_OUTPUT CSV_OUTPUT
  PM_OUT="$(pm_dir_of "$PROJECT")"
  PM_NPZ="$PM_OUT/$NAME/$NAME.npz"
  PM_PADDED="$PM_OUT/${NAME}_padded/${NAME}_padded.npz"
  NPZ_OUTPUT="$PROJECT/$NAME.npz"      # 仅 supermimic 旧格式
  CSV_OUTPUT="$PROJECT/$NAME.csv"

  # Legacy SuperMimic output only: point SUPERMIMIC_ROOT at your own SuperMimic checkout.
  local SUPERMIMIC_ROOT="${SUPERMIMIC_ROOT:-}"
  local SUPERMIMIC_PYTHON="$SUPERMIMIC_ROOT/.venv/bin/python"
  local SUPERMIMIC_CONVERTER="$SUPERMIMIC_ROOT/scripts/data/gmr_pkl_to_npz.py"

  local OUTPUT
  if [[ "$FORMAT" == "supermimic" ]]; then
    CURRENT_STEP="SuperMimic 环境检查"
    [[ -n "$SUPERMIMIC_ROOT" ]] || { echo "错误：--format supermimic 需要设置 SUPERMIMIC_ROOT 指向你的 SuperMimic checkout。" >&2; exit 2; }
    [[ -x "$SUPERMIMIC_PYTHON" ]] || { echo "错误：SuperMimic Python 不存在或不可执行：$SUPERMIMIC_PYTHON" >&2; exit 1; }
    [[ -f "$SUPERMIMIC_CONVERTER" ]] || { echo "错误：SuperMimic 转换脚本不存在：$SUPERMIMIC_CONVERTER" >&2; exit 1; }
    if [[ "$OVERWRITE" -eq 0 ]]; then
      for OUTPUT in "$NPZ_OUTPUT" "$CSV_OUTPUT"; do
        if [[ -e "$OUTPUT" ]]; then
          echo "错误：输出已存在，默认不覆盖：$OUTPUT" >&2
          echo "如确认覆盖已有 NPZ/CSV，请添加 --overwrite。" >&2
          exit 1
        fi
      done
    fi
  else
    CURRENT_STEP="输出检查"
    if [[ "$OVERWRITE" -eq 0 ]]; then
      for OUTPUT in "$PM_NPZ" "$PM_PADDED"; do
        if [[ -e "$OUTPUT" ]]; then
          echo "错误：输出已存在，默认不覆盖：$OUTPUT" >&2
          echo "如确认覆盖已有 PartyMimic 动作，请添加 --overwrite。" >&2
          exit 1
        fi
      done
    fi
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

  activate_gmr

  echo "视频：$VIDEO"
  echo "项目：$PROJECT"
  cd "$REPO"

  # 在启动耗时的 PromptHMR/GMR 流水线之前先确认 G1 模型可用（缺失时立即失败，不等到最后转换阶段）。
  CURRENT_STEP="G1 模型预检"
  if ! python -c 'from video2robot.robot import partymimic_motion as pm; pm.load_g1_model(); print("G1 模型：", pm.resolve_model_xml())'; then
    echo "错误：G1 MuJoCo 模型缺失或无法加载；请先运行 ./install.sh（详见 README「G1 模型资源」）。" >&2
    exit 1
  fi

  CURRENT_STEP="PromptHMR → GMR 流水线"
  python scripts/run_pipeline.py --project "$PROJECT" --robot unitree_g1 --phmr-env "$PHMR_ENV" --gmr-env "$GMR_ENV"

  # run_pipeline.py 在跳过阶段时也会返回成功，因此必须检查实际 PKL。
  CURRENT_STEP="GMR 输出检查"
  local ROBOT_PKL="$PROJECT/robot_motion.pkl"
  if [[ ! -f "$ROBOT_PKL" || ! -s "$ROBOT_PKL" ]]; then
    local TRACK1_PKL="$PROJECT/robot_motion_track_1.pkl"
    if [[ -f "$TRACK1_PKL" && -s "$TRACK1_PKL" ]]; then
      ROBOT_PKL="$TRACK1_PKL"
    else
      echo "错误：GMR 流程结束，但未生成有效 PKL：$PROJECT/robot_motion.pkl" >&2
      echo "兼容路径也不存在或为空：$TRACK1_PKL" >&2
      exit 1
    fi
  fi
  echo "GMR PKL：$ROBOT_PKL"

  if [[ "$FORMAT" == "supermimic" ]]; then
    local CONVERT_ARGS=(--input "$ROBOT_PKL" --output "$NPZ_OUTPUT" --output-fps 50 --csv --csv-output "$CSV_OUTPUT")
    [[ "$OVERWRITE" -eq 1 ]] && CONVERT_ARGS+=(--overwrite)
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
    printf '\n完成（旧版 SuperMimic 格式）：PKL + NPZ + CSV 已生成。\n'
    printf 'PKL：%s\nNPZ：%s\nCSV：%s\n' "$ROBOT_PKL" "$NPZ_OUTPUT" "$CSV_OUTPUT"
    return 0
  fi

  # ---- PartyMimic 原生格式：不经过 SuperMimic；robot_motion.pkl 只读。
  # 转换内部会复用 pm prepare 的异常首帧检测，并（除非 --no-verify）用 PartyMimic 原生加载器校验 NPZ 与 padded。
  local CONVERT_ARGS=(convert --input "$ROBOT_PKL" --out-dir "$PM_OUT" --name "$NAME" --trim "$TRIM")
  [[ "$VERIFY" -eq 0 ]] && CONVERT_ARGS+=(--no-verify)
  [[ "$PADDED" -eq 0 ]] && CONVERT_ARGS+=(--no-padded)
  [[ "$OVERWRITE" -eq 1 ]] && CONVERT_ARGS+=(--overwrite)
  CURRENT_STEP="PKL → PartyMimic NPZ 转换"
  python scripts/partymimic_motion.py "${CONVERT_ARGS[@]}"

  CURRENT_STEP="最终产物检查"
  for OUTPUT in "$PM_NPZ" $([[ "$PADDED" -eq 1 ]] && echo "$PM_PADDED"); do
    if [[ ! -f "$OUTPUT" || ! -s "$OUTPUT" ]]; then
      echo "错误：转换结束，但产物不存在或为空：$OUTPUT" >&2
      exit 1
    fi
  done

  trap - ERR
  printf '\n完成：PartyMimic 原生动作已生成%s。\n' "$([[ "$VERIFY" -eq 1 ]] && echo '，并通过 PartyMimic 原生加载器校验')"
  printf 'PKL（原始，未修改）：%s\nNPZ：%s\n' "$ROBOT_PKL" "$PM_NPZ"
  [[ "$PADDED" -eq 1 ]] && printf 'padded 训练片段：%s\n' "$PM_PADDED"
  printf '\n预览：  %q preview %q\n' "$SCRIPT_DIR/video2robot.sh" "$PM_NPZ"
  printf '剪辑：  %q crop %q\n' "$SCRIPT_DIR/video2robot.sh" "$PM_NPZ"
}

# ------------------------------------------------------------------ 分发
SUBCMD="generate"
if [[ $# -gt 0 ]]; then
  case "$1" in
    generate|preview|crop|verify) SUBCMD="$1"; shift ;;
    help) usage; exit 0 ;;
  esac
fi
if [[ $# -eq 0 && "$SUBCMD" != "generate" ]]; then
  echo "错误：$SUBCMD 缺少参数。" >&2; usage >&2; exit 2
fi
if [[ $# -eq 0 ]]; then
  usage >&2; exit 2
fi

case "$SUBCMD" in
  generate) cmd_generate "$@" ;;
  preview)  cmd_preview "$@" ;;
  crop)     cmd_crop "$@" ;;
  verify)   cmd_verify "$@" ;;
esac
