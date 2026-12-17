#!/usr/bin/env bash
# =============================================================================
# video2robot 一键安装 / 环境自检
#
#   ./install.sh                 完整安装（可重复执行，已完成的步骤自动跳过）
#   ./install.sh --check          只做环境自检，不修改任何文件
#
# 设计要点：
#   * 子模块固定为「官方上游仓库 + patches/ 补丁」，不使用 Fork。
#   * 每个步骤都先探测现状，已具备的一律跳过：不重复下载模型、不重装可用环境。
#   * 模型权重不进 Git；已有模型可通过 --model-cache 复用（硬链接，不占额外空间）。
# =============================================================================
set -Eeuo pipefail

CURRENT_STEP="初始化"
trap 'status=$?; echo "错误：${CURRENT_STEP}失败（退出码 ${status}）。" >&2; exit "$status"' ERR

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$SCRIPT_DIR"

RED=$'\033[31m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; BLUE=$'\033[36m'; DIM=$'\033[2m'; RESET=$'\033[0m'
if [[ ! -t 1 ]]; then RED=""; GREEN=""; YELLOW=""; BLUE=""; DIM=""; RESET=""; fi

step() { printf '\n%s==> %s%s\n' "$BLUE" "$*" "$RESET"; }
ok()   { printf '  %s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
skip() { printf '  %s·%s %s\n' "$DIM" "$RESET" "$*"; }
warn() { printf '  %s!%s %s\n' "$YELLOW" "$RESET" "$*" >&2; }
die()  { printf '  %s✗%s %s\n' "$RED" "$RESET" "$*" >&2; exit 1; }

usage() {
  cat <<'EOF'
用法：./install.sh [选项]

选项：
  --check                 只做环境自检并输出报告，不修改任何文件
  --skip-deps             跳过 Conda 环境 / Python 依赖安装
  --skip-models           跳过模型检查与下载（自己已有模型时用）
  --model-cache <DIR>     已有模型所在目录（镜像 PromptHMR/data 结构），缺失的模型
                          会从该目录硬链接过来，避免重复下载；也可用环境变量
                          VIDEO2ROBOT_MODEL_CACHE 指定
  --phmr-env <名称>       PromptHMR 的 Conda 环境名（默认 phmr）。已存在且可用的环境
                          会被直接复用：不重装、不降级 PyTorch、不重建
  --gmr-env <名称>        GMR 的 Conda 环境名（默认 gmr）
  --pt-version <2.4|2.6>  自动搭建 PromptHMR 环境时使用的 PyTorch 版本（默认 2.4，即
                           Python 3.11 + torch 2.4.0+cu121，适配 RTX 20/30/40 系；
                           2.6 = Python 3.12 + torch 2.6.0+cu126）
  --skip-nested           跳过 PromptHMR 的嵌套子模块（chumpy / pytorch3d，
                          只有其可视化渲染会用到）
  --no-conda              不创建 Conda 环境，仅在已激活的环境里装依赖
  -h, --help              显示本帮助

示例：
  ./install.sh                                  # 新机器：初始化子模块、打补丁、装依赖、下模型
  ./install.sh --pt-version 2.4                 # 同上，PromptHMR 用 torch 2.4.0+cu121（默认）
  ./install.sh --model-cache ~/models/data      # 复用已有模型，不重复下载
  ./install.sh --check                          # 只体检，合适放进 CI / 排查环境
EOF
}

# ---------------------------------------------------------------- 参数解析
CHECK_ONLY=0
DO_DEPS=1
DO_MODELS=1
USE_CONDA=1
DO_NESTED=1
MODEL_CACHE="${VIDEO2ROBOT_MODEL_CACHE:-}"
PHMR_ENV=""
PHMR_ENV_EXPLICIT=0
GMR_ENV="gmr"
PT_VERSION="2.4"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --check)       CHECK_ONLY=1; shift ;;
    --skip-deps)   DO_DEPS=0; shift ;;
    --skip-models) DO_MODELS=0; shift ;;
    --skip-nested) DO_NESTED=0; shift ;;
    --no-conda)    USE_CONDA=0; shift ;;
    --model-cache) MODEL_CACHE="${2:?--model-cache 需要目录参数}"; shift 2 ;;
    --model-cache=*) MODEL_CACHE="${1#*=}"; shift ;;
    --phmr-env)    PHMR_ENV="${2:?--phmr-env 需要环境名}"; PHMR_ENV_EXPLICIT=1; shift 2 ;;
    --phmr-env=*)  PHMR_ENV="${1#*=}"; PHMR_ENV_EXPLICIT=1; shift ;;
    --gmr-env)     GMR_ENV="${2:?--gmr-env 需要环境名}"; shift 2 ;;
    --gmr-env=*)   GMR_ENV="${1#*=}"; shift ;;
    --pt-version)  PT_VERSION="${2:?--pt-version 需要版本号}"; shift 2 ;;
    --pt-version=*) PT_VERSION="${1#*=}"; shift ;;
    -h|--help)     usage; exit 0 ;;
    *) die "未知参数：$1（用 --help 查看用法）" ;;
  esac
done

PATCH_DIR="$SCRIPT_DIR/patches"
PROMPTHMR_DIR="$SCRIPT_DIR/third_party/PromptHMR"
GMR_DIR="$SCRIPT_DIR/third_party/GMR"

# G1 MuJoCo 模型（视频转换的最后一步和播放器都要用）：固定到 PartyMimic 训练所用 mjlab v1.6.0 的
# 同一份 MJCF + 网格，只下载 g1.xml 及其引用的文件。模型不进 Git，由本脚本获取到 assets/g1/。
G1_DIR="$SCRIPT_DIR/assets/g1"
G1_XML="$G1_DIR/g1.xml"
G1_MANIFEST="$G1_DIR/manifest.txt"
G1_UPSTREAM_BASE="https://raw.githubusercontent.com/mujocolab/mjlab/v1.6.0/src/mjlab/asset_zoo/robots/unitree_g1/xmls"

ISSUES=()       # 自检发现的问题（致命）
NOTES=()        # 提示信息（非致命）
issue() { ISSUES+=("$*"); }
note()  { NOTES+=("$*"); }

# ---------------------------------------------------------------- Conda 辅助
CONDA_BIN=""
detect_conda() {
  if command -v conda >/dev/null 2>&1; then
    CONDA_BIN="$(command -v conda)"
    return 0
  fi
  local c
  for c in "$HOME/miniconda3" "$HOME/anaconda3" "$HOME/miniforge3" "$HOME/mambaforge"; do
    if [[ -x "$c/bin/conda" ]]; then CONDA_BIN="$c/bin/conda"; return 0; fi
  done
  return 1
}

env_exists() {  # $1 = 环境名
  [[ -n "$CONDA_BIN" ]] || return 1
  local prefix
  prefix="$("$CONDA_BIN" info --base 2>/dev/null)/envs/$1"
  [[ -d "$prefix" ]]
}

env_python() {  # $1 = 环境名 -> 该环境的 python 路径
  printf '%s/envs/%s/bin/python' "$("$CONDA_BIN" info --base)" "$1"
}

# 在指定环境里执行命令（不依赖 conda activate，避免 set -u 与钩子脚本冲突）
run_in_env() {  # $1 = 环境名, 其余 = 命令
  local env_name="$1"; shift
  local py; py="$(env_python "$env_name")"
  [[ -x "$py" ]] || return 127
  env -u PYTHONPATH -u PYTHONHOME "$py" "$@"
}

# 在指定环境的某个目录里执行命令（子模块内的包需以子模块为 cwd 才能导入）
run_in_env_at() {  # $1 = 环境名, $2 = 工作目录, 其余 = 命令
  local env_name="$1" workdir="$2"; shift 2
  local py; py="$(env_python "$env_name" 2>/dev/null || echo '')"
  [[ -x "$py" ]] || return 127
  ( cd -- "$workdir" && env -u PYTHONPATH -u PYTHONHOME "$py" "$@" )
}

# ---------------------------------------------------------------- 1. 预检
step "1/7 预检"
command -v git >/dev/null 2>&1 || die "未找到 git"
ok "git $(git --version | awk '{print $3}')"
command -v curl >/dev/null 2>&1 || die "未找到 curl（获取 G1 模型资源与权重需要）"

[[ -f "$SCRIPT_DIR/video2robot.sh" ]] || die "当前目录不像 video2robot 仓库根目录：$SCRIPT_DIR"

if detect_conda; then ok "conda：$CONDA_BIN"; else
  if [[ "$DO_DEPS" -eq 1 && "$USE_CONDA" -eq 1 ]]; then
    die "未找到 conda；如已手动建好环境，可加 --no-conda 跳过环境创建"
  fi
  warn "未找到 conda（--no-conda 模式继续）"
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  ok "GPU：$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
else
  warn "未检测到 nvidia-smi：PromptHMR 需要 CUDA GPU，后续步骤可能失败"
fi


# ---------------------------------------------------------------- 2. 子模块
step "2/7 子模块（官方上游 + 补丁）"

if [[ "$CHECK_ONLY" -eq 0 ]]; then
  # 老 clone 里 .gitmodules 曾指向 Fork：先同步 URL，再更新。
  # 注意：这里不用 --recursive —— PromptHMR 的嵌套子模块声明就在本仓库的补丁里，
  # 必须先打补丁才能递归初始化。
  git submodule sync >/dev/null
  git submodule update --init
fi

check_submodule() {  # $1 = 相对路径, $2 = 期望 commit
  local rel="$1" want="$2" have
  [[ -d "$rel" && -e "$rel/.git" ]] || { issue "子模块缺失：$rel（运行 ./install.sh 初始化）"; return 1; }
  have="$(git -C "$rel" rev-parse HEAD 2>/dev/null || echo '')"
  if [[ -n "$want" && "$have" != "$want" ]]; then
    issue "子模块 $rel 处于 $have，应为 $want"
    note "在 $rel 中执行 git checkout --detach $want 回到锁定版本"
    return 1
  fi
  local url; url="$(git -C "$rel" remote get-url origin 2>/dev/null || echo '')"
  case "$url" in
    *taeyoun811/*) issue "子模块 $rel 仍指向 Fork：$url"; note "运行 git submodule sync --recursive 切换到官方源" ;;
    "")            issue "子模块 $rel 没有 origin 远端" ;;
    *)             ok "$rel @ ${have:0:8} ← $url" ;;
  esac
  return 0
}

submodule_ok() {
  local rel="$1" want
  # 以索引为准（反映即将提交/已提交的锁定版本），退化时读 HEAD
  want="$(git ls-files -s -- "$rel" 2>/dev/null | awk '{print $2}' | head -1)"
  [[ -z "$want" ]] && want="$(git ls-tree HEAD "$rel" 2>/dev/null | awk '$2=="commit"{print $3}')"
  check_submodule "$rel" "$want"
}

submodule_ok third_party/GMR || true
submodule_ok third_party/PromptHMR || true

# ---------------------------------------------------------------- 3. 补丁
step "3/7 补丁应用"

[[ -f "$PATCH_DIR/series" ]] || die "缺少补丁清单：$PATCH_DIR/series"

apply_one_patch() {  # $1 = 子模块相对路径, $2 = 补丁文件（相对 patches/）
  local rel="$1" patch="$PATCH_DIR/$2"
  [[ -f "$patch" ]] || { issue "补丁文件缺失：$patch"; return 1; }

  if git -C "$rel" apply --check --reverse --whitespace=nowarn "$patch" >/dev/null 2>&1; then
    ok "$rel ← $2（已应用）"
    return 0
  fi
  if git -C "$rel" apply --check --whitespace=nowarn "$patch" >/dev/null 2>&1; then
    if [[ "$CHECK_ONLY" -eq 1 ]]; then
      issue "$rel 未应用补丁：$2"
      return 1
    fi
    git -C "$rel" apply --whitespace=nowarn "$patch"
    ok "$rel ← $2（已应用）"
    return 0
  fi
  issue "$rel 无法应用补丁 $2（上游文件已变化，或应用的是旧版补丁）"
  note "重置该子模块后重试（不会删模型，模型在 .gitignore 内）：git -C $rel checkout -- . && git -C $rel clean -fd && ./install.sh"
  return 1
}

while IFS=$'\t' read -r rel patch; do
  [[ -z "${rel:-}" || "$rel" == \#* ]] && continue
  [[ -d "$rel" ]] || { issue "补丁目标子模块缺失：$rel"; continue; }
  apply_one_patch "$rel" "$patch" || true
done < "$PATCH_DIR/series"

# PromptHMR 的嵌套子模块（chumpy / pytorch3d）只被其可视化渲染用到。
# 它们的声明来自上面刚应用的 .gitmodules，因此必须排在补丁之后。
if [[ -d "$PROMPTHMR_DIR/.git" || -e "$PROMPTHMR_DIR/.git" ]]; then
  if git -C "$PROMPTHMR_DIR" submodule status 2>/dev/null | grep -q '^[-+]'; then
    if [[ "$CHECK_ONLY" -eq 1 ]]; then
      note "PromptHMR 嵌套子模块未初始化（仅可视化渲染需要）：git -C third_party/PromptHMR submodule update --init"
    elif [[ "$DO_NESTED" -eq 1 ]]; then
      CURRENT_STEP="PromptHMR 嵌套子模块"
      if git -C "$PROMPTHMR_DIR" submodule update --init --depth 1 >/dev/null 2>&1; then
        ok "PromptHMR 嵌套子模块已初始化"
      else
        warn "嵌套子模块初始化失败（不影响姿态提取与重定向）"
        note "需要可视化时手动执行：git -C third_party/PromptHMR submodule update --init"
      fi
    else
      skip "已按要求跳过 PromptHMR 嵌套子模块"
    fi
  else
    ok "PromptHMR 嵌套子模块就绪"
  fi
fi

# ---------------------------------------------------------------- 4. 依赖
step "4/7 Python 依赖"

# 环境名：默认 phmr（与 video2robot.sh / scripts/run_pipeline.py / web/tasks.py 的默认值一致）；
# 显式 --phmr-env 优先。phmr 不存在但已有可用的旧环境 phmr_pt* 时直接复用它（见下方「复用优先」），
# 不强制重建环境，也不降级 / 升级 PyTorch。
if [[ -z "$PHMR_ENV" ]]; then PHMR_ENV="phmr"; fi
ok "GMR 环境：$GMR_ENV"

# ---- 系统依赖（可执行文件层面）
if command -v ffmpeg >/dev/null 2>&1; then
  ok "ffmpeg $(ffmpeg -version 2>/dev/null | head -1 | awk '{print $3}')"
else
  issue "缺少系统依赖 ffmpeg（非 MP4 输入转码必需；MP4 输入不受影响）"
  note "安装 ffmpeg：conda install -c conda-forge ffmpeg -y  或  sudo apt install ffmpeg"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  ok "CUDA 驱动 $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
else
  issue "缺少 CUDA 驱动（nvidia-smi 不可用），PromptHMR 无法运行"
fi

import_ok() {  # $1 = 环境名, $2 = 工作目录（可为空）, 其余 = 模块
  local env_name="$1" workdir="${2:-$SCRIPT_DIR}"; shift 2
  run_in_env_at "$env_name" "$workdir" - "$@" <<'PY' >/dev/null 2>&1
import importlib, sys
for m in sys.argv[1:]:
    importlib.import_module(m)
PY
}

# 复用优先：phmr 不存在时，若旧的 phmr_pt* 环境已经装好且可用，就直接复用它，
# 不新建环境、不重装 / 降级 torch。
phmr_env_usable() {  # $1 = 环境名：核心依赖 + CUDA 扩展都能导入
  import_ok "$1" "$PROMPTHMR_DIR" torch prompt_hmr torch_scatter xformers droid_backends_intr
}
if [[ -n "$CONDA_BIN" && "$PHMR_ENV_EXPLICIT" -eq 0 ]] && ! env_exists "$PHMR_ENV"; then
  for legacy in phmr_pt2.4 phmr_pt2.6; do
    if env_exists "$legacy" && phmr_env_usable "$legacy"; then
      warn "未找到 $PHMR_ENV，改用已装好的 $legacy（复用现有环境：不重建、不降级 PyTorch）"
      note "建议统一环境名：conda rename -n $legacy phmr（之后 video2robot.sh 无需 PHMR_ENV 覆盖）"
      PHMR_ENV="$legacy"
      break
    elif env_exists "$legacy"; then
      note "检测到旧环境 $legacy（依赖不完整，未复用）：conda rename -n $legacy $PHMR_ENV，或用 --phmr-env $legacy"
    fi
  done
fi
ok "PromptHMR 环境：$PHMR_ENV"

# 现有环境信息（只读，不改动环境）：便于区分「原始实验环境」与「WSL 部署环境」的依赖版本。
if [[ -n "$CONDA_BIN" ]] && env_exists "$PHMR_ENV"; then
  phmr_info="$(run_in_env "$PHMR_ENV" -c 'import sys, torch; print("python %s · torch %s · cuda %s" % (sys.version.split()[0], torch.__version__, torch.version.cuda or "cpu"))' 2>/dev/null || echo '')"
  if [[ -n "$phmr_info" ]]; then
    ok "现有环境可用：$phmr_info"
    phmr_tv_cur="$(run_in_env "$PHMR_ENV" -c 'import torch; print(torch.__version__.split("+")[0])' 2>/dev/null || echo '')"
    if [[ -n "$phmr_tv_cur" && "$phmr_tv_cur" != "$PT_VERSION".* ]]; then
      note "现有 torch $phmr_tv_cur 与 --pt-version $PT_VERSION 不同：按兼容复用，不重装、不降级 torch"
    fi
  fi
fi

ensure_env() {  # $1 = 环境名, $2 = Python 版本
  local env_name="$1" pyver="${2:-3.11}"
  [[ "$USE_CONDA" -eq 1 && -n "$CONDA_BIN" ]] || return 0
  env_exists "$env_name" && return 0
  [[ "$CHECK_ONLY" -eq 1 ]] && { issue "Conda 环境不存在：$env_name"; return 1; }
  CURRENT_STEP="创建 Conda 环境 $env_name"
  printf '  %s·%s 创建环境 %s (python=%s)…\n' "$DIM" "$RESET" "$env_name" "$pyver"
  "$CONDA_BIN" create -y -n "$env_name" "python=$pyver" >/dev/null || die "创建环境 $env_name 失败"
  ok "已创建 $env_name (python=$pyver)"
}

# 预编译 CUDA 轮子（lietorch / droid_backends_intr / detectron2 / sam2）不在 Git 里。
# 先尝试从 --model-cache 复用 data/wheels，再按 cpXY 标签安装；都没有时由调用方回退到源码编译。
link_phmr_wheels() {
  [[ -d "$PROMPTHMR_DIR/data/wheels" ]] && return 0
  [[ -n "$MODEL_CACHE" ]] || return 1
  local cand
  for cand in "$MODEL_CACHE/wheels" "$MODEL_CACHE/data/wheels" \
              "$MODEL_CACHE/third_party/PromptHMR/data/wheels"; do
    if [[ -d "$cand" ]]; then
      mkdir -p -- "$PROMPTHMR_DIR/data"
      cp -al -- "$cand" "$PROMPTHMR_DIR/data/wheels" 2>/dev/null \
        || cp -a -- "$cand" "$PROMPTHMR_DIR/data/wheels"
      ok "已从缓存复用预编译轮子 data/wheels"
      return 0
    fi
  done
  return 1
}

install_phmr_wheels() {  # $1 = python 版本（如 3.12）
  local pyver="$1" wheel_dir="$PROMPTHMR_DIR/data/wheels" w f installed=0
  local tag="cp${pyver//./}"         # 3.12 -> cp312
  [[ -d "$wheel_dir" ]] || return 1
  for w in lietorch droid_backends_intr detectron2 sam2; do
    f="$(find "$wheel_dir" -maxdepth 1 -name "${w}-*${tag}-*.whl" 2>/dev/null | head -1)"
    if [[ -n "$f" ]]; then
      if run_in_env "$PHMR_ENV" -m pip install --quiet "$f" >/dev/null 2>&1; then
        [[ "$w" == droid_backends_intr ]] && installed=1
      else
        warn "轮子安装失败：$(basename -- "$f")"
      fi
    fi
  done
  return $(( installed == 1 ? 0 : 1 ))
}

# PromptHMR 环境的依赖清单与上游 scripts/install.sh 保持一致：
#   --pt-version 2.4（默认）→ Python 3.11 + torch 2.4.0+cu121 + cp311 预编译轮子（RTX 20/30/40 系）
#   --pt-version 2.6        → Python 3.12 + torch 2.6.0+cu126 + cp312 预编译轮子
# 预编译 CUDA 轮子（data/wheels）优先；只有轮子缺失时才回退到源码编译 droidcalib，
# 正常流程不需要 nvcc、系统 CUDA Toolkit 或更换显卡驱动。
provision_phmr_env() {
  local pyver torch_ver tv_ver ta_ver cu_tag xformers_ver
  case "$PT_VERSION" in
    2.4) pyver=3.11; torch_ver=2.4.0; tv_ver=0.19.0; ta_ver=2.4.0; cu_tag=cu121; xformers_ver=0.0.27.post2 ;;
    2.6) pyver=3.12; torch_ver=2.6.0; tv_ver=0.21.0; ta_ver=2.6.0; cu_tag=cu126; xformers_ver=0.0.29.post2 ;;
    *)   die "不支持的 --pt-version：$PT_VERSION（仅 2.4 / 2.6）" ;;
  esac
  ensure_env "$PHMR_ENV" "$pyver" || return 1
  env_exists "$PHMR_ENV" || return 1


  CURRENT_STEP="安装 PromptHMR 依赖"
  printf '  %s·%s 安装 PyTorch %s + %s（首次约 2–3 GB，耗时较长）…\n' "$DIM" "$RESET" "$torch_ver" "$cu_tag"
  run_in_env "$PHMR_ENV" -m pip install --quiet --upgrade pip setuptools >/dev/null 2>&1 || true
  run_in_env "$PHMR_ENV" -m pip install --quiet \
      "torch==$torch_ver" "torchvision==$tv_ver" "torchaudio==$ta_ver" \
      --index-url "https://download.pytorch.org/whl/$cu_tag" >/dev/null \
    || { issue "PyTorch 安装失败"; return 1; }
  ok "PyTorch $torch_ver+$cu_tag 已安装"

  # DROID-SLAM 依赖：torch_scatter 必须与 torch 版本/ CUDA 轮子匹配
  CURRENT_STEP="安装 torch-scatter"
  run_in_env "$PHMR_ENV" -m pip install --quiet torch-scatter \
      -f "https://data.pyg.org/whl/torch-${torch_ver}+${cu_tag}.html" >/dev/null 2>&1 \
    || run_in_env "$PHMR_ENV" -m pip install --quiet torch-scatter >/dev/null 2>&1 \
    || warn "torch-scatter 安装失败（DROID-SLAM 相机标定将不可用）"
  run_in_env "$PHMR_ENV" -m pip install --quiet -U "xformers==$xformers_ver" \
      --index-url "https://download.pytorch.org/whl/$cu_tag" --no-deps >/dev/null 2>&1 \
    || warn "xformers 安装失败（部分加速路径不可用）"

  CURRENT_STEP="安装 PromptHMR requirements"
  run_in_env_at "$PHMR_ENV" "$PROMPTHMR_DIR" -m pip install --quiet -r requirements.txt >/dev/null \
    || { issue "requirements.txt 安装失败"; return 1; }


  run_in_env_at "$PHMR_ENV" "$PROMPTHMR_DIR" -m pip install --quiet -e python_libs/chumpy \
      --no-build-isolation >/dev/null 2>&1 || warn "chumpy 安装失败（部分功能可能不可用）"

  # 预编译 CUDA 轮子优先（免去本地编译 CUDA 扩展）
  link_phmr_wheels >/dev/null 2>&1 || true
  if ! install_phmr_wheels "$pyver"; then
    CURRENT_STEP="编译 droidcalib CUDA 扩展"
    printf '  %s·%s 未找到可用轮子，尝试源码编译…\n' "$DIM" "$RESET"
    if run_in_env_at "$PHMR_ENV" "$PROMPTHMR_DIR/pipeline/droidcalib" setup.py install >/dev/null 2>&1; then
      ok "droid_backends_intr 已编译安装"
    else
      warn "droidcalib 编译失败（下面统一核对会给出结论）"
    fi
  fi
  return 0
}

# ---- GMR
if env_exists "$GMR_ENV"; then
  if import_ok "$GMR_ENV" "$GMR_DIR" general_motion_retargeting mujoco numpy; then
    ok "GMR 已安装（general_motion_retargeting / mujoco 可导入）"
  elif [[ "$CHECK_ONLY" -eq 1 ]]; then
    issue "$GMR_ENV 环境里无法导入 general_motion_retargeting / mujoco"
  elif [[ "$DO_DEPS" -eq 1 ]]; then
    CURRENT_STEP="安装 GMR 依赖"
    run_in_env "$GMR_ENV" -m pip install -e "$GMR_DIR" >/dev/null \
      && ok "GMR 依赖已安装" || issue "GMR 依赖安装失败（手工执行：conda run -n $GMR_ENV pip install -e third_party/GMR）"
  fi
elif [[ "$DO_DEPS" -eq 1 ]]; then
  ensure_env "$GMR_ENV" 3.10 || true
  if env_exists "$GMR_ENV"; then
    CURRENT_STEP="安装 GMR 依赖"
    run_in_env "$GMR_ENV" -m pip install -e "$GMR_DIR" >/dev/null \
      && ok "GMR 依赖已安装" || issue "GMR 依赖安装失败"
  fi
else
  issue "GMR 环境不存在：$GMR_ENV"
fi

# ---- Tkinter / 中文字体 / UTF-8 locale（MuJoCo 播放器与剪辑器）
if env_exists "$GMR_ENV"; then
  if import_ok "$GMR_ENV" "$GMR_DIR" tkinter; then
    ok "Tkinter 可用（${GMR_ENV} 环境）"
  else
    if [[ "$DO_DEPS" -eq 1 && "$CHECK_ONLY" -eq 0 && "$USE_CONDA" -eq 1 && -n "$CONDA_BIN" ]]; then
      CURRENT_STEP="安装 Tkinter（$GMR_ENV）"
      # 只补 tk，避免为了播放器改动 torch / Python 版本。
      "$CONDA_BIN" install -y --no-update-deps -n "$GMR_ENV" tk >/dev/null 2>&1 || true
    fi
    if import_ok "$GMR_ENV" "$GMR_DIR" tkinter; then
      ok "Tkinter 已安装（${GMR_ENV} 环境）"
    else
      issue "缺少 Tkinter（${GMR_ENV} 环境）：播放器/剪辑器无法打开"
      note "修复：conda install -y --no-update-deps -n $GMR_ENV tk"
    fi
  fi
fi

# Tk 的中文显示取决于当前 shell 的 UTF-8 locale；缺字体和编码不是同一个原因。
tk_locale="${LC_ALL:-${LC_CTYPE:-${LANG:-}}}"
if [[ "${tk_locale^^}" == *UTF-8* || "${tk_locale^^}" == *UTF8* ]]; then
  ok "locale：${tk_locale}（UTF-8）"
else
  issue "当前 locale 非 UTF-8（${tk_locale:-未设置}），MuJoCo 播放器的 Tk 中文可能乱码"
  note "设置后重开终端：sudo locale-gen zh_CN.UTF-8; 在 ~/.bashrc 中加入 export LANG=zh_CN.UTF-8 与 export LC_ALL=zh_CN.UTF-8"
fi

# apt 安装中文字体：仅在缺少字体、且当前用户可无密码提权时自动执行。
apt_install_fonts() {
  command -v apt-get >/dev/null 2>&1 || return 1
  local sudo_cmd=()
  if [[ "$EUID" -ne 0 ]]; then
    command -v sudo >/dev/null 2>&1 || return 1
    sudo -n true 2>/dev/null || return 1
    sudo_cmd=(sudo -n)
  fi
  "${sudo_cmd[@]}" apt-get install -y fonts-noto-cjk fontconfig >/dev/null 2>&1
}
if command -v fc-list >/dev/null 2>&1 && fc-list :lang=zh family 2>/dev/null | grep -q .; then
  ok "中文字体可用（fc-list :lang=zh 有结果）"
else
  if [[ "$DO_DEPS" -eq 1 && "$CHECK_ONLY" -eq 0 ]] && apt_install_fonts; then
    command -v fc-cache >/dev/null 2>&1 && fc-cache -f >/dev/null 2>&1 || true
  fi
  if command -v fc-list >/dev/null 2>&1 && fc-list :lang=zh family 2>/dev/null | grep -q .; then
    ok "中文字体已安装"
  else
    issue "缺少 fontconfig 或中文字体：Tk 播放器中文会显示方块"
    note "修复：sudo apt-get install -y fonts-noto-cjk fontconfig && fc-cache -f"
  fi
fi

# ---- PromptHMR
phmr_ready=0
if env_exists "$PHMR_ENV"; then
  if import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" torch prompt_hmr torch_scatter xformers; then
    ok "PromptHMR 已安装（torch/prompt_hmr/torch_scatter/xformers 可导入）"
    phmr_ready=1
  elif [[ "$CHECK_ONLY" -eq 1 ]]; then
    issue "$PHMR_ENV 环境缺少 torch / prompt_hmr / torch_scatter / xformers"
  elif [[ "$DO_DEPS" -eq 1 ]]; then
    CURRENT_STEP="补齐 PromptHMR 依赖"
    # 复用优先：现有环境只补缺失的包，绝不重装 / 降级 / 升级 torch，也不重建环境。
    phmr_tv="$(run_in_env "$PHMR_ENV" -c 'import torch;print(torch.__version__.split("+")[0])' 2>/dev/null || echo '')"
    phmr_cu="$(run_in_env "$PHMR_ENV" -c 'import torch;print((torch.version.cuda or "").replace(".",""))' 2>/dev/null || echo '')"
    if [[ -n "$phmr_tv" ]]; then
      if [[ -n "$phmr_cu" ]]; then
        run_in_env "$PHMR_ENV" -m pip install --quiet torch-scatter \
            -f "https://data.pyg.org/whl/torch-${phmr_tv}+cu${phmr_cu}.html" >/dev/null 2>&1 \
          && ok "已补装 torch-scatter" \
          || warn "torch-scatter 补装失败（可从上游 data/wheels 或 pyg 轮子源安装）"
      else
        run_in_env "$PHMR_ENV" -m pip install --quiet torch-scatter >/dev/null 2>&1 \
          && ok "已补装 torch-scatter" \
          || warn "torch-scatter 补装失败（可从上游 data/wheels 或 pyg 轮子源安装）"
      fi
      if ! import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" xformers; then
        # xformers 必须与 torch 主次版本匹配：2.4 → 0.0.27.post2，2.6 → 0.0.29.post2；
        # 其它版本不钉版本号，交给 pip 选与当前 torch 匹配的轮子（不改动 torch）。
        case "$phmr_tv" in
          2.4.*) phmr_xf="0.0.27.post2" ;;
          2.6.*) phmr_xf="0.0.29.post2" ;;
          *)     phmr_xf="" ;;
        esac
        if [[ -n "$phmr_xf" && -n "$phmr_cu" ]]; then
          run_in_env "$PHMR_ENV" -m pip install --quiet -U "xformers==$phmr_xf" \
              --index-url "https://download.pytorch.org/whl/cu${phmr_cu}" --no-deps >/dev/null 2>&1 \
            && ok "已补装 xformers $phmr_xf" \
            || warn "xformers 补装失败（PromptHMR 模型导入会失败）"
        else
          run_in_env "$PHMR_ENV" -m pip install --quiet -U xformers --no-deps >/dev/null 2>&1 \
            && ok "已补装 xformers（按 torch $phmr_tv 自动匹配）" \
            || warn "xformers 补装失败（PromptHMR 模型导入会失败）"
        fi
      fi
    else
      note "环境 $PHMR_ENV 里没有可用的 torch，未做任何改动；请另建环境（--phmr-env 新名字），不要覆盖现有环境"
    fi
    if import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" torch prompt_hmr torch_scatter xformers; then
      ok "PromptHMR 依赖已补齐"
      phmr_ready=1
    else
      note "仍不完整；可另建环境：cd third_party/PromptHMR && bash scripts/install.sh --pt_version=$PT_VERSION --world-video=true"
      note "（上游脚本会新建 phmr_pt$PT_VERSION，不会改动现有环境；装完 conda rename -n phmr_pt$PT_VERSION $PHMR_ENV）"
    fi
  fi
else
  # 只有在没有任何可用环境时才新建（上面的「复用优先」已经尝试过旧环境）。
  if [[ "$DO_DEPS" -eq 1 && "$USE_CONDA" -eq 1 && "$CHECK_ONLY" -eq 0 ]]; then
    provision_phmr_env || true
    if import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" torch prompt_hmr torch_scatter xformers; then
      ok "PromptHMR 环境已搭建（torch/prompt_hmr/torch_scatter/xformers 可导入）"
      phmr_ready=1
    else
      issue "PromptHMR 环境搭建未完成"
    fi
  else
    issue "PromptHMR 环境不存在：$PHMR_ENV"
    note "创建方法：./install.sh（自动搭建），或 cd third_party/PromptHMR && bash scripts/install.sh --pt_version=$PT_VERSION --world-video=true"
    note "上游脚本建的环境名是 phmr_pt$PT_VERSION，装完统一改名：conda rename -n phmr_pt$PT_VERSION $PHMR_ENV"
  fi
fi

# httpx 走 SOCKS 代理时的 socksio 支持：没有它，权重下载会在代理环境下直接报错。
if [[ "$phmr_ready" -eq 1 ]] && ! import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" socksio; then
  if [[ "$DO_DEPS" -eq 1 && "$CHECK_ONLY" -eq 0 ]] \
     && run_in_env "$PHMR_ENV" -m pip install --quiet "httpx[socks]" >/dev/null 2>&1; then
    ok "已安装 httpx[socks]（SOCKS 代理下载支持）"
  else
    if [[ -n "${http_proxy:-}${https_proxy:-}${all_proxy:-}${HTTP_PROXY:-}${HTTPS_PROXY:-}${ALL_PROXY:-}" ]]; then
      issue "缺少 socksio，当前代理环境下权重下载会失败（pip install httpx[socks]）"
    else
      note "未安装 httpx[socks]：直连不受影响，使用 SOCKS 代理下载权重时需补装"
    fi
  fi
fi

# CUDA 扩展 droid_backends_intr（DROID-SLAM 相机标定必需）——不论环境是新建还是既有，
# 只要环境可用就单独核对，避免「环境刚建好但扩展缺失」被误判为完成。
if [[ "$phmr_ready" -eq 1 ]]; then
  if import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" torch droid_backends_intr; then
    ok "droid_backends_intr 可导入"
  else
    repaired=0
    if [[ "$DO_DEPS" -eq 1 && "$CHECK_ONLY" -eq 0 ]]; then
      phmr_pyver="$(run_in_env "$PHMR_ENV" -c 'import sys;print("%d.%d"%sys.version_info[:2])' 2>/dev/null || echo 3.12)"
      if link_phmr_wheels >/dev/null 2>&1 && install_phmr_wheels "$phmr_pyver"; then
        ok "droid_backends_intr 已从预编译轮子安装"
        repaired=1
      fi
    fi
    if [[ "$repaired" -eq 0 ]]; then
      issue "缺少 GPU 扩展 droid_backends_intr（DROID-SLAM 相机标定必需）"
      note "优先用预编译轮子（无需 nvcc / 系统 CUDA Toolkit / 换驱动）："
      note "  pip install third_party/PromptHMR/data/wheels/{lietorch,droid_backends_intr,detectron2,sam2}-*cp311*.whl"
      note "  （轮子随 data/ 一起提供；可从已部署机器复制 data/，或用 --model-cache 复用）"
      if command -v nvcc >/dev/null 2>&1; then
        note "确有 nvcc 且版本与 torch 一致时才考虑源码编译：cd third_party/PromptHMR/pipeline/droidcalib && python setup.py install"
      fi
    fi
  fi
fi

# ---------------------------------------------------------------- 5. G1 模型资源
step "5/7 G1 模型资源（固定 mjlab v1.6.0，不纳入 Git）"

[[ -f "$G1_MANIFEST" ]] || die "缺少 G1 模型清单：$G1_MANIFEST"

# 只取清单里列出的 g1.xml 及它引用的 STL，逐个核对 SHA-256；已有且一致的文件不重新下载。
g1_file_ok() {  # $1 = sha256, $2 = 相对 assets/g1 的路径
  local f="$G1_DIR/$2"
  [[ -f "$f" ]] || return 1
  [[ "$(sha256sum -- "$f" 2>/dev/null | awk '{print $1}')" == "$1" ]]
}

g1_missing=()
while read -r want rel || [[ -n "${want:-}" ]]; do
  [[ -z "${want:-}" || "$want" == \#* ]] && continue
  g1_file_ok "$want" "$rel" || g1_missing+=("$want $rel")
done < "$G1_MANIFEST"

if [[ "${#g1_missing[@]}" -eq 0 ]]; then
  ok "G1 模型资源齐全（g1.xml + 引用网格，SHA-256 与固定清单一致）"
elif [[ "$DO_MODELS" -eq 1 && "$CHECK_ONLY" -eq 0 ]]; then
  CURRENT_STEP="下载 G1 模型资源"
  mkdir -p -- "$G1_DIR/assets"
  g1_curl_failed=0
  for item in "${g1_missing[@]}"; do
    want="${item%% *}"; rel="${item#* }"
    mkdir -p -- "$(dirname -- "$G1_DIR/$rel")"
    if ! curl -fsSL --retry 3 --connect-timeout 20 "$G1_UPSTREAM_BASE/$rel" -o "$G1_DIR/$rel"; then
      warn "下载失败：$G1_UPSTREAM_BASE/$rel"
      g1_curl_failed=1
      continue
    fi
    if [[ "$(sha256sum -- "$G1_DIR/$rel" | awk '{print $1}')" != "$want" ]]; then
      warn "SHA-256 不匹配，删除：$rel"
      rm -f -- "$G1_DIR/$rel"
      g1_curl_failed=1
    fi
  done
  if [[ "$g1_curl_failed" -eq 0 ]]; then
    ok "G1 模型资源已下载：$G1_DIR"
  else
    issue "G1 模型资源下载不完整（来源：$G1_UPSTREAM_BASE）"
    note "网络可用时重新运行 ./install.sh；也可从已部署机器复制 assets/g1/ 整个目录"
  fi
else
  issue "缺少 G1 模型资源（${#g1_missing[@]} 个文件）：运行 ./install.sh 获取，模型将下载到 $G1_DIR"
fi

# 安装阶段就加载校验，避免等到视频推理结束后才发现模型不可用。
g1_verifier=""
if env_exists "$GMR_ENV" && import_ok "$GMR_ENV" "$GMR_DIR" mujoco numpy; then
  g1_verifier="$GMR_ENV"
elif env_exists "$PHMR_ENV" && import_ok "$PHMR_ENV" "$PROMPTHMR_DIR" mujoco numpy; then
  g1_verifier="$PHMR_ENV"
fi
if [[ -n "$g1_verifier" ]]; then
  if [[ "$g1_verifier" == "$GMR_ENV" ]]; then
    g1_check_cmd=(run_in_env_at "$GMR_ENV" "$GMR_DIR" "$SCRIPT_DIR/scripts/check_g1_model.py" --xml "$G1_XML")
  else
    g1_check_cmd=(run_in_env_at "$PHMR_ENV" "$PROMPTHMR_DIR" "$SCRIPT_DIR/scripts/check_g1_model.py" --xml "$G1_XML")
  fi
  if "${g1_check_cmd[@]}" >/dev/null 2>&1; then
    ok "G1 模型可正常加载（29 DoF，30 刚体，关节顺序与 PartyMimic 一致）"
  elif [[ "$CHECK_ONLY" -eq 0 ]]; then
    issue "G1 模型校验失败（详细原因：${g1_verifier} 环境运行 python scripts/check_g1_model.py）"
  else
    issue "G1 模型校验失败（${#g1_missing[@]} 个文件缺失或内容不符）"
  fi
else
  issue "没有可用于加载校验 G1 模型的 Python 环境（需要 ${GMR_ENV} 或 ${PHMR_ENV} 里的 mujoco/numpy）"
fi

# ---------------------------------------------------------------- 6. 模型权重
step "6/7 模型权重（不纳入 Git）"

# PromptHMR 推理所需权重（相对 third_party/PromptHMR）
PHMR_WEIGHTS=(
  data/pretrain/phmr/checkpoint.ckpt
  data/pretrain/phmr/config.yaml
  data/pretrain/phmr_vid/prhmr_release_002.ckpt
  data/pretrain/phmr_vid/prhmr_release_002.yaml
  data/pretrain/sam_vit_h_4b8939.pth
  data/pretrain/sam2_ckpts/sam2_hiera_tiny.pt
  data/pretrain/sam2_ckpts/keypoint_rcnn_5ad38f.pkl
  data/pretrain/camcalib_sa_biased_l2.ckpt
  data/pretrain/droidcalib.pth
  data/pretrain/vitpose-h-coco_25.pth
)
# 人体模型：需在 SMPL-X / SMPL 官网注册后下载，无法自动获取
BODY_WEIGHTS=(
  data/body_models/smplx/SMPLX_NEUTRAL.npz
  data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz
  data/body_models/smpl/SMPL_NEUTRAL.pkl
  data/body_models/smplx2smpl.pkl
  data/body_models/smpl_mean_params.npz
  data/body_models/J_regressor_h36m.npy
  data/body_models/smplx2smpl_joints.npy
)

# 权重文件的最小体积下限（字节）。用于识别「下载到的其实是 HTML 错误页」这类坏文件；
# 阈值取真实体积的十分之一左右，宁松勿紧，避免误杀。
min_bytes_for() {  # $1 = 相对 PromptHMR 的路径
  case "$1" in
    data/pretrain/phmr/checkpoint.ckpt)          echo 100000000 ;;
    data/pretrain/phmr_vid/prhmr_release_002.ckpt) echo 10000000 ;;
    data/pretrain/sam_vit_h_4b8939.pth)          echo 100000000 ;;
    data/pretrain/sam2_ckpts/sam2_hiera_tiny.pt) echo 10000000 ;;
    data/pretrain/sam2_ckpts/keypoint_rcnn_5ad38f.pkl) echo 10000000 ;;
    data/pretrain/camcalib_sa_biased_l2.ckpt)    echo 10000000 ;;
    data/pretrain/droidcalib.pth)                echo 1000000 ;;
    data/pretrain/vitpose-h-coco_25.pth)         echo 100000000 ;;
    data/body_models/smplx/SMPLX_NEUTRAL.npz)    echo 10000000 ;;
    data/body_models/smplx/SMPLX_neutral_array_f32_slim.npz) echo 10000000 ;;
    data/body_models/smpl/SMPL_NEUTRAL.pkl)      echo 10000000 ;;
    data/body_models/smplx2smpl.pkl)             echo 10000000 ;;
    *)                                           echo 1 ;;
  esac
}

# 文件是否可用：存在、体积达标、且不是被重定向保存下来的 HTML 页面
weight_ok() {  # $1 = 文件路径, $2 = 相对 PromptHMR 的路径
  local f="$1" rel="$2" min size
  [[ -f "$f" ]] || return 1
  min="$(min_bytes_for "$rel")"
  size="$(stat -Lc%s -- "$f" 2>/dev/null || echo 0)"
  [[ "$size" -ge "$min" ]] || return 1
  if [[ "$min" -gt 1 ]] && head -c 16 -- "$f" 2>/dev/null | grep -qi '^[[:space:]]*<'; then
    return 1
  fi
  return 0
}

# 从缓存硬链接（同一文件系统不占额外空间），失败则软链。
# 缓存目录允许三种布局，便于直接指向手边已有的模型：
#   <cache>/data/pretrain/...                （仓库根或 PromptHMR 子模块根）
#   <cache>/pretrain/...                     （直接指向 data/ 目录）
link_from_cache() {  # $1 = 目标绝对路径, $2 = 相对 PromptHMR 的路径（形如 data/pretrain/x）
  local dst="$1" rel="$2" src="" cand
  [[ -n "$MODEL_CACHE" ]] || return 1
  [[ -e "$dst" ]] && return 0
  for cand in \
      "$MODEL_CACHE/$rel" \
      "$MODEL_CACHE/${rel#data/}" \
      "$MODEL_CACHE/third_party/PromptHMR/$rel"; do
    if [[ -f "$cand" ]]; then src="$cand"; break; fi
  done
  [[ -n "$src" ]] || return 1
  src="$(readlink -f -- "$src")"
  mkdir -p -- "$(dirname -- "$dst")"
  ln -- "$src" "$dst" 2>/dev/null || ln -s -- "$src" "$dst"
  return 0
}

# 官方公开下载（仅缺失时触发；失败只提示，不中断）
download_weight() {  # $1 = 目标绝对路径, $2 = 相对路径
  local dst="$1" rel="$2" py
  py="$(env_python "$PHMR_ENV" 2>/dev/null || echo '')"
  [[ -n "$py" && -x "$py" ]] || return 1
  mkdir -p -- "$(dirname -- "$dst")"
  case "$rel" in
    data/pretrain/sam_vit_h_4b8939.pth)
      wget -q --show-progress --continue \
        -O "$dst" https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth 2>/dev/null || return 1 ;;
    data/pretrain/droidcalib.pth)
      "$py" -m gdown -q -O "$dst" \
        https://drive.google.com/file/d/14hgb59Jk2Pvfiqy4nntE7dUrcKgFmKSj/view >/dev/null 2>&1 || return 1 ;;
    data/pretrain/camcalib_sa_biased_l2.ckpt)
      "$py" -m gdown -q -O "$dst" \
        https://drive.google.com/file/d/1t4tO0OM5s8XDvAzPW-5HaOkQuV3dHBdO/view >/dev/null 2>&1 || return 1 ;;
    data/pretrain/vitpose-h-coco_25.pth)
      "$py" -m gdown -q -O "$dst" \
        https://drive.google.com/file/d/1ZprPoNXe_f9a9flr0RhS3XCJBfqhFSeE/view >/dev/null 2>&1 || return 1 ;;
    *)
      return 1 ;;
  esac
}

missing_pretrain=0
for rel in "${PHMR_WEIGHTS[@]}"; do
  dst="$PROMPTHMR_DIR/$rel"
  if [[ -f "$dst" ]] && weight_ok "$dst" "$rel"; then continue; fi
  if [[ -f "$dst" ]]; then
    warn "$rel 体积异常或不是有效权重"
    [[ "$CHECK_ONLY" -eq 0 ]] && rm -f -- "$dst"   # --check 绝不改动文件系统
  fi
  if link_from_cache "$dst" "$rel" && weight_ok "$dst" "$rel"; then
    ok "$rel（从缓存复用）"
  elif [[ "$DO_MODELS" -eq 1 && "$CHECK_ONLY" -eq 0 ]] && download_weight "$dst" "$rel"; then
    if weight_ok "$dst" "$rel"; then
      ok "$rel（已下载）"
    else
      rm -f -- "$dst"
      missing_pretrain=1
      issue "下载失败：$rel（拿到的是 HTML 错误页，多为 Google Drive 配额限制）"
      note "手动下载后放到 third_party/PromptHMR/$rel，或用 --model-cache 指向已有的 data 目录"
      note "整批重试：cd third_party/PromptHMR && bash scripts/fetch_data.sh（Google Drive 失败时升级 gdown 后重试）"
    fi
  else
    missing_pretrain=1
    issue "缺少模型：$rel"
  fi
done
[[ "$missing_pretrain" -eq 0 ]] && ok "PromptHMR 推理权重齐全"

# 目录型权重（gdown 文件夹）缺失时给出确切命令
missing_dir=0
for rel in data/pretrain/phmr data/pretrain/phmr_vid data/pretrain/sam2_ckpts; do
  if [[ ! -d "$PROMPTHMR_DIR/$rel" ]]; then
    issue "缺少权重目录：$rel"
    missing_dir=1
  fi
done
if [[ "$missing_dir" -eq 1 ]]; then
  note "目录型权重只能整批下载：cd third_party/PromptHMR && bash scripts/fetch_data.sh，或从已部署机器复制 data/"
fi

missing_body=0
for rel in "${BODY_WEIGHTS[@]}"; do
  dst="$PROMPTHMR_DIR/$rel"
  if [[ -f "$dst" ]] && weight_ok "$dst" "$rel"; then continue; fi
  if [[ -f "$dst" ]]; then
    warn "$rel 体积异常或不是有效权重"
    [[ "$CHECK_ONLY" -eq 0 ]] && rm -f -- "$dst"   # --check 绝不改动文件系统
  fi
  if link_from_cache "$dst" "$rel" && weight_ok "$dst" "$rel"; then
    ok "$rel（从缓存复用）"
  else
    missing_body=1
    issue "缺少人体模型：$rel"
  fi
done
if [[ "$missing_body" -eq 1 ]]; then
  note "人体模型需注册下载：cd third_party/PromptHMR && bash scripts/fetch_smplx.sh"
  note "或用 --model-cache 指向已有 data 目录直接复用（不会重复下载）"
  note "也可从已部署的机器整体复制：rsync -a 旧机器:/…/third_party/PromptHMR/data/ third_party/PromptHMR/data/"
else
  ok "人体模型齐全"
fi

# GMR 需要 SMPL-X 模型目录（smplx 包格式：SMPLX_NEUTRAL.npz）
GMR_SMPLX_DIR="$GMR_DIR/assets/body_models/smplx"
if [[ -f "$GMR_SMPLX_DIR/SMPLX_NEUTRAL.npz" ]]; then
  ok "GMR SMPL-X 模型就绪（$(readlink -f -- "$GMR_SMPLX_DIR")）"
else
  resolved=""
  # 优先用本仓库自己的 body models，其次缓存，最后常见安装位置
  for cand in "${SMPLX_MODELS_ROOT:-}" \
              "$PROMPTHMR_DIR/data/body_models/smplx" \
              "${MODEL_CACHE:+$MODEL_CACHE/body_models/smplx}" \
              "${MODEL_CACHE:+$MODEL_CACHE/data/body_models/smplx}" \
              "$HOME/motion_datasets/models_smplx_v1_1/models/smplx" \
              "$HOME/motion_datasets/models/smplx"; do
    [[ -n "$cand" && -f "$cand/SMPLX_NEUTRAL.npz" ]] && { resolved="$cand"; break; }
  done
  if [[ -n "$resolved" && "$CHECK_ONLY" -eq 0 ]]; then
    mkdir -p -- "$GMR_DIR/assets/body_models"
    ln -sfn -- "$resolved" "$GMR_SMPLX_DIR"
    ok "已链接 GMR SMPL-X 模型 → $resolved"
  else
    issue "GMR 缺少 SMPL-X 模型目录：$GMR_SMPLX_DIR/SMPLX_NEUTRAL.npz"
    note "用 SMPLX_MODELS_ROOT=<含 SMPLX_NEUTRAL.npz 的目录> ./install.sh 自动建立软链"
  fi
fi

# ---------------------------------------------------------------- 6. 自检报告
step "7/7 环境自检"

# 项目自身依赖
if run_in_env_at "$GMR_ENV" "$GMR_DIR" -c "import numpy, scipy" >/dev/null 2>&1; then
  ok "核心 Python 包（numpy/scipy）可用"
else
  issue "缺少 numpy/scipy：pip install -r requirements.txt"
fi

# 子模块指针状态：ignore = dirty 已让工作区补丁不污染 git status，
# 这里只核对「是否有子模块偏离锁定 commit / 未初始化」。
drift="$(git -C "$SCRIPT_DIR" submodule status | grep -E '^[+-]' || true)"
if [[ -z "$drift" ]]; then
  ok "子模块指针与锁定 commit 一致"
else
  issue "有子模块偏离锁定 commit 或未初始化（$(printf '%s' "$drift" | wc -l) 个）"
  note "运行 ./install.sh 同步子模块后重试"
fi

echo
if [[ "${#ISSUES[@]}" -eq 0 ]]; then
  printf '%s安装完成，环境自检通过。%s\n' "$GREEN" "$RESET"
  printf '  下一步：\n'
  printf '    %s./video2robot.sh <视频文件.mp4>%s     # 视频 → PartyMimic NPZ\n' "$DIM" "$RESET"
  printf '    %s./install.sh --check%s                # 随时复查环境\n' "$DIM" "$RESET"
  [[ "${#NOTES[@]}" -gt 0 ]] && { echo; printf '提示：\n'; for n in "${NOTES[@]}"; do printf '  - %s\n' "$n"; done; }
  exit 0
fi

printf '%s自检发现 %d 个问题：%s\n' "$RED" "${#ISSUES[@]}" "$RESET"
for i in "${ISSUES[@]}"; do printf '  %s✗%s %s\n' "$RED" "$RESET" "$i"; done
if [[ "${#NOTES[@]}" -gt 0 ]]; then
  echo
  printf '修复提示：\n'
  for n in "${NOTES[@]}"; do printf '  - %s\n' "$n"; done
fi
exit 1
