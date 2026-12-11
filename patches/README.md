# 子模块补丁（官方上游 + Patch）

`third_party/` 下的两个子模块**直接使用官方上游仓库**，不再维护 Fork。本流水线依赖的少量改动
以补丁形式保存在这里，由仓库根目录的 `install.sh` 自动应用（幂等，重复执行不会重复打补丁）。

## 基线

| 子模块 | 上游仓库 | 基线 commit | 补丁 |
|---|---|---|---|
| `third_party/GMR` | https://github.com/YanjieZe/GMR.git | `62ecdff8fc2af1620275d593865204251f8bd852` | `0001-GMR-video2robot-customizations.patch` |
| `third_party/PromptHMR` | https://github.com/yufu-wang/PromptHMR.git | `b1147baa8ef3e059783fd4d1592a6a45e8950059` | `0001-PromptHMR-video2robot-customizations.patch` |

基线 commit 同时写在父仓库的子模块指针里，`git submodule status` 可核对；
`install.sh --check` 会校验「子模块 HEAD == 锁定 commit」且「补丁已应用」。

## 补丁内容

GMR（2 个文件）

- `general_motion_retargeting/ik_configs/smplx_to_g1.json`：调整 pelvis / torso 的 IK 权重，
  减少重定向时的抖动。
- `general_motion_retargeting/utils/smpl.py`：`betas` 按帧数广播、读取 SMPL-X 的
  `expression`、显式 `num_betas=10`。

PromptHMR（9 个文件）

- `pipeline/droidcalib/setup.py`：改为编译 `droid_backends_intr`，并补 sm_100 / sm_120 架构
  （Blackwell 及更新的卡）。
- `pipeline/droidcalib/src/*.cu`：`Tensor.type()` → `scalar_type()`，适配新版 PyTorch。
- `scripts/install_blackwell.sh`、`scripts/run_pipeline.py`、`scripts/visualize_results.py`：
  本流水线调用的安装与推理脚本。
- `.gitmodules`：补齐 chumpy / pytorch3d 子模块声明。
- `scripts/fetch_data.sh`、`scripts/fetch_smplx.sh`：仅补可执行位。

## 不纳入版本控制

- 模型权重：`third_party/PromptHMR/data/`（约 11 GB）、`third_party/PromptHMR/scripts/data/`
  以及 GMR 的 `assets/body_models/smplx` 软链目标，均由 `install.sh` 复用或下载。
- 编译产物（`build/`、`*.so`）、`pipeline/droidcalib/thirdparty/`、运行期项目目录。

## 维护

补丁本质是 `git diff <基线>`，更新方式：

```bash
cd third_party/GMR          # 或 third_party/PromptHMR
# 修改文件后重新生成（注意排除模型/编译产物）
git diff --binary <基线 commit> > ../../patches/0001-GMR-video2robot-customizations.patch
```

升级上游基线时：先在子模块内 `git checkout --detach <新 commit>`，再 `git apply` 现有补丁；
冲突处人工 rebase，重新生成补丁并更新 `patches/series`、父仓库子模块指针与本表。
