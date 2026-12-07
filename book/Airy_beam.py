import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# ======================== 1. 统一物理与动画参数 ========================
# 算例一：6 支笔直激光笔 (k = 0, 1, 2, 3, 4, 5)
# 想看密集光线，可改为 ks = np.linspace(0, 5, 31) 并把 steps_per_ray 调小为 5
ks = np.arange(0, 6, dtype=float)

z_max = 11.0
z_obs = 4.0
# 挡板区间 [1.6, 5.0]：
#   对算例一：同样精准挡住 k=1,2,3 (高度 3,4,3)，放过 k=0,4,5 (高度 0,0,-5)
#   对算例二：正好把 z=4 处的艾里波束主瓣（峰值在 x≈3.0，第一零点在 x≈1.66）完整挖空
x_obs_low, x_obs_high = 1.6, 5.0

x_view_min, x_view_max = -27.0, 30.0

# 预先判断算例一中哪些激光笔会撞墙
x_at_obs = ks * z_obs - ks**2
blocked = (x_at_obs >= x_obs_low) & (x_at_obs <= x_obs_high)

# 动画帧数设置
steps_per_ray = 16
end_hold = 35
n_rays = len(ks)
total_frames = n_rays * steps_per_ray + end_hold

# 算例二发射孔径从上到下打开的阶段边界，与每支激光笔的源位置 -k^2 严格对齐
ap_top = 2.0
cut_edges = np.concatenate(([ap_top], -ks**2 - 1.2))

# ======================== 2. 算例二：波动角谱法预备 ========================
# 取足够宽的空间网格 [-100, 80] 彻底避免 FFT 周期边界回卷
N_s = 1024
s = np.linspace(-100.0, 80.0, N_s)
ds = s[1] - s[0]
k_grid = 2 * np.pi * np.fft.fftfreq(N_s, d=ds)

# 用“高斯振幅 + 立方相位”生成有限能量 Airy 波束初始场 psi0(s) = Ai(s) * exp(a*s)
a_trunc = 0.025
spec0 = np.exp(-a_trunc * k_grid**2 + 1j * (k_grid**3 / 3.0 - a_trunc**2 * k_grid))
psi0 = np.fft.ifft(spec0 * np.exp(1j * k_grid * s[0]))

# 纵向网格与预计算传播算子（利用两段式精确角谱传播，无需逐点循环，极快）
n_xi = 140
xis = np.linspace(0.0, z_max, n_xi)
idx_obs = int(np.searchsorted(xis, z_obs))

H_free = np.exp(-0.5j * (k_grid[None, :] ** 2) * xis[:, None])
H_to_obs = np.exp(-0.5j * (k_grid**2) * z_obs)
H_post = np.exp(-0.5j * (k_grid[None, :] ** 2) * (xis[idx_obs:, None] - z_obs))

# 挡板透过率掩膜（边缘做极窄平滑，避免 FFT 高频振铃）
obs_mask_1d = 1.0 - 0.5 * (
    np.tanh((s - x_obs_low) / 0.15) - np.tanh((s - x_obs_high) / 0.15)
)

# 裁剪到与算例一完全一致的可视区域
view_mask = (s >= x_view_min) & (s <= x_view_max)
s_view = s[view_mask]

def compute_wave_fields(s_cut):
    """只打开发射孔径 [s_cut, +∞)（从上到下逐渐展开），返回自由传播与含挡板的场振幅。"""
    ap_window = 0.5 * (1.0 + np.tanh((s - s_cut) / 0.6))
    spec_init = np.fft.fft(psi0 * ap_window)

    # 下左：自由传播
    field_free = np.abs(np.fft.ifft(spec_init[None, :] * H_free, axis=1))

    # 下右：z < z_obs 同自由传播，在 z = z_obs 处挖掉被挡住的场后再继续传播
    psi_at_obs = np.fft.ifft(spec_init * H_to_obs)
    spec_after = np.fft.fft(psi_at_obs * obs_mask_1d)
    field_post = np.abs(np.fft.ifft(spec_after[None, :] * H_post, axis=1))

    field_obs = field_free.copy()
    field_obs[idx_obs:] = field_post
    return field_free[:, view_mask].T, field_obs[:, view_mask].T

# 先算一次全孔径最大振幅以锁定色标（防止动画过程中画面亮度忽明忽暗）
I_full_ref, _ = compute_wave_fields(cut_edges[-1])
vmax_wave = 0.85 * np.max(I_full_ref)

# ======================== 3. 2×2 画布初始化 ========================
plt.style.use("dark_background")
fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.6), sharex=True, sharey=True)
(ax1L, ax1R), (ax2L, ax2R) = axes
fig.subplots_adjust(top=0.90, bottom=0.07, left=0.07, right=0.97, hspace=0.18, wspace=0.08)

z_parab = np.linspace(0.0, z_max, 300)
panel_titles = [
    (ax1L, "Example 1 (Rays): Free Propagation"),
    (ax1R, f"Example 1 (Rays): Obstacle at z={z_obs:g} (Self-Healing)"),
    (ax2L, "Example 2 (Wave): Top-to-Bottom Aperture Build-up"),
    (ax2R, f"Example 2 (Wave): Obstacle at z={z_obs:g} (Self-Healing)"),
]

for ax, title in panel_titles:
    ax.axvline(0.0, color="white", lw=1.2, alpha=0.35)
    ax.plot(z_parab, z_parab**2 / 4.0, "--", color="#5ac8fa", lw=1.2, alpha=0.75,
            label=r"Caustic $x = z^2/4$")
    ax.set_xlim(-0.8, z_max)
    ax.set_ylim(x_view_min, x_view_max)
    ax.set_title(title, fontsize=10.5)
    ax.grid(True, alpha=0.16)

ax1L.set_ylabel("Transverse position x (Rays)")
ax2L.set_ylabel("Transverse position s (Wave)")
ax2L.set_xlabel(r"Propagation distance $z$ ($\xi$)")
ax2R.set_xlabel(r"Propagation distance $z$ ($\xi$)")
ax1L.legend(loc="lower right", fontsize=8.5)
ax2L.legend(loc="lower right", fontsize=8.5)

# 在第一行画未点亮的灰色激光笔源点
for ax in (ax1L, ax1R):
    ax.scatter(np.zeros_like(ks), -ks**2, color="#636366", s=24, zorder=4)

# 在右侧两幅图画完全相同位置的白色挡板
for ax in (ax1R, ax2R):
    ax.plot([z_obs, z_obs], [x_obs_low, x_obs_high], color="white", lw=5.5,
            solid_capstyle="butt", zorder=7)
    ax.text(z_obs + 0.25, x_obs_high + 1.0, "Obstacle", color="white", fontsize=8.5, zorder=7)

# --- 算例一动态图元 ---
lines_L = [ax1L.plot([], [], lw=1.8)[0] for _ in ks]
lines_R = [ax1R.plot([], [], lw=1.8)[0] for _ in ks]
tan_L, = ax1L.plot([], [], "o", color="#ffd60a", ms=6.0, zorder=5)
tan_R, = ax1R.plot([], [], "o", color="#ffd60a", ms=6.0, zorder=5)
src_L, = ax1L.plot([], [], "o", color="#ff3b30", ms=7.5, zorder=6)
src_R, = ax1R.plot([], [], "o", color="#ff3b30", ms=7.5, zorder=6)
hit_R, = ax1R.plot([], [], "x", color="#ff453a", ms=8.5, mew=2.0, zorder=8)

# --- 算例二动态图元 ---
empty_img = np.zeros((len(s_view), n_xi))
extent = [0.0, z_max, s_view[0], s_view[-1]]
im_L = ax2L.imshow(empty_img, extent=extent, origin="lower", aspect="auto",
                   cmap="inferno", vmin=0.0, vmax=vmax_wave, zorder=1)
im_R = ax2R.imshow(empty_img, extent=extent, origin="lower", aspect="auto",
                   cmap="inferno", vmin=0.0, vmax=vmax_wave, zorder=1)

# 标示算例二在 z=0 处“从上到下逐渐打开的发射孔径”
open_bar_L, = ax2L.plot([], [], color="#30d158", lw=4.5, solid_capstyle="butt", zorder=6)
open_bar_R, = ax2R.plot([], [], color="#30d158", lw=4.5, solid_capstyle="butt", zorder=6)
cut_dot_L, = ax2L.plot([], [], "o", color="#ff3b30", ms=7.0, zorder=7)
cut_dot_R, = ax2R.plot([], [], "o", color="#ff3b30", ms=7.0, zorder=7)

status_text = fig.suptitle("", fontsize=11.5, color="#ffd60a")

# 缓存上一次波动计算，避免末尾停顿帧重复做 FFT
cache = {"s_cut": None}

# ======================== 4. 同步逐帧更新 ========================
def update(frame):
    if frame < n_rays * steps_per_ray:
        cur_idx = frame // steps_per_ray
        prog = (frame % steps_per_ray + 1) / steps_per_ray
        all_done = False
    else:
        cur_idx = n_rays - 1
        prog = 1.0
        all_done = True

    # ---------- 更新第一行：算例一（激光笔） ----------
    tx_L, ty_L, tx_R, ty_R, hx_R, hy_R = [], [], [], [], [], []
    for i, k in enumerate(ks):
        if i > cur_idx:
            lines_L[i].set_data([], [])
            lines_R[i].set_data([], [])
            continue

        z_target = z_max if (i < cur_idx or all_done) else prog * z_max
        is_current = (i == cur_idx) and (not all_done)

        # 上左：自由传播
        lines_L[i].set_data([0.0, z_target], [-k**2, k * z_target - k**2])
        lines_L[i].set_color("#ff3b30" if is_current else "#ff9f0a")
        lines_L[i].set_linewidth(2.6 if is_current else 1.5)
        lines_L[i].set_alpha(1.0 if is_current else 0.72)
        if z_target >= 2.0 * k:
            tx_L.append(2.0 * k)
            ty_L.append(k**2)

        # 上右：含挡板
        z_end_R = min(z_target, z_obs) if blocked[i] else z_target
        lines_R[i].set_data([0.0, z_end_R], [-k**2, k * z_end_R - k**2])
        if is_current:
            lines_R[i].set_color("#ff3b30")
            lines_R[i].set_linewidth(2.6)
            lines_R[i].set_alpha(1.0)
        elif blocked[i]:
            lines_R[i].set_color("#ff453a")
            lines_R[i].set_linewidth(1.2)
            lines_R[i].set_alpha(0.35)
        else:
            lines_R[i].set_color("#ff9f0a")
            lines_R[i].set_linewidth(1.6)
            lines_R[i].set_alpha(0.85)

        if blocked[i] and z_target >= z_obs:
            hx_R.append(z_obs)
            hy_R.append(k * z_obs - k**2)
        if z_end_R >= 2.0 * k and not (blocked[i] and 2.0 * k >= z_obs):
            tx_R.append(2.0 * k)
            ty_R.append(k**2)

    tan_L.set_data(tx_L, ty_L)
    tan_R.set_data(tx_R, ty_R)
    hit_R.set_data(hx_R, hy_R)

    # ---------- 更新第二行：算例二（孔径从上到下展开） ----------
    s_cut = cut_edges[-1] if all_done else (
        cut_edges[cur_idx] + prog * (cut_edges[cur_idx + 1] - cut_edges[cur_idx])
    )

    if cache["s_cut"] != s_cut:
        I_free, I_obs = compute_wave_fields(s_cut)
        im_L.set_data(I_free)
        im_R.set_data(I_obs)
        cache["s_cut"] = s_cut

    open_bar_L.set_data([0.0, 0.0], [s_cut, ap_top])
    open_bar_R.set_data([0.0, 0.0], [s_cut, ap_top])

    if not all_done:
        k_now = ks[cur_idx]
        src_L.set_data([0.0], [-k_now**2])
        src_R.set_data([0.0], [-k_now**2])
        cut_dot_L.set_data([0.0], [s_cut])
        cut_dot_R.set_data([0.0], [s_cut])
        tag = "BLOCKED" if blocked[cur_idx] else "PASSES under/by obstacle"
        status_text.set_text(
            f"Laser #{cur_idx} (k={k_now:g}, source x={-k_now**2:g}) [{tag}]   |   "
            f"Wave aperture open: s in [{s_cut:.1f}, {ap_top:.1f}]"
        )
    else:
        src_L.set_data([], [])
        src_R.set_data([], [])
        cut_dot_L.set_data([], [])
        cut_dot_R.set_data([], [])
        status_text.set_text(
            "Complete! Lower sidelobes (k=4, 5) pass beneath the obstacle and self-heal the main lobe at z >= 8."
        )

    return (
        lines_L + lines_R
        + [tan_L, tan_R, src_L, src_R, hit_R, im_L, im_R,
           open_bar_L, open_bar_R, cut_dot_L, cut_dot_R, status_text]
    )

ani = FuncAnimation(fig, update, frames=total_frames, interval=45, repeat=True, blit=False)

# 如需保存 GIF 动图，取消下一行注释（需安装 pillow）：
ani.save("airy_rays_and_wave.gif", writer="pillow", fps=22)

plt.show()