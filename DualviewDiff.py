import torch
from torch import nn
import numpy as np

class DualviewDiffusion(nn.Module):
    def __init__(self, noise_scale, noise_min, noise_max, steps, beta_fixed=True, use_adaptive_noise=False):
        super(DualviewDiffusion, self).__init__()

        self.noise_scale = noise_scale
        self.noise_min = noise_min
        self.noise_max = noise_max
        self.steps = steps
        self.use_adaptive_noise = use_adaptive_noise

        # 注册一个 buffer 存储每个物品的噪声缩放因子
        self.register_buffer('item_noise_scale', None)

        if noise_scale != 0:
            self.betas = torch.tensor(self.get_betas(), dtype=torch.float64).cuda()
            if beta_fixed:
                self.betas[0] = 0.0001
            self.calculate_for_diffusion()

    def set_adaptive_scale(self, item_degrees):
        """
        item_degrees: Tensor [item_num] 各物品的交互次数
        根据流行度设置缩放因子：冷门物品噪声更大，热门物品噪声更小
        """
        if not self.use_adaptive_noise:
            self.item_noise_scale = torch.ones_like(item_degrees, dtype=torch.float32)
            return
        deg = item_degrees.float()
        min_d, max_d = deg.min(), deg.max()
        if max_d == min_d:
            scale = torch.ones_like(deg)
        else:
            # 归一化到 [0,1]，映射到 [1.5, 0.5]（度越低 → 噪声越大）
            norm = (deg - min_d) / (max_d - min_d)
            scale = 1.5 - 1.0 * norm
        self.item_noise_scale = scale.cuda()

    def get_betas(self):
        start = self.noise_scale * self.noise_min
        end = self.noise_scale * self.noise_max
        variance = np.linspace(start, end, self.steps, dtype=np.float64)
        alpha_bar = 1 - variance
        betas = []
        betas.append(1 - alpha_bar[0])
        for i in range(1, self.steps):
            betas.append(min(1 - alpha_bar[i] / alpha_bar[i - 1], 0.999))
        return np.array(betas)

    def calculate_for_diffusion(self):
        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, axis=0).cuda()
        self.alphas_cumprod_prev = torch.cat([torch.tensor([1.0]).cuda(), self.alphas_cumprod[:-1]]).cuda()
        self.alphas_cumprod_next = torch.cat([self.alphas_cumprod[1:], torch.tensor([0.0]).cuda()]).cuda()

        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.log_one_minus_alphas_cumprod = torch.log(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        self.posterior_variance = (
                self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(
            torch.cat([self.posterior_variance[1].unsqueeze(0), self.posterior_variance[1:]]))
        self.posterior_mean_coef1 = (self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod))
        self.posterior_mean_coef2 = (
                    (1.0 - self.alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - self.alphas_cumprod))

    def p_sample(self, model, x_start, steps, item_indices=None):
        """去噪生成，支持自适应噪声缩放"""
        if steps == 0:
            x_t = x_start
        else:
            t = torch.tensor([steps - 1] * x_start.shape[0]).cuda()
            x_t = self.q_sample(x_start, t, item_indices=item_indices)

        indices = list(range(self.steps))[::-1]
        for i in indices:
            t = torch.tensor([i] * x_t.shape[0]).cuda()
            model_mean, model_log_variance = self.p_mean_variance(model, x_t, t)
            x_t = model_mean
        return x_t

    def q_sample(self, x_start, t, noise=None, item_indices=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        # 自适应噪声缩放
        if self.use_adaptive_noise and self.item_noise_scale is not None and item_indices is not None:
            scale = self.item_noise_scale[item_indices].view(-1, 1)  # [B, 1]
            noise = noise * scale
        return self._extract_into_tensor(self.sqrt_alphas_cumprod, t,
                                         x_start.shape) * x_start + self._extract_into_tensor(
            self.sqrt_one_minus_alphas_cumprod, t, x_start.shape) * noise

    def _extract_into_tensor(self, arr, timesteps, broadcast_shape):
        arr = arr.cuda()
        res = arr[timesteps].float()
        while len(res.shape) < len(broadcast_shape):
            res = res[..., None]
        return res.expand(broadcast_shape)

    def p_mean_variance(self, model, x, t):
        model_output = model(x, t, False)

        model_variance = self.posterior_variance
        model_log_variance = self.posterior_log_variance_clipped

        model_variance = self._extract_into_tensor(model_variance, t, x.shape)
        model_log_variance = self._extract_into_tensor(model_log_variance, t, x.shape)

        model_mean = (self._extract_into_tensor(self.posterior_mean_coef1, t,
                                                x.shape) * model_output + self._extract_into_tensor(
            self.posterior_mean_coef2, t, x.shape) * x)

        return model_mean, model_log_variance

    def training_losses(self, model, x_start, ui_matrix, userEmbeds, itmEmbeds, batch_index, vae=None, item_indices=None):
        batch_size = x_start.size(0)
        ts = torch.randint(0, self.steps, (batch_size,)).long().cuda()
        if self.noise_scale != 0:
            if vae is None:
                noise = torch.randn_like(x_start)
            else:
                noise = vae.decode(x_start)
            x_t = self.q_sample(x_start, ts, noise, item_indices=item_indices)
        else:
            x_t = x_start

        model_output = model(x_t, ts)
        mse = self.mean_flat((x_start - model_output) ** 2)

        weight = self.SNR(ts - 1) - self.SNR(ts)
        weight = torch.where((ts == 0), 1.0, weight)

        diff_loss = weight * mse

        item_user_matrix = torch.spmm(ui_matrix, model_output[:, :args.item].t()).t()
        itmEmbeds_kg = torch.mm(item_user_matrix, userEmbeds)
        ukgc_loss = self.mean_flat((itmEmbeds_kg - itmEmbeds[batch_index]) ** 2)

        return diff_loss, ukgc_loss

    def mean_flat(self, tensor):
        return tensor.mean(dim=list(range(1, len(tensor.shape))))

    def SNR(self, t):
        self.alphas_cumprod = self.alphas_cumprod.cuda()
        return self.alphas_cumprod[t] / (1 - self.alphas_cumprod[t])