from __future__ import annotations

import copy
import glob
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGETS = (r".*(transformer_blocks\.\d+\.(attn\.(to_q|to_k|to_v|to_out\.0|add_q_proj|add_k_proj|add_v_proj|to_add_out)"
                r"|ff\.linear_in|ff\.linear_out|ff_context\.linear_in|ff_context\.linear_out)"
                r"|single_transformer_blocks\.\d+\.attn\.(to_qkv_mlp_proj|to_out))")
REF_T = 10  # Flux2 pipelines put the first reference image at t-coordinate 10


def resolve(repo_or_path: str) -> str:
    """Accept a local Diffusers directory or a Hugging Face model identifier."""
    return os.path.expanduser(repo_or_path)


class GBufferEncoder(nn.Module):
    def __init__(self, feat: int = 16, out_ch: int = 128, width: int = 64):
        super().__init__()
        self.path_mlp = nn.Sequential(nn.Linear(5, 64), nn.SiLU(), nn.Linear(64, feat))
        c = [3 + feat + 2, width, 2 * width, 4 * width, 4 * width]
        layers = []
        for i in range(4):  # four stride-2 convs: x16 = VAE x8 * patchify x2
            layers += [nn.Conv2d(c[i], c[i + 1], 4, stride=2, padding=1), nn.SiLU()]
        layers += [nn.Conv2d(c[-1], c[-1], 3, padding=1), nn.SiLU()]
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(c[-1], out_ch, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def path_features(self, rgb: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        """rgb (B,3,H,W) in [-1,1], ids (B,H,W) long (-1 = none) -> (B,feat,H,W)."""
        B, _, H, W = rgb.shape
        out = []
        for b in range(B):
            idb = ids[b].reshape(-1)
            valid = idb >= 0
            n = int(idb.max().item()) + 1 if valid.any() else 0
            if n == 0:
                out.append(rgb.new_zeros(self.path_mlp[-1].out_features, H, W))
                continue
            idv = idb[valid]
            col = rgb[b].reshape(3, -1)[:, valid].t().float()
            cnt = torch.zeros(n, device=rgb.device).index_add_(0, idv, torch.ones_like(idv, dtype=torch.float))
            mean = torch.zeros(n, 3, device=rgb.device).index_add_(0, idv, col) / cnt.clamp(min=1)[:, None]
            area = torch.log(cnt / (H * W) + 1e-6)[:, None] / 10
            order = ((torch.arange(n, device=rgb.device) + 1) / n)[:, None]
            emb = self.path_mlp(torch.cat([mean, area, order], 1).to(self.path_mlp[0].weight.dtype))
            pix = emb.new_zeros(H * W, emb.shape[1])
            pix[valid] = emb[idv]
            out.append(pix.t().reshape(-1, H, W))
        return torch.stack(out).to(rgb.dtype)

    def forward(self, rgb, ids, order, edge):
        x = torch.cat([rgb, self.path_features(rgb, ids), order[:, None].to(rgb.dtype), edge[:, None].to(rgb.dtype)], 1)
        return self.out(self.body(x))


class SVG2Real(nn.Module):
    """Holds the trainable parts (transformer with LoRA, G-buffer encoder, level embedding) as submodules;
    the frozen VAE / text encoder / scheduler live in self.pipe and are not registered (no DDP sync)."""

    def __init__(self, base: str = "black-forest-labs/FLUX.2-klein-4B", transformer: str | None = None,
                 variant: str = "A", lora_rank: int = 64, init_a2r: float = 0.0, device="cuda",
                 dtype=torch.bfloat16, grad_ckpt: bool = True):
        super().__init__()
        from diffusers import Flux2KleinPipeline, Flux2Transformer2DModel

        kw = {}
        if transformer:
            kw["transformer"] = Flux2Transformer2DModel.from_pretrained(resolve(transformer), subfolder="transformer",
                                                                        torch_dtype=dtype)
        pipe = Flux2KleinPipeline.from_pretrained(resolve(base), torch_dtype=dtype, **kw)
        if transformer:  # e.g. the undistilled klein-base transformer: CFG at inference
            pipe.register_to_config(is_distilled="base" not in transformer)
        pipe.to(device)
        if init_a2r:
            raise ValueError("This release expects the standalone path-conditioned checkpoint.")
        for m in (pipe.vae, pipe.text_encoder, pipe.transformer):
            m.requires_grad_(False)
            m.eval()
        object.__setattr__(self, "pipe", pipe)
        self.cfg = dict(base=base, transformer=transformer, variant=variant, lora_rank=lora_rank, init_a2r=init_a2r)
        self.variant = variant
        self.transformer = pipe.transformer
        if lora_rank:
            from peft import LoraConfig

            self.transformer.add_adapter(LoraConfig(r=lora_rank, lora_alpha=lora_rank, init_lora_weights="gaussian",
                                                    target_modules=LORA_TARGETS))
        dim = self.transformer.config.num_attention_heads * self.transformer.config.attention_head_dim
        self.level_emb = nn.Embedding(4, dim).to(device)
        nn.init.zeros_(self.level_emb.weight)
        self.gbuf_enc = GBufferEncoder().to(device) if variant == "B" else None
        for p in self.trainable_parameters():
            p.data = p.data.float()
        self._level_add = None
        self.transformer.time_guidance_embed.register_forward_hook(self._add_level)
        if grad_ckpt:
            self.transformer.enable_gradient_checkpointing()
        self.device_ = torch.device(device)

    # ---------------------------------------------------------------- helpers
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def _add_level(self, module, inp, out):
        if self._level_add is None:
            return out
        return out + self._level_add.to(out.dtype)

    @torch.no_grad()
    def encode_text(self, prompts: list[str], max_len: int = 256):
        return self.pipe.encode_prompt(prompt=prompts, device=self.device_, max_sequence_length=max_len)

    @torch.no_grad()
    def encode_image(self, x: torch.Tensor) -> torch.Tensor:
        """x (B,3,H,W) in [-1,1] -> normalised patchified latents (B,128,H/16,W/16)."""
        return self.pipe._encode_vae_image(image=x.to(self.pipe.vae.dtype), generator=None)

    def ids(self, lat: torch.Tensor):
        B = lat.shape[0]
        lid = self.pipe._prepare_latent_ids(lat).to(lat.device)
        rid = lid.clone()
        rid[..., 0] = REF_T
        return lid, rid

    def condition_tokens(self, cond_img, gbuf):
        c = self.encode_image(cond_img)
        if self.gbuf_enc is not None:
            g = self.gbuf_enc(cond_img.float(), gbuf["ids"].long(), gbuf["order"].float(), gbuf["edge"].float())
            c = c.float() + g.float()
        return c

    def predict(self, xt_packed, cond_packed, sigma, level, emb, txt_ids, lid, rid):
        self._level_add = self.level_emb(level)
        try:
            out = self.transformer(
                hidden_states=torch.cat([xt_packed, cond_packed], 1).to(self.transformer.dtype),
                timestep=sigma.to(self.transformer.dtype), guidance=None, encoder_hidden_states=emb,
                txt_ids=txt_ids, img_ids=torch.cat([lid, rid], 1), return_dict=False)[0]
        finally:
            self._level_add = None
        return out[:, : xt_packed.shape[1]]

    @staticmethod
    def sample_sigmas(n: int, seq_len: int, device, num_steps: int = 50):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu

        mu = compute_empirical_mu(seq_len, num_steps)
        u = torch.sigmoid(torch.randn(n, device=device))
        return torch.exp(torch.tensor(mu)) / (torch.exp(torch.tensor(mu)) + (1 / u - 1))

    # ---------------------------------------------------------------- training
    def forward(self, photo, cond, level, prompts, gbuf=None):
        """Rectified-flow loss for one batch. photo/cond (B,3,H,W) in [-1,1], level (B,) long."""
        pack = self.pipe._pack_latents
        x0 = self.encode_image(photo).float()
        c = self.condition_tokens(cond, gbuf)
        emb, tids = self.encode_text(prompts)
        lid, rid = self.ids(x0)
        x0p, cp = pack(x0), pack(c)
        s = self.sample_sigmas(x0.shape[0], x0p.shape[1], x0.device)[:, None, None]
        eps = torch.randn_like(x0p)
        xt = (1 - s) * x0p + s * eps
        pred = self.predict(xt, cp, s.flatten(), level, emb, tids, lid, rid)
        return F.mse_loss(pred.float(), (eps - x0p).float())

    # ---------------------------------------------------------------- inference
    @torch.no_grad()
    def sample(self, cond, level, prompts, gbuf=None, steps: int | None = None, cfg: float | None = None,
               seed: int = 0, out_type: str = "pil"):
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu, retrieve_timesteps

        distilled = bool(self.pipe.config.is_distilled)
        steps = steps or (4 if distilled else 28)
        cfg = 1.0 if distilled else (4.0 if cfg is None else cfg)
        pack = self.pipe._pack_latents
        c = self.condition_tokens(cond, gbuf)
        B, C, h, w = c.shape
        cp = pack(c).to(self.transformer.dtype)
        emb, tids = self.encode_text(prompts)
        if cfg > 1:
            nemb, ntids = self.encode_text([""] * B)
        g = torch.Generator(device=self.device_).manual_seed(seed)
        x = torch.randn((B, C, h, w), generator=g, device=self.device_, dtype=torch.float32)
        lid, rid = self.ids(x)
        x = pack(x)
        sched = copy.deepcopy(self.pipe.scheduler)
        mu = compute_empirical_mu(h * w, steps)
        ts, _ = retrieve_timesteps(sched, steps, self.device_, sigmas=np.linspace(1.0, 1 / steps, steps), mu=mu)
        sched.set_begin_index(0)
        lv = level.to(self.device_)
        for t in ts:
            sig = (t / 1000).expand(B)
            v = self.predict(x, cp, sig, lv, emb, tids, lid, rid).float()
            if cfg > 1:
                vu = self.predict(x, cp, sig, lv, nemb, ntids, lid, rid).float()
                v = vu + cfg * (v - vu)
            x = sched.step(v, t, x, return_dict=False)[0]
        return self.decode(x, lid, h, w, out_type)

    @torch.no_grad()
    def decode(self, x, lid, h, w, out_type="pil"):
        p, vae = self.pipe, self.pipe.vae
        lat = p._unpack_latents_with_ids(x.to(vae.dtype), lid, h, w)
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(lat.device, lat.dtype)
        std = torch.sqrt(vae.bn.running_var.view(1, -1, 1, 1) + vae.config.batch_norm_eps).to(lat.device, lat.dtype)
        lat = p._unpatchify_latents(lat * std + mean)
        img = vae.decode(lat, return_dict=False)[0]
        return p.image_processor.postprocess(img, output_type=out_type)

    # ---------------------------------------------------------------- checkpoints
    def state(self) -> dict:
        from peft.utils import get_peft_model_state_dict

        st = {"config": self.cfg, "level_emb": self.level_emb.state_dict()}
        if self.cfg["lora_rank"]:
            st["lora"] = {k: v.detach().cpu() for k, v in get_peft_model_state_dict(self.transformer).items()}
        if self.gbuf_enc is not None:
            st["gbuf_enc"] = self.gbuf_enc.state_dict()
        return st

    def load(self, st: dict):
        from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

        expected = set(get_peft_model_state_dict(self.transformer)) if self.cfg["lora_rank"] else set()
        supplied = set(st.get("lora", {}))
        if expected != supplied:
            raise ValueError(f"LoRA checkpoint mismatch: missing={sorted(expected - supplied)[:5]}, "
                             f"unexpected={sorted(supplied - expected)[:5]}")
        self.level_emb.load_state_dict(st["level_emb"])
        if "lora" in st:
            res = set_peft_model_state_dict(self.transformer, st["lora"])
            if getattr(res, "unexpected_keys", None):
                raise RuntimeError(f"unexpected LoRA keys: {res.unexpected_keys[:5]}")
        if self.gbuf_enc is not None:
            self.gbuf_enc.load_state_dict(st["gbuf_enc"])

    @classmethod
    def from_checkpoint(cls, path: str, device="cuda", **over):
        st = torch.load(path, map_location="cpu", weights_only=True)
        st.pop("opt", None)  # Full training checkpoints include AdamW state.
        cfg = {**st["config"], **over}
        m = cls(device=device, grad_ckpt=False, **cfg)
        m.load(st)
        m.eval()
        return m
