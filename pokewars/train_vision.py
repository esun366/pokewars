import argparse
import copy
import os
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pokewars_sol.eval_harness import (
    CACHE,
    eval_end_to_end,
    eval_vision_logits,
    log_experiment,
)
from pokewars_sol.fast_aug import gpu_augment_batch, make_tta_views, normalize_uint8

os.makedirs("pokewars_sol/artifacts", exist_ok=True)


def conv_bn(ic, oc, k=3, s=1, p=1):
    return nn.Sequential(
        nn.Conv2d(ic, oc, k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(oc),
        nn.SiLU(inplace=True),
    )


class SEBlock(nn.Module):
    def __init__(self, c, r=8):
        super().__init__()
        m = max(c // r, 16)
        self.fc1 = nn.Linear(c, m)
        self.fc2 = nn.Linear(m, c)

    def forward(self, x):
        w = x.mean(dim=(2, 3))
        w = torch.sigmoid(self.fc2(F.silu(self.fc1(w)))).unsqueeze(-1).unsqueeze(-1)
        return x * w


class ResBlockSimple(nn.Module):
    def __init__(self, c, use_se=False):
        super().__init__()
        self.net = nn.Sequential(
            conv_bn(c, c),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
            nn.BatchNorm2d(c),
        )
        self.se = SEBlock(c) if use_se else nn.Identity()

    def forward(self, x):
        return F.silu(x + self.se(self.net(x)), inplace=True)


class FastResNet9(nn.Module):
    def __init__(self, widths=(32, 64, 160, 320), n_classes=1025, dropout=0.15, use_se=False):
        super().__init__()
        c1, c2, c3, c4 = widths
        self.net = nn.Sequential(
            conv_bn(1, c1, s=1),
            conv_bn(c1, c2, s=2),
            ResBlockSimple(c2, use_se=use_se),
            conv_bn(c2, c3, s=2),
            ResBlockSimple(c3, use_se=use_se),
            conv_bn(c3, c4, s=2),
            ResBlockSimple(c4, use_se=use_se),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c4, n_classes),
        )

    def forward(self, x):
        return self.net(x)


class ConvNeXtBlock32(nn.Module):
    def __init__(self, c, k=5, expand=3, use_se=False):
        super().__init__()
        self.dw = nn.Conv2d(c, c, kernel_size=k, padding=k // 2, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)
        self.pw1 = nn.Conv2d(c, c * expand, kernel_size=1, bias=False)
        self.pw2 = nn.Conv2d(c * expand, c, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(c)
        self.se = SEBlock(c) if use_se else nn.Identity()

    def forward(self, x):
        h = self.bn(self.dw(x))
        h = F.gelu(self.pw1(h))
        h = self.se(self.bn2(self.pw2(h)))
        return x + h


class FastConvNeXt32(nn.Module):
    def __init__(self, widths=(48, 96, 192, 384), blocks=(1, 2, 2, 2), n_classes=1025, dropout=0.15, use_se=False):
        super().__init__()
        c1, c2, c3, c4 = widths
        b1, b2, b3, b4 = blocks
        layers = [conv_bn(1, c1, k=3, s=1, p=1)]
        for _ in range(b1):
            layers.append(ConvNeXtBlock32(c1, k=5, expand=2, use_se=use_se))
        layers.append(conv_bn(c1, c2, k=3, s=2, p=1))
        for _ in range(b2):
            layers.append(ConvNeXtBlock32(c2, k=5, expand=3, use_se=use_se))
        layers.append(conv_bn(c2, c3, k=3, s=2, p=1))
        for _ in range(b3):
            layers.append(ConvNeXtBlock32(c3, k=5, expand=3, use_se=use_se))
        layers.append(conv_bn(c3, c4, k=3, s=2, p=1))
        for _ in range(b4):
            layers.append(ConvNeXtBlock32(c4, k=5, expand=3, use_se=use_se))
        layers.extend([
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c4, n_classes),
        ])
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class UpscaledTimmModel(nn.Module):
    def __init__(self, model_name="resnet34d", img_size=64, n_classes=1025, dropout=0.2, pretrained=True):
        super().__init__()
        import timm
        self.img_size = img_size
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            in_chans=1,
            num_classes=n_classes,
            drop_rate=dropout,
        )

    def forward(self, x):
        if x.shape[-1] != self.img_size:
            x = F.interpolate(x, size=(self.img_size, self.img_size), mode="bilinear", align_corners=False)
        return self.backbone(x)


def build_vision_model(arch="rn9", widths=(48, 96, 192, 384), dropout=0.15, pretrained=True):
    if arch == "rn9":
        return FastResNet9(widths=widths, n_classes=1025, dropout=dropout, use_se=False)
    elif arch == "rn9_se":
        return FastResNet9(widths=widths, n_classes=1025, dropout=dropout, use_se=True)
    elif arch == "convnext":
        return FastConvNeXt32(widths=widths, blocks=(1, 2, 2, 2), n_classes=1025, dropout=dropout, use_se=False)
    elif arch == "convnext_lg":
        return FastConvNeXt32(widths=widths, blocks=(2, 2, 3, 2), n_classes=1025, dropout=dropout, use_se=True)
    elif arch == "timm_resnet34d":
        return UpscaledTimmModel("resnet34d", img_size=64, n_classes=1025, dropout=dropout, pretrained=pretrained)
    elif arch == "timm_resnet34d_96":
        return UpscaledTimmModel("resnet34d", img_size=96, n_classes=1025, dropout=dropout, pretrained=pretrained)
    raise ValueError(f"Unknown arch: {arch}")


@torch.no_grad()
def predict_logits(model, imgs_u8_cpu, device, batch_size=512, tta_views=1):
    model.eval()
    n = len(imgs_u8_cpu)
    out = np.empty((n, 1025), dtype=np.float32)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        xb = torch.from_numpy(imgs_u8_cpu[s:e]).to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.bfloat16):
            if tta_views == 1:
                x = normalize_uint8(xb).unsqueeze(1)
                logits = model(x)
            else:
                views = make_tta_views(xb, n_views=tta_views)
                logits = sum(model(v) for v in views) * (1.0 / len(views))
        out[s:e] = logits.float().cpu().numpy()
    return out


@torch.no_grad()
def update_ema_fast(ema_params, model_params, ema_bufs, model_bufs, decay):
    torch._foreach_mul_(ema_params, decay)
    torch._foreach_add_(ema_params, model_params, alpha=1.0 - decay)
    for eb, mb in zip(ema_bufs, model_bufs):
        eb.copy_(mb)


def train_vision(
    name="vision_rn9_v1",
    arch="rn9",
    widths=(48, 96, 192, 384),
    epochs=35,
    batch_size=256,
    lr=3e-3,
    wd=2e-2,
    label_smoothing=0.03,
    dropout=0.15,
    hflip_p=0.5,
    noise_std=0.0,
    max_rot_deg=180.0,
    scale_lo=0.84,
    scale_hi=1.16,
    max_shift=0.10,
    contrast_lo=0.78,
    contrast_hi=1.22,
    ema_decay=0.992,
    seed=42,
    full_data=False,
    extra_pseudo_path=None,
    matchup_path="pokewars_sol/artifacts/m_hc94_bag3.npy",
):
    t0 = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    lab_imgs = np.load(os.path.join(CACHE, "lab_imgs.npy"))
    split = np.load(os.path.join(CACHE, "split_and_pairs.npz"))
    pids = split["lab_img_pids"]

    tr_idx = np.arange(len(lab_imgs)) if full_data else split["train_img_idx"]
    dev_idx = split["dev_img_idx"]

    tr_imgs_np = lab_imgs[tr_idx]
    tr_pids_np = pids[tr_idx].astype(np.int64)

    if extra_pseudo_path:
        pz = np.load(extra_pseudo_path)
        unlab_imgs = np.load(os.path.join(CACHE, "unlab_imgs.npy"))
        sel = pz["sel"]
        ppids = pz["pseudo_pids"].astype(np.int64)
        tr_imgs_np = np.concatenate([tr_imgs_np, unlab_imgs[sel]], axis=0)
        tr_pids_np = np.concatenate([tr_pids_np, ppids], axis=0)
        print(f"Added {len(sel)} Bayes-disambiguated unlabeled images -> total train_imgs={len(tr_imgs_np)}", flush=True)

    X_tr = torch.from_numpy(tr_imgs_np).to(device)
    Y_tr = torch.from_numpy(tr_pids_np).to(device)
    X_dev_cpu = lab_imgs[dev_idx]
    Y_dev = pids[dev_idx]

    model = build_vision_model(arch=arch, widths=widths, dropout=dropout, pretrained=True).to(device)
    ema_model = copy.deepcopy(model).to(device)
    ema_params = list(ema_model.parameters())
    model_params = list(model.parameters())
    ema_bufs = list(ema_model.buffers())
    model_bufs = list(model.buffers())

    n_params = sum(p.numel() for p in model_params)
    print(f"Model {name} ({arch}): {n_params/1e6:.2f}M params, widths={widths}, train_imgs={len(X_tr)}, device={device}", flush=True)

    opt = torch.optim.AdamW(model_params, lr=lr, weight_decay=wd)
    steps_per_ep = len(X_tr) // batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=lr,
        epochs=epochs,
        steps_per_epoch=steps_per_ep,
        pct_start=0.12,
        div_factor=10.0,
        final_div_factor=100.0,
    )

    n_tr = len(X_tr)
    best_top1 = -1.0
    best_state = None
    best_ep = 0

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        loss_acc = torch.zeros((), device=device)

        for step in range(steps_per_ep):
            idx = perm[step * batch_size : (step + 1) * batch_size]
            x = gpu_augment_batch(
                X_tr[idx],
                max_rot_deg=max_rot_deg,
                scale_range=(scale_lo, scale_hi),
                max_shift=max_shift,
                hflip_p=hflip_p,
                contrast_range=(contrast_lo, contrast_hi),
                noise_std=noise_std,
            )
            y = Y_tr[idx]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits, y, label_smoothing=label_smoothing)
            loss.backward()
            opt.step()
            sched.step()
            loss_acc += loss.detach()
            if (step + 1) % 4 == 0:
                update_ema_fast(ema_params, model_params, ema_bufs, model_bufs, ema_decay)

        if device.type == "mps":
            torch.mps.synchronize()
        ep_dt = time.time() - ep_t0
        tr_loss = float(loss_acc.item()) / steps_per_ep

        if not full_data and (ep == 1 or ep % 5 == 0 or ep == epochs):
            eval_m = ema_model if ep >= 8 else model
            dev_logits = predict_logits(eval_m, X_dev_cpu, device, batch_size=512, tta_views=1)
            vmet = eval_vision_logits(dev_logits, Y_dev)
            print(
                f"Ep {ep:3d}/{epochs} ({ep_dt:.1f}s) | tr_loss={tr_loss:.4f} | "
                f"dev top1={vmet['top1']:.4f} top5={vmet['top5']:.4f} nll={vmet['nll_cal']:.4f}",
                flush=True,
            )
            if vmet["top1"] > best_top1:
                best_top1 = vmet["top1"]
                best_ep = ep
                best_state = {k: v.detach().cpu().clone() for k, v in eval_m.state_dict().items()}
        else:
            print(f"Ep {ep:3d}/{epochs} ({ep_dt:.1f}s) | tr_loss={tr_loss:.4f}", flush=True)

    if best_state is not None:
        ema_model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    ckpt_path = f"pokewars_sol/artifacts/{name}.pt"
    torch.save(ema_model.state_dict(), ckpt_path)
    total_dt = time.time() - t0

    if not full_data:
        dev_1v = predict_logits(ema_model, X_dev_cpu, device, tta_views=1)
        dev_8v = predict_logits(ema_model, X_dev_cpu, device, tta_views=8)
        m1 = eval_vision_logits(dev_1v, Y_dev)
        m8 = eval_vision_logits(dev_8v, Y_dev)

        np.save(f"pokewars_sol/artifacts/{name}_dev_logits_8v.npy", dev_8v)
        summary = {
            "1v": m1,
            "8v": m8,
            "best_ep": best_ep,
            "time_s": round(total_dt, 1),
        }
        if os.path.exists(matchup_path):
            M = np.load(matchup_path)
            e2e = eval_end_to_end(dev_8v, M, which="dev", split=split)
            summary["e2e"] = e2e
        log_experiment(
            "vision",
            name,
            summary,
            notes=f"arch={arch}, widths={widths}, ep={epochs}, lr={lr}, wd={wd}, pseudo={bool(extra_pseudo_path)}",
        )
    else:
        print(f"Finished full-data vision {name} in {total_dt:.1f}s -> {ckpt_path}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="vision_rn9_v1")
    ap.add_argument(
        "--arch",
        default="rn9",
        choices=["rn9", "rn9_se", "convnext", "convnext_lg", "timm_resnet34d", "timm_resnet34d_96"],
    )
    ap.add_argument("--widths", default="48,96,192,384")
    ap.add_argument("--epochs", type=int, default=35)
    ap.add_argument("--batch_size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=2e-2)
    ap.add_argument("--ls", type=float, default=0.03)
    ap.add_argument("--dropout", type=float, default=0.15)
    ap.add_argument("--hflip", type=float, default=0.5)
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--rot", type=float, default=180.0)
    ap.add_argument("--scale_lo", type=float, default=0.84)
    ap.add_argument("--scale_hi", type=float, default=1.16)
    ap.add_argument("--max_shift", type=float, default=0.10)
    ap.add_argument("--contrast_lo", type=float, default=0.78)
    ap.add_argument("--contrast_hi", type=float, default=1.22)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--full_data", action="store_true")
    ap.add_argument("--extra_pseudo", default=None)
    ap.add_argument("--matchup_path", default="pokewars_sol/artifacts/m_hc94_bag3.npy")
    args = ap.parse_args()

    widths = tuple(int(x) for x in args.widths.split(","))
    train_vision(
        name=args.name,
        arch=args.arch,
        widths=widths,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        wd=args.wd,
        label_smoothing=args.ls,
        dropout=args.dropout,
        hflip_p=args.hflip,
        noise_std=args.noise,
        max_rot_deg=args.rot,
        scale_lo=args.scale_lo,
        scale_hi=args.scale_hi,
        max_shift=args.max_shift,
        contrast_lo=args.contrast_lo,
        contrast_hi=args.contrast_hi,
        seed=args.seed,
        full_data=args.full_data,
        extra_pseudo_path=args.extra_pseudo,
        matchup_path=args.matchup_path,
    )
