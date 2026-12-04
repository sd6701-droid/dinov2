# Linear probe + k-NN for a frozen DINOv2 (image) backbone on SSv2 video clips.
#
# PLAN / SKELETON ONLY: every function below is a stub with the steps to implement.
# It mirrors app/eval/probes/vjepa_probe.py so the numbers are comparable, with two
# DINOv2-specific changes: (a) the encoder sees frames, not clips, and (b) a --mode knn path.
#
# Usage (once implemented):
#   PYTHONPATH=. python scripts/dinov2_probe.py --mode linear \
#       --config-file dinov2/configs/train/vits14_video.yaml \
#       --weights out/ssv2_50ep_bs128/eval/<iter>/teacher_checkpoint.pth \
#       --train-json <ssv2>/labels/train.json --val-json <ssv2>/labels/validation.json \
#       --labels-json <ssv2>/labels/labels.json --video-root <ssv2>/20bn-something-something-v2 \
#       --pool cls_concat --output-dir out/probe_ssv2_50ep
#   ... --mode knn  (same flags; no training, one feature pass over train + val)
#   ... --hub dinov2_vits14  (official ImageNet model as a baseline, instead of --config-file/--weights)

import torch


# ---------------------------------------------------------------------------------------------
# 1. Arguments                                                    (vjepa_probe.py: main, :246)
# ---------------------------------------------------------------------------------------------
def parse_args():
    """
    TODO
    - argparse, then: if --config <yaml> given, load it and parser.set_defaults(**yaml) and
      parse again, so CLI > yaml > built-in default (same rule as vjepa_probe).
    - Flags:
        --mode {linear,knn}
        backbone : --config-file, --weights, --hub, --checkpoint-key (default "teacher")
        data     : --train-json, --val-json, --labels-json, --video-root,
                   --num-frames 16, --frame-step 2, --resolution 224,
                   --frame-indices (optional list, e.g. 15 = last frame only)
        features : --pool {cls_mean, patch_mean, cls_patch_mean, cls_concat}
        linear   : --epochs 20, --lr 1e-3, --batch-size 32, --num-workers 8, --resume
        knn      : --nb-knn 10 20 100 200, --temperature 0.07, --save-features
        misc     : --output-dir, --seed, --wandb (or WANDB_RUN_NAME env like vjepa_probe)
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 2. Frozen backbone                                  (vjepa: create_video_encoder in adapters/)
# ---------------------------------------------------------------------------------------------
def load_backbone(args, device):
    """
    Use the TEACHER weights, not the student: in DINOv2 the EMA teacher is the model that is
    evaluated (train.py:do_test saves only model.teacher to eval/<iter>/teacher_checkpoint.pth).

    TODO
    - if args.hub: model = torch.hub.load("facebookresearch/dinov2", args.hub)
    - else:
        cfg = OmegaConf.load(args.config_file)          # same yaml the run was trained with
        model, embed_dim = build_model_from_cfg(cfg, only_teacher=True)   # dinov2/models/__init__.py:42
        load the checkpoint, take ckpt["teacher"], strip "backbone." / "module." prefixes,
        drop dino_head / ibot_head keys, then model.load_state_dict(sd, strict=True)
        !! do NOT rely on dinov2.utils.utils.load_pretrained_weights alone: it uses strict=False,
           so a wrong key silently leaves the model at random init. At least assert
           missing_keys is empty.
    - model.eval().requires_grad_(False).to(device)
    - return model, info = {"embed_dim": model.embed_dim, "patch_size": model.patch_size,
                            "num_register_tokens": model.num_register_tokens}
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 3. Clip -> features                     (replaces vjepa's encoder(clip) + build_token_index)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def encode_clip(model, clip, frame_indices, pool):
    """
    DINOv2 is an image model: no tubelets, every frame is encoded on its own.
    clip: [B, T, 3, H, W]  (T = num_frames)

    TODO
    1. if frame_indices: clip = clip[:, frame_indices]            # plain frame index, no // tubelet
    2. B, T = clip.shape[:2]; x = clip.flatten(0, 1)               # [B*T, 3, H, W]
    3. with torch.autocast("cuda", dtype=torch.bfloat16):
           out = model.forward_features(x)
       cls   = out["x_norm_clstoken"]    -> view(B, T, D)
       patch = out["x_norm_patchtokens"] -> view(B, T, N, D)       # registers already removed
    4. pool -> [B, F]:
       cls_mean        mean over T of cls                          F = D     (what dinov2 knn.py uses, per frame)
       patch_mean      mean over T and N of patch                  F = D     (closest to vjepa "mean of all tokens")
       cls_patch_mean  cat(cls_mean, patch_mean)                   F = 2D    (= dinov2 linear.py avgpool=True)
       cls_concat      cls.flatten(1)                              F = T*D   (keeps frame ORDER)
       SSv2 is about motion direction (left/right, push/pull), so the three mean poolings
       throw away time and will score low; cls_concat is the only one a linear head can use
       for temporal order. Run all four once: the gap is itself a result.
    5. return feats.float()
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 4. Data                                                         (vjepa: _make_loader, :?)
# ---------------------------------------------------------------------------------------------
def make_loader(args, split, train_transform):
    """
    TODO
    - Simplest: reuse V-JEPA's make_videodataset (src/datasets_v2) if that repo is importable,
      so the frame sampling is identical: 16 frames, frame_step 2. Otherwise write a small
      Dataset: decord.VideoReader -> indices start + arange(16)*2 (random start for train,
      centre for val) -> uint8 [T, H, W, 3].
    - Labels: SSv2 train/val json have "template" text; map with labels.json, after stripping
      "[" and "]" from the template (official SSv2 quirk). 174 classes.
    - Transform applied with the SAME crop params to every frame of a clip:
        train : RandomResizedCrop(224, scale=(0.3, 1.0), ratio=(0.75, 1.35)), NO horizontal flip
        val   : Resize(256) + CenterCrop(224)      (short side 256 -> 224, as in vjepa eval)
      then /255 and Normalize(IMAGENET mean/std) -- DINOv2 was trained with ImageNet stats
      (dinov2/data/transforms.py), not the V-JEPA ones if they differ.
    - Output clip as [T, 3, 224, 224]; DataLoader(batch_size, shuffle=train, drop_last=train,
      num_workers, pin_memory=True, persistent_workers=True).
    - For knn, BOTH splits use the val transform (no augmentation).
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 5. Linear head                                                  (vjepa: ProbeHead linear)
# ---------------------------------------------------------------------------------------------
class LinearHead:  # TODO: subclass nn.Module
    """
    TODO
    - nn.Linear(F, 174), F from the chosen --pool (compute it from one dummy batch, like
      dinov2/eval/linear.py:242 does, instead of hard-coding).
    - init: weight normal(0, 0.01), bias 0 (dinov2 linear.py:196).
    - Optional: nn.BatchNorm1d(F, affine=False) before the linear. Helps a lot for cls_concat
      (large F, unnormalised scale). Keep it OFF for the first run to match vjepa exactly.
    - Optimiser: Adam(lr=1e-3), fixed lr, like vjepa_probe (so results are comparable).
    """


# ---------------------------------------------------------------------------------------------
# 6. Epoch loop                                                   (vjepa: run_epoch)
# ---------------------------------------------------------------------------------------------
def run_epoch(model, head, loader, optimizer, args, train):
    """
    TODO
    for clip, label in loader:
        feats  = encode_clip(model, clip.cuda(non_blocking=True), args.frame_indices, args.pool)
        logits = head(feats)                                   # head runs in fp32
        loss   = F.cross_entropy(logits, label)
        if train: optimizer.zero_grad(); loss.backward(); optimizer.step()
        top-5 indices = logits.topk(5).indices; accumulate correct@1, correct@5, n
    return {"loss": ..., "top1": 100*c1/n, "top5": 100*c5/n}
    Accuracy is correct/total over all samples (micro), same as vjepa_probe and as
    MEAN_ACCURACY in dinov2/eval/metrics.py. Optionally also accumulate a 174x174 confusion
    matrix to report mean per-class accuracy.
    with torch.set_grad_enabled(train); head.train(train). Backbone always eval().
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 7. Linear driver: epochs, logging, checkpoints                  (vjepa: after each epoch)
# ---------------------------------------------------------------------------------------------
def train_linear(args, model, info, device):
    """
    TODO
    - build loaders, head, optimiser; if --resume and output_dir/last.pth exists, load
      head + optimiser + epoch + best_top1.
    - for epoch: tr = run_epoch(train=True); va = run_epoch(train=False)
        log to W&B if WANDB_RUN_NAME is set
        if va.top1 > best: save best_head.pth  {head, epoch, val metrics, args}
        always save last.pth                   {head, optimizer, epoch, best_top1}
    - write output_dir/results_linear.json with best_val_top1 (+ top5, best epoch, pool)
    """
    raise NotImplementedError


# ---------------------------------------------------------------------------------------------
# 8. k-NN (no training)                     (same voting rule as dinov2/eval/knn.py:KnnModule)
# ---------------------------------------------------------------------------------------------
@torch.no_grad()
def extract_features(model, loader, args):
    """
    TODO
    - one pass, val transform, encode_clip(...) -> feats [N, F]; F.normalize(dim=1)
    - store in fp16 on CPU: SSv2 train ~169k clips. F=384 -> ~130 MB; cls_concat F=6144 -> ~2 GB.
    - if --save-features: torch.save({"feats", "labels"}, output_dir/feats_<split>_<pool>.pt)
      and load from there on the next run (lets you sweep k / T / pool without re-decoding video).
    return feats, labels
    """
    raise NotImplementedError


@torch.no_grad()
def knn_classify(train_feats, train_labels, val_feats, val_labels, nb_knn, T, num_classes=174):
    """
    TODO  (port of KnnModule.compute_neighbors + forward, single process)
    - move train_feats to GPU (fp16 fine); loop over val in chunks of e.g. 1024:
        sim = val_chunk @ train_feats.T                              # cosine, features are L2-normed
        topk_sims, idx = sim.topk(max(nb_knn), dim=1)
        nbr_labels = train_labels[idx]                               # [C, K]
        w = (topk_sims / T).exp()                                    # T = 0.07
        one_hot = F.one_hot(nbr_labels, num_classes) * w[..., None]  # [C, K, 174]
        for k in nb_knn: probs_k = one_hot[:, :k].sum(1) -> top1/top5 vs val labels
    - return {k: {"top1", "top5"}} ; write output_dir/results_knn.json
    """
    raise NotImplementedError


def run_knn(args, model, info, device):
    """
    TODO: loaders (val transform for both) -> extract_features x2 -> knn_classify -> log + json
    """
    raise NotImplementedError


def main():
    """
    TODO: args = parse_args(); seed; model, info = load_backbone(args, device)
          train_linear(...) if args.mode == "linear" else run_knn(...)
    """
    raise NotImplementedError


if __name__ == "__main__":
    main()
