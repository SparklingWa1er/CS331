import torch
import torch.nn as nn
import torch.nn.functional as F
from .segformer_head import SegFormerHead
import numpy as np
import clip
from clip.clip_text import new_class_names, BACKGROUND_CATEGORY
from pytorch_grad_cam import GradCAM
from clip.clip_tool import generate_cam_label, generate_clip_fts, perform_single_voc_cam
import os
from torchvision.transforms import Compose, Normalize
from .Decoder.TransDecoder import DecoderTransformer
from WeCLIP_model.PAR import PAR


# ---------------------------------------------------------------------
# Compatibility shims for running latest DINOv2 hub code on torch 1.13 / py3.8
# ---------------------------------------------------------------------
def _install_sdpa_polyfill():
    """Latest DINOv2 calls F.scaled_dot_product_attention (added in torch 2.0).
    Provide a manual fallback for older torch."""
    import math
    if not hasattr(F, "scaled_dot_product_attention"):
        def _sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
            if scale is None:
                scale = 1.0 / math.sqrt(q.size(-1))
            attn = (q @ k.transpose(-2, -1)) * scale
            if is_causal:
                L, S = q.size(-2), k.size(-2)
                mask = torch.ones(L, S, dtype=torch.bool, device=q.device).tril(diagonal=0)
                attn = attn.masked_fill(~mask, float("-inf"))
            if attn_mask is not None:
                attn = attn + attn_mask
            attn = attn.softmax(dim=-1)
            if dropout_p > 0:
                attn = F.dropout(attn, p=dropout_p)
            return attn @ v
        F.scaled_dot_product_attention = _sdpa


def _prepare_local_dinov2(target_dir="/tmp/dinov2_local"):
    """Clone DINOv2 to a local directory and prepend
    `from __future__ import annotations` to every .py so latest-main's PEP 604
    unions (`float | None`) don't blow up on Python 3.8. Returns the local path
    suitable for `torch.hub.load(..., source='local')`."""
    import glob
    import subprocess
    if not os.path.isdir(target_dir):
        subprocess.check_call([
            "git", "clone", "--depth", "1",
            "https://github.com/facebookresearch/dinov2.git",
            target_dir,
        ])
    for path in glob.glob(os.path.join(target_dir, "**", "*.py"), recursive=True):
        with open(path, "r", encoding="utf-8") as f:
            content = f.read()
        if "from __future__ import annotations" in content:
            continue
        with open(path, "w", encoding="utf-8") as f:
            f.write("from __future__ import annotations\n" + content)
    return target_dir


_install_sdpa_polyfill()
DINOV2_LOCAL_DIR = _prepare_local_dinov2()
# ---------------------------------------------------------------------




def Normalize_clip():
    return Compose([
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


def reshape_transform(tensor, height=28, width=28):
    tensor = tensor.permute(1, 0, 2)
    result = tensor[:, 1:, :].reshape(tensor.size(0), height, width, tensor.size(2))

    # Bring the channels to the first dimension,
    # like in CNNs.
    result = result.transpose(2, 3).transpose(1, 2)
    return result



def zeroshot_classifier(classnames, templates, model):
    with torch.no_grad():
        zeroshot_weights = []
        for classname in classnames:
            texts = [template.format(classname) for template in templates] #format with class
            texts = clip.tokenize(texts).cuda() #tokenize
            class_embeddings = model.encode_text(texts) #embed with text encoder
            class_embeddings /= class_embeddings.norm(dim=-1, keepdim=True)
            class_embedding = class_embeddings.mean(dim=0)
            class_embedding /= class_embedding.norm()
            zeroshot_weights.append(class_embedding)
        zeroshot_weights = torch.stack(zeroshot_weights, dim=1).cuda()
    return zeroshot_weights.t()


def _refine_cams(ref_mod, images, cams, valid_key):
    images = images.unsqueeze(0)
    cams = cams.unsqueeze(0)

    refined_cams = ref_mod(images.float(), cams.float())
    refined_label = refined_cams.argmax(dim=1)
    refined_label = valid_key[refined_label]

    return refined_label.squeeze(0)


class WeCLIP(nn.Module):
    def __init__(self, num_classes=None, clip_model=None, dino_model='dinov2_vitl14_reg',
                 dino_fts_dim=1024, decoder_layers=5,
                 embedding_dim=256, in_channels=512, dataset_root_path=None, device='cuda'):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        self.dino_fts_dim = dino_fts_dim

        self.encoder, _ = clip.load(clip_model, device=device)

        for name, param in self.encoder.named_parameters():
            if "11" not in name:
                param.requires_grad=False

        for name, param in self.encoder.named_parameters():
            print(name, param.requires_grad)

        # Load DINOv2 from a locally cloned + PEP 604-patched copy so it works on
        # PyTorch 1.13 / Python 3.8. SDPA fallback is installed at module import.
        self.dino_encoder = torch.hub.load(DINOV2_LOCAL_DIR, dino_model, source='local')
        for param in self.dino_encoder.parameters():
            param.requires_grad = False

        self.in_channels = in_channels

        self.decoder_fts_fuse = SegFormerHead(in_channels=self.in_channels, embedding_dim=self.embedding_dim,
                                              num_classes=self.num_classes, index=11)

        self.dino_decoder_fts_fuse = SegFormerHead(
            in_channels=[self.dino_fts_dim]*4, embedding_dim=self.embedding_dim,
            num_classes=self.num_classes, index=1)

        self.decoder = DecoderTransformer(width=self.embedding_dim, layers=decoder_layers, heads=8, output_dim=self.num_classes)

        self.bg_text_features = zeroshot_classifier(BACKGROUND_CATEGORY, ['a clean origami {}.'], self.encoder)
        self.fg_text_features = zeroshot_classifier(new_class_names, ['a clean origami {}.'], self.encoder)

        self.target_layers = [self.encoder.visual.transformer.resblocks[-1].ln_1]
        self.grad_cam = GradCAM(model=self.encoder, target_layers=self.target_layers, reshape_transform=reshape_transform)
        self.root_path = os.path.join(dataset_root_path, 'SegmentationClassAug')
        self.cam_bg_thres = 1
        self.encoder.eval()
        self.dino_encoder.eval()
        self.par = PAR(num_iter=20, dilations=[1,2,4,8,12,24]).cuda()
        self.iter_num = 0
        self.require_all_fts = True


    def get_param_groups(self):

        param_groups = [[], [], [], []]  # backbone; backbone_norm; cls_head; seg_head;

        for param in list(self.decoder.parameters()):
            param_groups[3].append(param)
        for param in list(self.decoder_fts_fuse.parameters()):
            param_groups[3].append(param)
        for param in list(self.dino_decoder_fts_fuse.parameters()):
            param_groups[3].append(param)

        return param_groups



    def forward(self, img, img_names='2007_000032', mode='train'):
        cam_list = []
        b, c, h, w = img.shape
        self.encoder.eval()
        self.dino_encoder.eval()
        self.iter_num += 1

        fts_all, attn_weight_list = generate_clip_fts(img, self.encoder, require_all_fts=True)

        # ---- DINO branch ----
        with torch.no_grad():
            dino_h_in = (h // 14) * 14
            dino_w_in = (w // 14) * 14
            dino_img = F.interpolate(img, size=(dino_h_in, dino_w_in), mode='bilinear', align_corners=False)
            dino_out = self.dino_encoder.forward_features(dino_img)
            dino_fts = dino_out['x_norm_patchtokens']  # (b, n_patch, c)

        fts_all_stack = torch.stack(fts_all, dim=0) # (11, hw, b, c)
        attn_weight_stack = torch.stack(attn_weight_list, dim=0).permute(1, 0, 2, 3)
        if self.require_all_fts==True:
            cam_fts_all = fts_all_stack[-1].unsqueeze(0).permute(2, 1, 0, 3) #(1, hw, 1, c)
        else:
            cam_fts_all = fts_all_stack.permute(2, 1, 0, 3)

        all_img_tokens = fts_all_stack[:, 1:, ...]
        img_tokens_channel = all_img_tokens.size(-1)
        all_img_tokens = all_img_tokens.permute(0, 2, 3, 1)
        all_img_tokens = all_img_tokens.reshape(-1, b, img_tokens_channel, h//16, w //16) #(11, b, c, h, w)


        fts = self.decoder_fts_fuse(all_img_tokens)
        _, _, fts_h, fts_w = fts.shape

        # reshape DINO patch tokens -> (b, c, dino_h, dino_w) and run dino head
        dino_h, dino_w = dino_h_in // 14, dino_w_in // 14
        dino_fts = dino_fts.reshape(b, dino_h, dino_w, -1).permute(0, 3, 1, 2)
        dino_fts = self.dino_decoder_fts_fuse(dino_fts.unsqueeze(0))
        dino_fts = F.interpolate(dino_fts, size=(fts_h, fts_w), mode='bilinear', align_corners=False)

        seg_clip, _ = self.decoder(fts)
        seg_dino, _ = self.decoder(dino_fts)

        # affinity prediction on concatenated CLIP+DINO feature
        clip_dino_fts = torch.cat([fts, dino_fts], dim=1)
        f_b, f_c, f_h, f_w = clip_dino_fts.shape
        attn_fts_flatten = clip_dino_fts.reshape(f_b, f_c, f_h*f_w)
        attn_pred = attn_fts_flatten.transpose(2, 1).bmm(attn_fts_flatten)
        attn_pred = torch.sigmoid(attn_pred)

        for i, img_name in enumerate(img_names):
            img_path = os.path.join(self.root_path, str(img_name)+'.png')
            img_i = img[i]
            cam_fts = cam_fts_all[i]
            cam_attn = attn_weight_stack[i]
            seg_attn = attn_pred.unsqueeze(0)[:, i, :, :]

            if self.iter_num > 15000 or mode=='val': #15000
                require_seg_trans = True
            else:
                require_seg_trans = False

            cam_refined_list, keys, w, h = perform_single_voc_cam(img_path, img_i, cam_fts, cam_attn, seg_attn,
                                                                   self.bg_text_features, self.fg_text_features,
                                                                   self.grad_cam,
                                                                   mode=mode,
                                                                   require_seg_trans=require_seg_trans)


            cam_dict = generate_cam_label(cam_refined_list, keys, w, h)

            cams = cam_dict['refined_cam'].cuda()

            bg_score = torch.pow(1 - torch.max(cams, dim=0, keepdims=True)[0], self.cam_bg_thres).cuda()
            cams = torch.cat([bg_score, cams], dim=0).cuda()

            valid_key = np.pad(cam_dict['keys'] + 1, (1, 0), mode='constant')
            valid_key = torch.from_numpy(valid_key).cuda()

            with torch.no_grad():
                cam_labels = _refine_cams(self.par, img[i], cams, valid_key)

            cam_list.append(cam_labels)

        all_cam_labels = torch.stack(cam_list, dim=0)

        return seg_clip, seg_dino, all_cam_labels, attn_pred
