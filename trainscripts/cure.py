import argparse
import copy
import os
import time

import torch
import torch.nn.functional as F
from diffusers import DiffusionPipeline
from safetensors.torch import save_file

torch.set_grad_enabled(False)

MODEL_IDS = {
    'sd1p4': 'CompVis/stable-diffusion-v1-4',
    'sd1p5': 'sd-legacy/stable-diffusion-v1-5',
    'sdxl': 'stabilityai/stable-diffusion-xl-base-1.0',
}


def scale_importance(S, alpha):
    ratio = (S ** 2) / (S ** 2).sum()
    return alpha * ratio / ((alpha - 1) * ratio + 1)


def soft_projector(x, alpha=None, lamb=0.5):
    U, S, _ = torch.linalg.svd(x.T.float(), full_matrices=False)
    if alpha is None:
        #regularizer lamb: weights become S^2 / (S^2 + lamb)
        alpha = max(((S ** 2).sum() / lamb).item(), 1.0)
    return (U * scale_importance(S, alpha)) @ U.T, alpha


def select_tokens(pipe, embeds, forget, retain, tokens):
    e_f, e_r = embeds[forget], embeds[retain]
    if tokens == 'full':
        return e_f, e_r

    def last_idx(text):
        ids = pipe.tokenizer(text, padding='max_length', truncation=True, return_tensors='pt',
                             max_length=pipe.tokenizer.model_max_length)
        return int(ids['attention_mask'].sum()) - 2

    i_f, i_r = last_idx(forget), last_idx(retain)
    length = e_f.shape[0] - max(i_f, i_r)
    return e_f[i_f:i_f + length], e_r[i_r:i_r + length]


def compute_p_dis(forget, retain, alpha=None, lamb=0.5):
    """P_dis = P_f (I - P_r)"""
    P_f, alpha_f = soft_projector(forget, alpha, lamb)
    P_r, _ = soft_projector(retain, alpha, lamb)
    I = torch.eye(P_r.shape[0], device=P_r.device, dtype=P_r.dtype)
    return P_f @ (I - P_r), alpha_f


def CURE(pipe, edit_concepts, guide_concepts, save_dir, exp_name, device,
         alpha=2.0, lamb=None, repeats=32, tokens='tail'):
    start_time = time.time()

    # Cross-attention key/value projections
    modules = {name: module for name, module in pipe.unet.named_modules()
               if 'attn2' in name and name.endswith(('to_k', 'to_v'))}
    print(f'Editing {len(modules)} cross-attention layers')

    embeds = {}
    for concept in edit_concepts + guide_concepts:
        if concept in embeds:
            continue
        out = pipe.encode_prompt(prompt=concept,
                                 device=device,
                                 num_images_per_prompt=1,
                                 do_classifier_free_guidance=False)
        embeds[concept] = out[0].squeeze(0).float()
        norms = embeds[concept].norm(dim=-1)
        print(f'"{concept}": shape {tuple(embeds[concept].shape)}, '
              f'BOS norm {norms[0].item():.1f}, '
              f'median norm of other tokens {norms[1:].median().item():.1f}')

    # The update depends only on the text, so build it once and reuse it per layer.
    # Concept pairs are applied in sequence: W <- W (I - P_dis^T)
    embed_dim = embeds[edit_concepts[0]].shape[-1]
    I = torch.eye(embed_dim, device=device)
    update = I.clone()
    for erase_concept, guide_concept in zip(edit_concepts, guide_concepts):
        if erase_concept == guide_concept:
            print(f'Warning: "{erase_concept}" is also its own guide concept')
        forget, retain = select_tokens(pipe, embeds, erase_concept, guide_concept, tokens)
        P_dis, used = compute_p_dis(forget, retain, None if lamb is not None else alpha, lamb)
        print(f'"{erase_concept}" -> "{guide_concept}": alpha = {used:.3g}')
        update = update @ (I - P_dis.T)

    update = torch.linalg.matrix_power(update, repeats)
    print(f'Edit applied {repeats} time(s), tokens = {tokens}')

    # How much each erased prompt changes at the cross-attention input
    for concept in dict.fromkeys(edit_concepts):
        c = embeds[concept][1:].T
        change = ((update @ c - c).norm() / c.norm()).item()
        print(f'Change to "{concept}" embedding: {100 * change:.1f}%')

    # Apply the edit and save
    state_dict = {}
    for name, module in modules.items():
        w_old = module.weight
        w_new = w_old.float() @ update.to(w_old.device)
        state_dict[name + '.weight'] = w_new.to(w_old.dtype).contiguous().cpu()

    save_path = os.path.join(save_dir, exp_name + '.safetensors')
    save_file(state_dict, save_path)
    print(f'\nErased concepts using CURE in {time.time() - start_time:.1f} seconds')
    print(f'Saved to {save_path}\n')


def expand(edit_concepts, guide_concepts, concept_type):
    if concept_type == 'art':
        templates = ['painting by {}', 'art by {}', 'artwork by {}',
                     'picture by {}', 'style of {}']
    else:
        templates = ['image of {}', 'photo of {}', 'portrait of {}',
                     'picture of {}', 'painting of {}']
    edits, guides = copy.copy(edit_concepts), copy.copy(guide_concepts)
    for e, g in zip(edit_concepts, guide_concepts):
        edits += [t.format(e) for t in templates]
        guides += [t.format(g) for t in templates]
    return edits, guides


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        prog='TrainCURE',
        description='CURE for erasing concepts in Stable Diffusion (SD1.x and SDXL)')
    parser.add_argument('--edit_concepts', type=str, required=True,
                        help='concepts to erase, separated by ;')
    parser.add_argument('--guide_concepts', type=str, default=None,
                        help='concepts to retain/guide towards, separated by ;')
    parser.add_argument('--concept_type', type=str, choices=['art', 'object'], required=True)
    parser.add_argument('--model_id', type=str, default='sdxl',
                        help='sd1p4, sd1p5, sdxl, or any Hugging Face ID')
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--alpha', type=float, default=2.0,
                        help='erasure strength; higher erases more')
    parser.add_argument('--lamb', type=float, default=None,
                        help='optional UCE-style regularizer; overrides --alpha when given')
    parser.add_argument('--repeats', type=int, default=32,
                        help='times the edit is applied; 32 matches the original SD1.4 code')
    parser.add_argument('--tokens', type=str, choices=['tail', 'full'], default='tail',
                        help='tail matches the original SD1.4 code; full uses all 77 tokens')
    parser.add_argument('--expand_prompts', type=str, choices=['true', 'false'], default='false')
    parser.add_argument('--save_dir', type=str, default='cure_models')
    parser.add_argument('--exp_name', type=str, default='cure_sdxl_test')
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    edit_concepts = [c.strip() for c in args.edit_concepts.split(';')]
    guide_concepts = args.guide_concepts
    if guide_concepts is None:
        guide_concepts = 'art' if args.concept_type == 'art' else ''
    guide_concepts = [c.strip() for c in guide_concepts.split(';')]
    if len(guide_concepts) == 1:
        guide_concepts = guide_concepts * len(edit_concepts)
    if len(guide_concepts) != len(edit_concepts):
        raise ValueError('edit_concepts and guide_concepts must have the same length')

    if args.expand_prompts == 'true':
        edit_concepts, guide_concepts = expand(edit_concepts, guide_concepts, args.concept_type)

    print(f'\nErasing: {edit_concepts}')
    print(f'Guiding: {guide_concepts}\n')

    model_id = MODEL_IDS.get(args.model_id, args.model_id)
    pipe = DiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float32).to(args.device)

    CURE(pipe, edit_concepts, guide_concepts, args.save_dir, args.exp_name, args.device,
         args.alpha, args.lamb, args.repeats, args.tokens)
